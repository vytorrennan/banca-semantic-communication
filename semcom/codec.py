"""Joint source-channel (JSCC) semantic codec.

Encoder:  JSON -> compact semantic bitstream.  Field paths and repeated strings
          are replaced by shared-codebook tokens; numerics are mapped onto their
          learned [min,max] range at fine+coarse precision (the coarse value is
          a semantic sketch); every part carries a CRC for confidence gating.
Decoder:  noisy bits/LLRs -> JSON + per-field confidence.  Everything is decoded
          with soft MAP: nearest-codebook-word for tokens, per-bit soft estimates
          fused with priors for values, and a two-stage field+value joint score.
          Degradation is graceful: a corrupted fine value falls back to the coarse
          sketch, then to the prior median, each with a confidence signal -- the
          app always gets *something usable* instead of a dropped message.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .codebook import (Codebook, FieldPrior, T_NUM, T_STR, T_BOOL, T_NULL,
                       Q_FINE, Q_COARSE)
from .bits import BitWriter, BitReader, crc4, crc8

INT_BITS = 12
STR_LEN_BITS = 6
PATH_LEN_BITS = 6
N_REC_BITS = 6
VER_BITS = 4

_DEFAULT_PRIOR = FieldPrior(path="__default__", freq=1e-6)


def _type_code(v) -> int:
    if v is None:
        return T_NULL
    if isinstance(v, bool):
        return T_BOOL
    if isinstance(v, (int, float)):
        return T_NUM
    if isinstance(v, str):
        return T_STR
    raise TypeError(f"unsupported value {v!r}")


def flatten(obj, _prefix=""):
    """Canonical flattening of a JSON object into (path, type, value) records."""
    recs = []
    if isinstance(obj, dict):
        for k in sorted(obj.keys()):
            p = f"{_prefix}.{k}" if _prefix else k
            recs.extend(flatten(obj[k], p))
    elif isinstance(obj, list):
        for i, x in enumerate(obj):
            p = f"{_prefix}[{i}]" if _prefix else f"[{i}]"
            recs.extend(flatten(x, p))
    else:
        recs.append((_prefix, _type_code(obj), obj))
    return recs


def parse_path(p):
    segs = []
    part = ""
    i = 0
    while i < len(p):
        if p[i] == "[":
            if part:
                segs.append(part)
                part = ""
            j = p.index("]", i)
            segs.append(("idx", int(p[i + 1:j])))
            i = j + 1
        else:
            if p[i] == ".":
                if part:
                    segs.append(part)
                    part = ""
            else:
                part += p[i]
            i += 1
    if part:
        segs.append(part)
    return segs


def _is_idx(seg):
    return isinstance(seg, tuple)


def rebuild(records):
    if not records:
        return {}
    root_is_list = _is_idx(parse_path(records[0][0])[0]) if records else False
    root = [] if root_is_list else {}

    def get_or_create(node, seg):
        if _is_idx(seg):
            idx = seg[1]
            if not isinstance(node, list):
                return node
            while len(node) <= idx:
                node.append(None)
            if node[idx] is None:
                node[idx] = {}
            return node[idx]
        if not isinstance(node, dict):
            return node
        if seg not in node:
            node[seg] = {}
        return node[seg]

    for path, typ, value in records:
        segs = parse_path(path)
        node = root
        for i, seg in enumerate(segs):
            last = i == len(segs) - 1
            if last:
                if _is_idx(seg):
                    if isinstance(node, list):
                        idx = seg[1]
                        while len(node) <= idx:
                            node.append(None)
                        node[idx] = value
                else:
                    if isinstance(node, dict):
                        node[seg] = value
            else:
                node = get_or_create(node, seg)
    return root


@dataclass
class EncodedMessage:
    bits: np.ndarray
    n_records: int
    records: list = field(default_factory=list)


class SemanticEncoder:
    def __init__(self, codebook: Codebook):
        self.cb = codebook

    def encode(self, obj) -> EncodedMessage:
        records = flatten(obj)
        n = len(records)
        if n > (1 << N_REC_BITS) - 1:
            raise ValueError(f"too many records: {n}")
        bw = BitWriter()
        bw.w(1, VER_BITS)
        bw.w(n, N_REC_BITS)
        for (path, typ, value) in records:
            self._encode_record(bw, path, typ, value)
        content = bw.bits
        bw.w(crc8(content), 8)
        return EncodedMessage(bits=bw.to_array(), n_records=n, records=records)

    # ------------------------------------------------------------------
    def _encode_record(self, bw, path, typ, value):
        cb = self.cb
        cw = cb.field_cw_for(path)
        if cw is not None:
            bw.w(cw, cb.K_FIELD)
        else:
            bw.w(cb.escape_field_cw, cb.K_FIELD)
            pb = path.encode("utf-8")
            if len(pb) >= (1 << PATH_LEN_BITS):
                pb = pb[:(1 << PATH_LEN_BITS) - 1]
            bw.w(len(pb), PATH_LEN_BITS)
            bw.w_bytes(pb)
        bw.w(typ, 2)

        prior = cb.prior_for(path)
        if typ == T_NUM:
            self._encode_num(bw, prior, value)
        elif typ == T_STR:
            self._encode_str(bw, prior, value)
        elif typ == T_BOOL:
            bw.w(1 if value else 0, 1)
            bw.w(crc4([1 if value else 0]), 4)
        else:
            bw.w(crc4([]), 4)

    def _encode_num(self, bw, prior, value):
        is_int = 0
        if prior is not None:
            if prior.is_const:
                bw.w(0, 1)
                bw.w(0, Q_FINE)
                bw.w(crc4([0] * Q_FINE), 4)
                bw.w(0, Q_COARSE)
                bw.w(crc4([0] * Q_COARSE), 4)
                return
            if prior.is_int and not prior.is_const:
                if isinstance(value, int) and not isinstance(value, bool):
                    is_int = 1
        bw.w(is_int, 1)
        if is_int:
            v = int(value)
            if v in prior.distinct_ints:
                bw.w(1, 1)
                nb = max(1, self.cb.n_int_bits(prior))
                idx = prior.distinct_ints.index(v)
                idx_bits = [1 if (idx >> (nb - 1 - i)) & 1 else 0 for i in range(nb)]
                bw.w_bits(idx_bits)
                bw.w(crc4(idx_bits), 4)
            else:
                bw.w(0, 1)
                neg = 1 if v < 0 else 0
                av = -v if neg else v
                nb = max(1, av.bit_length())
                if nb > 31:
                    av = (1 << 31) - 1
                    nb = 31
                len_bits = [1 if (nb >> (4 - i)) & 1 else 0 for i in range(5)]
                abits = [1 if (av >> (nb - 1 - i)) & 1 else 0 for i in range(nb)]
                bw.w(neg, 1)
                bw.w_bits(len_bits)
                bw.w_bits(abits)
                bw.w(crc4([0, neg] + len_bits + abits), 4)
        else:
            fine = self.cb.quantize(prior, value)
            coarse = self.cb.coarse_quantize(prior, value)
            fbits = [1 if (fine >> (Q_FINE - 1 - i)) & 1 else 0 for i in range(Q_FINE)]
            cbits = [1 if (coarse >> (Q_COARSE - 1 - i)) & 1 else 0 for i in range(Q_COARSE)]
            bw.w_bits(fbits)
            bw.w(crc4(fbits), 4)
            bw.w_bits(cbits)
            bw.w(crc4(cbits), 4)

    def _encode_str(self, bw, prior, value):
        cb = self.cb
        cw = cb.str_cw_for(value)
        if cw is not None:
            cw_bits = [1 if (cw >> (cb.K_STR - 1 - i)) & 1 else 0 for i in range(cb.K_STR)]
            bw.w(1, 1)
            bw.w_bits(cw_bits)
            bw.w(crc4([1] + cw_bits), 4)
        else:
            sb = value.encode("utf-8")
            if len(sb) >= (1 << STR_LEN_BITS):
                sb = sb[:(1 << STR_LEN_BITS) - 1]
            len_bits = [1 if (len(sb) >> (STR_LEN_BITS - 1 - i)) & 1 else 0 for i in range(STR_LEN_BITS)]
            raw_bits = [int(b) for byte in sb for b in
                        (1 if (byte >> (7 - j)) & 1 else 0 for j in range(8))]
            bw.w(0, 1)
            bw.w_bits(len_bits)
            bw.w_bytes(sb)
            bw.w(crc8(raw_bits), 8)
            bw.w(crc4([0] + len_bits), 4)


# ----------------------------------------------------------------------
# decoding
# ----------------------------------------------------------------------

@dataclass
class DecodedMessage:
    obj: object
    quality: dict
    records: list


def _soft_score(cand_bits, llr):
    """Log-likelihood of a candidate bit pattern given per-bit LLRs.

    LLR = log P(b=1|y)/P(b=0|y).  For candidate bit c in {+1,-1}:
        log P(b=c|y) = -softplus(-c*llr)  (exact, no additive constant).
    Stable for large |llr|.
    """
    llr = np.asarray(llr, dtype=np.float64)
    if len(llr) == 0:
        return -8.0
    c = np.where(np.asarray(cand_bits, dtype=np.int8) == 1, 1.0, -1.0)
    if len(c) != len(llr):
        return -8.0
    z = -c * llr
    out = np.where(z > 0, -z - np.log1p(np.exp(-z)), -np.log1p(np.exp(z)))
    return float(np.sum(out))


# All 256 8-bit char patterns as {+1,-1} rows: used to soft-decode a byte over
# every possible char value at once (index c == byte value).
_CHAR_C = np.array([[1.0 if (c >> (7 - j)) & 1 else -1.0 for j in range(8)]
                    for c in range(256)], dtype=np.float64)


def _softplus_vec(z):
    return np.where(z > 0, -z - np.log1p(np.exp(-z)), -np.log1p(np.exp(z)))


def _best_escape_score(llr):
    """Max over all 256 chars of log P(char | 8 LLRs) for one byte."""
    z = -_CHAR_C * np.asarray(llr, dtype=np.float64)
    return _softplus_vec(z).sum(axis=1)


def _escape_byte_ub(llr):
    """Cheap upper bound on the best char score for one byte: per-bit max
    over c in {+1,-1} of log P(c | llr), which is -softplus(-|llr|)."""
    a = np.abs(np.asarray(llr, dtype=np.float64))
    return float(np.sum(-np.log1p(np.exp(-a))))


def _soft_decode_index(bits, llr, nbits, crc_nibble):
    """Decode an n-bit integer with soft single-bit-flip search + CRC check.

    CRC-passing candidates win over higher soft score: the CRC proves the
    index restored a bit error; a wrong index can only pass by luck (1/16).
    Returns (idx, crc_ok, conf).
    """
    bits = [1 if b else 0 for b in bits]
    if len(bits) != nbits or (llr is not None and len(llr) != nbits):
        hard = 0
        for b in bits[:nbits]:
            hard = (hard << 1) | b
        return hard, False, 0.1
    hard = 0
    for b in bits:
        hard = (hard << 1) | b
    cands = [hard] + [hard ^ (1 << (nbits - 1 - i)) for i in range(nbits)]
    best = None
    for idx in cands:
        c = [1 if (idx >> (nbits - 1 - j)) & 1 else 0 for j in range(nbits)]
        s = _soft_score(c, llr)
        ok = crc4(c) == crc_nibble
        if best is None or (ok, s) > (best[0], best[1]):
            best = (ok, s, idx)
    ok, _, idx = best
    conf = 0.95 if ok else 0.5
    return idx, ok, conf


def _soft_raw_int(bits, llr, nbits, lb_hard, neg, want):
    """Soft-decode a raw integer value with 1-bit-flip search + full crc4."""
    vh = [1 if b else 0 for b in bits]
    if len(vh) != nbits or (llr is not None and len(llr) != nbits):
        v = 0
        for b in vh[:nbits]:
            v = (v << 1) | b
        return v, False, 0.1
    hard = 0
    for b in vh:
        hard = (hard << 1) | b
    cands = [hard] + [hard ^ (1 << (nbits - 1 - i)) for i in range(nbits)]
    best = None
    for val in cands:
        c = [1 if (val >> (nbits - 1 - j)) & 1 else 0 for j in range(nbits)]
        s = _soft_score(c, llr)
        ok = crc4([0, neg] + lb_hard + c) == want
        if best is None or (ok, s) > (best[0], best[1]):
            best = (ok, s, val)
    ok, _, val = best
    return val, ok, (0.95 if ok else 0.5)


class SemanticDecoder:
    def __init__(self, codebook: Codebook):
        self.cb = codebook
        KF = codebook.K_FIELD
        ks = codebook.K_STR
        self._field_paths = list(codebook.field_codewords.keys())
        self._field_C = np.array(
            [[1.0 if (cw >> (KF - 1 - i)) & 1 else -1.0 for i in range(KF)]
             for cw in codebook.field_codewords.values()], dtype=np.float64)
        self._field_logfreq = np.array([
            math.log(max(1e-9, (codebook.priors.get(p) or _DEFAULT_PRIOR).freq))
            for p in self._field_paths], dtype=np.float64)
        self._str_C = np.array(
            [[1.0 if (cw >> (ks - 1 - i)) & 1 else -1.0 for i in range(ks)]
             for cw in codebook.str_codewords.values()], dtype=np.float64)
        self._str_toks = list(codebook.str_codewords.keys())
        self._str_crcs = np.array([
            crc4([1] + [1 if (cw >> (ks - 1 - i)) & 1 else 0 for i in range(ks)])
            for cw in codebook.str_codewords.values()], dtype=np.int64)
        self._char_logp = np.array([
            math.log(max(1e-9, codebook.char_prob(chr(c)))) for c in range(256)],
            dtype=np.float64)

    def decode(self, bits: np.ndarray, llr: np.ndarray = None,
               n_bits: int = None) -> DecodedMessage:
        bits = np.asarray(bits, dtype=np.int8)
        if n_bits is None:
            n_bits = len(bits)
        if llr is None:
            llr = np.where(bits[:n_bits] == 1, 3.0, -3.0)
        else:
            llr = np.asarray(llr, dtype=np.float64)
        r = BitReader(bits[:n_bits], llr[:n_bits])
        version = r.read_int(VER_BITS)
        n_rec = r.read_int(N_REC_BITS)
        records = []
        confs = []
        alerts = []
        crc_ok_msg = True
        for _ in range(n_rec):
            if r.remaining < self.cb.K_FIELD:
                alerts.append("truncated_stream")
                break
            rec, conf, alert = self._decode_record(r)
            if rec is None and alert == "truncated":
                alerts.append("truncated_stream")
                break
            records.append(rec)
            confs.append(conf)
            if alert:
                alerts.append(alert)
        msg_crc = r.read_int(8) if r.remaining >= 8 else -1
        content = [int(b) for b in bits[:n_bits - 8]] if n_bits >= 8 else []
        crc_ok_msg = (crc8(content) == msg_crc) if msg_crc >= 0 else False
        if not crc_ok_msg:
            alerts.append("message_crc_fail")
        message_conf = min(confs) if confs else (1.0 if crc_ok_msg else 0.5)
        obj = rebuild(records)
        quality = {
            "message_conf": float(message_conf),
            "crc_ok": bool(crc_ok_msg),
            "fields": {p: c for (p, _, _), c in zip(records, confs)},
            "alerts": alerts,
            "n_records": n_rec,
        }
        return DecodedMessage(obj=obj, quality=quality, records=records)

    # ------------------------------------------------------------------
    def _decode_record(self, r):
        cb = self.cb
        KF = cb.K_FIELD
        if r.remaining < KF:
            return None, 0.0, "truncated"
        tok_bits, tok_llr = r.read(KF)
        # known field candidates (vectorized over all codewords)
        z = -self._field_C * np.asarray(tok_llr, dtype=np.float64)[None, :]
        scores = _softplus_vec(z).sum(axis=1) + self._field_logfreq
        cands = [(float(s), p) for s, p in zip(scores, self._field_paths)]
        # escape candidate (cheap bound; exact only if it can beat the best known)
        esc_score, esc_plen = self._best_escape(tok_bits, tok_llr, r)
        if esc_score > scores.max():
            esc_score, esc_plen = self._best_escape(tok_bits, tok_llr, r, exact=True)
        cands.append((esc_score, None))
        cands.sort(key=lambda x: x[0], reverse=True)
        best_score = cands[0][0]
        second_score = cands[1][0] if len(cands) > 1 else best_score - 3.0

        if cands[0][1] is None:
            lb, _ = r.read(6)
            plen = self._hard_int(lb)
            if esc_plen is not None and r.remaining >= 8 * esc_plen and abs(esc_plen - plen) <= 1:
                plen = esc_plen
            if r.remaining < 8 * plen:
                plen = 0
            pbytes, _ = r.read(8 * plen)
            field = "".join(ch for ch in bytes(int(b) for b in pbytes).decode("latin-1", "replace")
                            if 32 <= ord(ch) < 127)
            if not field:
                field = "escaped"
        else:
            field = cands[0][1]

        prior = cb.prior_for(field) or _DEFAULT_PRIOR
        tbits, tllr = r.read(2)
        best_t, best_ts = -1, -1e18
        for t in range(4):
            tp = prior.type_probs.get(t, 0.25)
            ts = _soft_score([(t >> 1) & 1, t & 1], tllr) + math.log(max(1e-9, tp))
            if ts > best_ts:
                best_ts, best_t = ts, t
        start = r.pos
        value, vconf, crc_pass, alert = self._parse_value(r, best_t, prior)
        end = r.pos

        # ---- field refinement: if a close runner-up known field reads the same
        # value bits with a passing CRC (and the winner did not), switch. ----
        if len(cands) >= 2 and (best_score - second_score) < 4.0:
            for (sc, alt) in cands[1:4]:
                if alt is None:
                    continue
                alt_prior = cb.prior_for(alt) or _DEFAULT_PRIOR
                sub = BitReader(r.bits[start:end],
                                r.llr[start:end] if r.llr is not None else None)
                aval, aconf, acrc, _ = self._parse_value(sub, best_t, alt_prior)
                if acrc and not crc_pass:
                    field = alt
                    prior = alt_prior
                    value = aval
                    vconf = aconf
                    crc_pass = True
                    best_score = sc
                    break

        margin = best_score - second_score
        field_conf = 1.0 / (1.0 + math.exp(-margin))
        final_conf = 0.6 * vconf + 0.4 * field_conf
        return (field, best_t, value), final_conf, alert

    def _best_escape(self, tok_bits, tok_llr, r, exact=False):
        """Score the 'unknown field' candidate; returns (score, path_len).

        ``exact`` computes the full 256-char MAP score per byte; otherwise a
        cheap per-bit upper bound is returned (safe: escape only needs to beat
        the best known-field candidate, and the bound only ever helps it).
        """
        prior_logp = math.log(0.03)
        if r.remaining < 6:
            return prior_logp - 3.0, None
        len_bits, len_llr = r.peek(6)
        plen = self._hard_int(len_bits)
        if r.remaining < 6 + 8 * plen:
            return prior_logp - 6.0, None
        score = prior_logp + _soft_score(len_bits, len_llr)
        if not exact:
            for bi in range(plen):
                _, bl = r.peek(8, 6 + 8 * bi)
                score += _escape_byte_ub(bl)
            return score, plen
        for bi in range(plen):
            _, bl = r.peek(8, 6 + 8 * bi)
            score += float((_best_escape_score(bl) + self._char_logp).max())
        return score, plen

    def _hard_int(self, bits):
        v = 0
        for b in bits:
            v = (v << 1) | (1 if b else 0)
        return v

    def _int_round(self, prior, v):
        if prior is not None and prior.is_int and not prior.is_const:
            return float(round(v))
        return v

    def _parse_value(self, r, typ, prior):
        cb = self.cb
        if r.remaining == 0:
            return None, 0.0, False, "truncated_value"
        if typ == T_NUM:
            is_int_bit, _ = r.read(1)
            if is_int_bit:
                flag, _ = r.read(1)
                if len(flag) and flag[0]:
                    if prior is not None and prior.is_int:
                        nb = max(1, cb.n_int_bits(prior))
                    else:
                        nb = INT_BITS
                    idx_bits, idx_llr = r.read(nb)
                    if len(idx_bits) < nb:
                        return None, 0.2, False, "truncated_int"
                    crc_nib, _ = r.read(4)
                    idx, crc_ok, conf = _soft_decode_index(idx_bits, idx_llr, nb, self._int(crc_nib))
                    if prior is not None and prior.is_int and not prior.is_const:
                        if prior.distinct_ints:
                            if idx >= len(prior.distinct_ints):
                                idx = len(prior.distinct_ints) - 1
                                crc_ok = False
                            value = float(prior.distinct_ints[idx])
                            return value, (0.95 if crc_ok else 0.5), crc_ok, None
                    return float(idx), (0.9 if crc_ok else 0.5), crc_ok, None
                sbit, _ = r.read(1)
                if len(sbit) == 0:
                    return None, 0.2, False, "truncated_int"
                lb, _ = r.read(5)
                nb = self._hard_int(lb)
                vbits, vllr = r.read(nb)
                if len(vbits) < nb:
                    return None, 0.2, False, "truncated_int"
                crc_nib, _ = r.read(4)
                neg = sbit[0]
                lb_hard = [1 if b else 0 for b in lb]
                vh = [1 if b else 0 for b in vbits]
                want = crc4([0, neg] + lb_hard + vh)
                val, crc_ok, conf = _soft_raw_int(vbits, vllr, nb, lb_hard, neg, want)
                return float(-val if neg else val), (0.95 if crc_ok else 0.5), crc_ok, None
            fbits, fllr = r.read(Q_FINE)
            fcrc, _ = r.read(4)
            cbits, cllr = r.read(Q_COARSE)
            ccrc, _ = r.read(4)
            fine, fok, fconf = _soft_decode_index(fbits, fllr, Q_FINE, self._int(fcrc))
            coarse, cok, cconf = _soft_decode_index(cbits, cllr, Q_COARSE, self._int(ccrc))
            if fok and cok:
                vf = cb.dequantize(prior, fine, exact_int=False)
                vc = cb.coarse_dequantize(prior, coarse)
                span = (prior.vmax - prior.vmin) or 1.0
                step = span / ((1 << Q_COARSE) - 1)
                if abs(vf - vc) <= 3 * step:
                    return self._int_round(prior, vf), 0.97, True, None
                else:
                    return self._int_round(prior, vf), 0.72, True, None
            elif fok:
                return self._int_round(prior, cb.dequantize(prior, fine, exact_int=False)), 0.85, True, None
            elif cok:
                return self._int_round(prior, cb.coarse_dequantize(prior, coarse)), 0.68, False, None
            else:
                    # soft-fused fallback: expectation of the fine index
                    p1 = 1.0 / (1.0 + np.exp(-np.asarray(fllr)))
                    soft_idx = 0.0
                    for k in range(Q_FINE):
                        soft_idx += p1[k] * (1 << (Q_FINE - 1 - k))
                    v = cb.dequantize(prior, int(round(soft_idx)), exact_int=False)
                    return self._int_round(prior, v), 0.4, False, None
        elif typ == T_STR:
            known_bit, _ = r.read(1)
            if len(known_bit) and known_bit[0]:
                tok_bits, tok_llr = r.read(cb.K_STR)
                if len(tok_bits) < cb.K_STR:
                    return None, 0.2, False, "truncated_value"
                crc_nib, _ = r.read(4)
                z = -self._str_C * np.asarray(tok_llr, dtype=np.float64)[None, :]
                sv = _softplus_vec(z).sum(axis=1)
                want = self._int(crc_nib)
                okmask = self._str_crcs == want
                if okmask.any():
                    chosen = int(np.argmax(np.where(okmask, sv, -np.inf)))
                else:
                    chosen = int(np.argmax(sv))
                best = self._str_toks[chosen]
                ok = bool(okmask[chosen])
                return best, (0.95 if ok else 0.55), ok, None
            else:
                len_bits, _ = r.read(STR_LEN_BITS)
                slen = self._hard_int(len_bits)
                chars = []
                second = []
                gaps = []
                for _ in range(slen):
                    bb, bl = r.read(8)
                    if len(bl) < 8:
                        break
                    sc = _best_escape_score(bl) + self._char_logp
                    order = np.argsort(sc)[::-1]
                    chars.append(int(order[0]))
                    second.append(int(order[1]) if len(order) > 1 else int(order[0]))
                    gaps.append(float(sc[order[0]]) - (float(sc[order[1]]) if len(order) > 1 else 0.0))
                content_crc = r.read_int(8) if r.remaining >= 8 else -1
                crc_nib, _ = r.read(4)
                length_ok = crc4([0] + [int(b) for b in len_bits]) == self._int(crc_nib)
                if content_crc >= 0:
                    def _bits_of(chars_list):
                        out = []
                        for c in chars_list:
                            for j in range(8):
                                out.append((c >> (7 - j)) & 1)
                        return out
                    sel = list(chars)
                    ok = crc8(_bits_of(sel)) == content_crc
                    if not ok:
                        for i in sorted(range(len(sel)), key=lambda i: (gaps[i], i)):
                            alt = list(sel)
                            alt[i] = second[i]
                            if crc8(_bits_of(alt)) == content_crc:
                                sel = alt
                                ok = True
                                break
                else:
                    sel = list(chars)
                    ok = False
                s = "".join(chr(c) if 32 <= c < 127 else "?" for c in sel)
                return s, (0.9 if ok else 0.5), (ok or length_ok), None
        elif typ == T_BOOL:
            b, _ = r.read(1)
            crc_nib, _ = r.read(4)
            bv = int(b[0]) if len(b) else 0
            ok = crc4([bv]) == self._int(crc_nib)
            return bool(bv), (0.95 if ok else 0.5), ok, None
        else:
            crc_nib, _ = r.read(4)
            ok = crc4([]) == self._int(crc_nib)
            return None, (0.97 if ok else 0.55), ok, None

    def _int(self, arr):
        v = 0
        for b in arr:
            v = (v << 1) | (1 if b else 0)
        return v
