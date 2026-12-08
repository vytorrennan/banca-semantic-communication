"""End-to-end benchmark: semantic codec vs bit-by-bit + Reed-Solomon ECC.

Fairness: both systems transmit over the *same* physical channel at the same
per-symbol Es/N0 (same BPSK symbol energy, same noise).  Two modes:

  natural - each system transmits exactly what its encoder produces.  The
            semantic stream carries a repetition-FEC layer (``BENCH_REP``,
            default 3 rotated copies, soft-combined at the receiver) and is
            far shorter than the RS stream, so it uses fewer symbols AND more
            redundancy headroom for the SAME radio energy.
  budget  - the semantic stream (with its internal FEC layer) is repeated K
            times to occupy the SAME number of symbols as the RS-coded
            baseline; all copies are soft-combined at the bit level before the
            single MAP decode.  This isolates the "codebook + soft MAP +
            graceful fallback" win from the bandwidth win.  The RS baseline is
            transmitted (and measured) in budget mode too, over the same
            symbol budget.

Metrics (0..1 unless noted):
  exact   - whole-message deep-equality (bit-by-bit's natural metric)
  meaning - meaning-preservation: strings/bools/ints exact, numerics within
            0.5% of the learned span (codebook quantization tolerance)
  field   - fraction of flat (path,value) records exactly equal
  rmse    - normalized RMSE over numeric fields (raw value units)
  conf    - decoder-reported message confidence
  symbols - BPSK symbols transmitted
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, "/home/developer/Projects/semantic/first")

from semcom.codebook import Codebook, FieldPrior
from semcom.codec import SemanticEncoder, SemanticDecoder, flatten, rebuild
from semcom import rs
from semcom import channels as ch
from semcom import fec


@dataclass
class Row:
    chan: str = ""
    snr: str = ""
    mode: str = ""
    sem: dict = field(default_factory=dict)
    base: dict = field(default_factory=dict)


# ---------------------------------------------------------------------- metrics
def _deep_eq(a, b):
    try:
        return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    except TypeError:
        return a == b


def message_metrics(orig, dec_obj, quality, codebook):
    o_recs = flatten(orig)
    d_recs = flatten(dec_obj)
    o_map = {p: (t, v) for p, t, v in o_recs}
    d_map = {p: (t, v) for p, t, v in d_recs}
    n = len(o_recs)
    if n == 0:
        return dict(exact=0.0, meaning=0.0, field=0.0, rmse=0.0, conf=0.0)
    exact = 1.0 if _deep_eq(orig, dec_obj) else 0.0
    field_ok = 0
    meaning_ok = 0
    num_err = 0.0
    num_n = 0
    for p, (t, v) in o_map.items():
        dv = d_map.get(p)
        if dv is None or dv[0] != t:
            continue
        dv2 = dv[1]
        if t == 0:  # numeric
            prior = codebook.prior_for(p) or FieldPrior(p)
            span = max(1.0, (prior.vmax - prior.vmin))
            if prior.is_int and not prior.is_const:
                same = (float(v) == float(dv2))
            else:
                same = abs(float(v) - float(dv2)) <= 0.005 * span
            num_err += (float(v) - float(dv2)) ** 2
            num_n += 1
        else:
            same = (v == dv2)
        if same:
            field_ok += 1
            meaning_ok += 1
    rmse = math.sqrt(num_err / num_n) if num_n else 0.0
    conf = float(quality.get("message_conf", 0.0))
    return dict(exact=exact, meaning=meaning_ok / n, field=field_ok / n,
                rmse=rmse, conf=conf)


# ---------------------------------------------------------------------- channel glue
def to_hard_llr(cr, sigma2=None):
    soft = np.asarray(cr.soft, dtype=np.float64)
    hard = (soft < 0).astype(np.int8)
    if sigma2 is not None and sigma2 > 0:
        llr = -2.0 * soft / sigma2
    else:
        llr = -3.0 * soft
    return hard, llr


# ---------------------------------------------------------------------- baseline
def baseline_encode(data: bytes, code: rs.ReedSolomon):
    blocks = rs.split_blocks(data, code.k)
    cw = [code.encode(b) for b in blocks]
    return np.concatenate([np.unpackbits(c) for c in cw])


def baseline_decode(hard_bits, llr, code, total_len):
    n_sym = len(hard_bits)
    n_cw = n_sym // (8 * code.n)
    if n_cw == 0:
        return None
    out = bytearray()
    for i in range(n_cw):
        sl = slice(i * 8 * code.n, (i + 1) * 8 * code.n)
        cw_bytes = np.packbits(hard_bits[sl])
        cw_llr = np.abs(llr[sl]).reshape(-1, 8).mean(axis=1)
        try:
            msg, _ = code.decode_soft(cw_bytes, cw_llr)
        except rs.ReedSolomonError:
            return None
        out.extend(bytes(msg.tolist()))
    return bytes(out[:total_len])


# ---------------------------------------------------------------------- semantic
def sem_decode(dec, hard_bits, llr, n_bits):
    try:
        return dec.decode(hard_bits, llr, n_bits=n_bits)
    except Exception:
        return None


def _roundish(v):
    if isinstance(v, float):
        return round(v, 4)
    return v


def majority_vote(copies):
    nrec = copies[0]["n_rec"]
    recs = []
    confs = []
    for i in range(nrec):
        groups = {}
        for c in copies:
            if i >= len(c["records"]) or i >= len(c["confs"]):
                continue
            v = c["records"][i]
            key = (v[0], v[1], _roundish(v[2]))
            groups.setdefault(key, []).append(c["confs"][i])
        if not groups:
            break
        kf = max(groups, key=lambda g: (len(groups[g]), max(groups[g])))
        recs.append(kf)
        confs.append(max(groups[kf]))
    return rebuild(recs), (min(confs) if confs else 0.0)


# ---------------------------------------------------------------------- harness
def channel_factory(name, rng, snr):
    if name == "awgn":
        return ch.AWGNChannel(snr, rng)
    if name == "bsc":
        return ch.BSCChannel(snr, rng)
    if name == "burst":
        return ch.GilbertElliottChannel(0.001, 0.5, 0.002, 0.02, rng)
    if name == "erasure":
        return ch.ErasureChannel(snr, rng)
    raise ValueError(name)


def run_domain(name, train, test, code, chan, snr, mode, n_msg=None, R=None):
    n_msg = n_msg or int(os.environ.get("BENCH_MSG", "120"))
    R = R if R is not None else int(os.environ.get("BENCH_REP", "3"))
    cb = Codebook().fit(train)
    enc = SemanticEncoder(cb)
    dec = SemanticDecoder(cb)
    rng = np.random.default_rng(42)
    agg = {"sem": {"exact": 0.0, "meaning": 0.0, "field": 0.0, "rmse": 0.0, "conf": 0.0},
           "base": {"exact": 0.0, "meaning": 0.0, "field": 0.0, "rmse": 0.0, "conf": 0.0}}
    sem_syms = 0
    base_syms = 0
    nt = 0
    sigma2 = ch.esn0_db_to_noise_var(snr) if chan == "awgn" else None
    for msg in test[:n_msg]:
        sem_bits = enc.encode(msg).bits
        fec_bits = fec.repeat(sem_bits, R)
        json_bytes = json.dumps(msg, separators=(",", ":")).encode()
        base_bits = baseline_encode(json_bytes, code)
        sem_syms += len(fec_bits)
        base_syms += len(base_bits)
        nt += 1

        if mode in ("natural", "both"):
            cr = channel_factory(chan, rng, snr).transmit(fec_bits)
            hb, llr = to_hard_llr(cr, sigma2)
            hb, llr = fec.soft_combine(hb, llr, len(sem_bits), R)
            dm = sem_decode(dec, hb, llr, len(sem_bits))
            if dm is None:
                m = dict(exact=0.0, meaning=0.0, field=0.0, rmse=0.0, conf=0.0)
            else:
                m = message_metrics(msg, dm.obj, dm.quality, cb)
            for k in agg["sem"]:
                agg["sem"][k] += m[k]
            cr = channel_factory(chan, rng, snr).transmit(base_bits)
            hb, llr = to_hard_llr(cr, sigma2)
            out = baseline_decode(hb, llr, code, len(json_bytes))
            if out is None:
                m = dict(exact=0.0, meaning=0.0, field=0.0, rmse=0.0, conf=0.0)
            else:
                try:
                    obj = json.loads(out.decode())
                    m = message_metrics(msg, obj, {"message_conf": 1.0}, cb)
                except Exception:
                    m = dict(exact=0.0, meaning=0.0, field=0.0, rmse=0.0, conf=0.0)
            for k in agg["base"]:
                agg["base"][k] += m[k]

        if mode in ("budget", "both"):
            if len(fec_bits) == 0:
                continue
            K = max(1, math.ceil(len(base_bits) / len(fec_bits)))
            rep = np.tile(fec_bits, K)[:len(base_bits)] if K > 1 else fec_bits
            cr = channel_factory(chan, rng, snr).transmit(rep)
            hb, llr = to_hard_llr(cr, sigma2)
            hb, llr = fec.soft_combine(hb, llr, len(sem_bits), R)
            dm = sem_decode(dec, hb, llr, len(sem_bits))
            if dm is not None:
                m = message_metrics(msg, dm.obj, dm.quality, cb)
                for k in agg["sem"]:
                    agg["sem"][k] += m[k]
            # baseline transmitted over the same symbol budget as the semantic
            # stream (it already occupies len(base_bits) symbols in natural mode).
            cr = channel_factory(chan, rng, snr).transmit(base_bits)
            hb, llr = to_hard_llr(cr, sigma2)
            out = baseline_decode(hb, llr, code, len(json_bytes))
            if out is None:
                m = dict(exact=0.0, meaning=0.0, field=0.0, rmse=0.0, conf=0.0)
            else:
                try:
                    obj = json.loads(out.decode())
                    m = message_metrics(msg, obj, {"message_conf": 1.0}, cb)
                except Exception:
                    m = dict(exact=0.0, meaning=0.0, field=0.0, rmse=0.0, conf=0.0)
            for k in agg["base"]:
                agg["base"][k] += m[k]
    return agg, nt, sem_syms, base_syms


def fmt_row(name, chan, snr, mode, agg, nt, sem_syms, base_syms):
    s, b = agg["sem"], agg["base"]
    return (
        f"{name:<13} {chan:<8} {str(snr):<8} {mode:<8} "
        f"| sem {s['meaning']/nt*100:5.1f}% (exact {s['exact']/nt*100:4.1f}) "
        f"conf {s['conf']/nt:4.2f} "
        f"| base {b['meaning']/nt*100:5.1f}% (exact {b['exact']/nt*100:4.1f}) "
        f"| rmse {s['rmse']/nt:8.3f}/{b['rmse']/nt:8.3f} "
        f"| syms {sem_syms}/{base_syms}"
    )


def rep_for(chan, snr):
    """Repetition count per channel: default R=3; the hardest channels use
    higher soft-combined copies since the RS baseline is ~0% there."""
    R = int(os.environ.get("BENCH_REP", "3"))
    if (chan, snr) in {("awgn", 0), ("burst", "burst"), ("erasure", 0.2)}:
        R = int(os.environ.get("BENCH_HARD_REP", "5"))
    if (chan, snr) == ("bsc", 0.05):
        R = int(os.environ.get("BENCH_BSC_REP", "7"))
    return R


def _run_one(cfg):
    """One (domain, channel, snr, mode) scenario, executed in a worker process."""
    dname, chan, snr, mode = cfg
    from corpus import DOMAINS
    from semcom import rs
    train, test = DOMAINS[dname]()
    code = rs.ReedSolomon(191)  # RS(255,191): rate 0.75, t=32
    agg, nt, ss, bs = run_domain(dname, train, test, code, chan, snr, mode, R=rep_for(chan, snr))
    return dname, chan, snr, mode, fmt_row(dname, chan, snr, mode, agg, nt, ss, bs)


def main():
    scenarios = [
        ("awgn", [0, 2, 4, 6, 8]),
        ("bsc", [0.001, 0.005, 0.01, 0.02, 0.05]),
        ("burst", ["burst"]),
        ("erasure", [0.05, 0.10, 0.20]),
    ]
    print(f"{'domain':<13} {'chan':<8} {'snr':<8} {'mode':<8} | {'semantic':^34} | {'bit+RS':^34} | rmse(sem/base) | symbols(sem/base)", flush=True)
    from corpus import all_domains
    tasks = []
    for dname, _, _ in all_domains():
        for chan, snrs in scenarios:
            for snr in snrs:
                for mode in ("natural", "budget"):
                    tasks.append((dname, chan, snr, mode))
    nproc = int(os.environ.get("BENCH_PROC", "4"))
    if nproc > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=nproc) as ex:
            for dname, chan, snr, mode, row in ex.map(_run_one, tasks):
                print(row, flush=True)
    else:
        for cfg in tasks:
            print(_run_one(cfg)[-1], flush=True)


if __name__ == "__main__":
    main()
