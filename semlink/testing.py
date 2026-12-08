"""Channel-simulation tooling for testing resilience (dev/demo use).

Simulates a BSC link for the semantic stream: repetition FEC (adaptive R),
bit flips, soft-combining, then a single MAP decode.  ``run_noisy_demo`` also
measures the classic bit-by-bit baseline (RS(255,191) + soft-erasure decoding)
for comparison.
"""

from __future__ import annotations

import json

import numpy as np

from semcom import rs, fec
from semcom.codebook import Codebook
from semcom.codec import SemanticEncoder, SemanticDecoder

from .metrics import meaning_score


def choose_repetition(flip_p: float) -> int:
    """Repetition budget that grows with channel damage (link adaptation)."""
    if flip_p <= 0.002:
        return 1
    if flip_p <= 0.01:
        return 3
    if flip_p <= 0.03:
        return 5
    return 7


def noisy_sem_roundtrip(cb: Codebook, msg, flip_p: float, rng=None):
    """Encode -> repeat (adaptive R) -> BSC -> soft-combine -> MAP decode.

    Returns (DecodedMessage, R, sem_bit_count).
    """
    rng = rng or np.random.default_rng(1234)
    enc = SemanticEncoder(cb)
    dec = SemanticDecoder(cb)
    sem_bits = enc.encode(msg).bits
    R = choose_repetition(flip_p)
    rep = fec.repeat(sem_bits, R)
    soft = 1.0 - 2.0 * rep.astype(np.float64)   # bit 1 -> -1, bit 0 -> +1
    flip = rng.random(rep.size) < flip_p
    soft = np.where(flip, -soft, soft)
    llr = -3.0 * soft
    hb = (soft < 0).astype(np.int8)
    hb, cllr = fec.soft_combine(hb, llr, sem_bits.size, R)
    dm = dec.decode(hb, cllr, n_bits=sem_bits.size)
    return dm, R, int(sem_bits.size)


def run_noisy_demo(cb: Codebook, messages, flip_p: float, rng=None) -> dict:
    """Semantic-vs-RS(255,191) comparison over a BSC channel."""
    rng = rng or np.random.default_rng(7)
    enc = SemanticEncoder(cb)
    dec = SemanticDecoder(cb)
    code = rs.ReedSolomon(191)
    # Demo-latency bound: at heavy damage the soft-erasure climb (up to 63
    # trials of Berlekamp-Massey per codeword) dominates the request.  Capping
    # at 40 changes nothing while flip < 0.025 (v* <= ~12); above that the
    # baseline is ~0% regardless.  The full benchmark uses no cap.
    max_eras = None if flip_p < 0.025 else 40
    R = choose_repetition(flip_p)
    rows = []
    for msg in messages:
        # ---- semantic path ----
        sem_bits = enc.encode(msg).bits
        rep = fec.repeat(sem_bits, R)
        soft = 1.0 - 2.0 * rep.astype(np.float64)
        flip = rng.random(rep.size) < flip_p
        soft = np.where(flip, -soft, soft)
        llr = -3.0 * soft
        hb = (soft < 0).astype(np.int8)
        hb, cllr = fec.soft_combine(hb, llr, sem_bits.size, R)
        dm = dec.decode(hb, cllr, n_bits=sem_bits.size)
        sem_meaning = meaning_score(msg, dm.obj, cb)["meaning"]
        sem_conf = dm.quality["message_conf"]

        # ---- baseline path: RS(255,191) + soft-erasure decode ----
        jb = json.dumps(msg, separators=(",", ":")).encode()
        base_bits = np.concatenate([np.unpackbits(c) for c in
                                    [code.encode(b) for b in rs.split_blocks(jb, code.k)]])
        soft = 1.0 - 2.0 * base_bits.astype(np.float64)
        flip = rng.random(base_bits.size) < flip_p
        soft = np.where(flip, -soft, soft)
        llr = -3.0 * soft
        hb = (soft < 0).astype(np.int8)
        base_meaning = 0.0
        n_cw = hb.size // (8 * code.n)
        if n_cw > 0:
            dec_bytes = bytearray()
            ok = True
            for i in range(n_cw):
                sl = slice(i * 8 * code.n, (i + 1) * 8 * code.n)
                cw_b = np.packbits(hb[sl])
                cw_l = np.abs(llr[sl]).reshape(-1, 8).mean(axis=1)
                try:
                    m, _ = code.decode_soft(cw_b, cw_l, max_erasures=max_eras)
                except rs.ReedSolomonError:
                    ok = False
                    break
                dec_bytes.extend(bytes(m.tolist()))
            if ok:
                try:
                    base_meaning = meaning_score(msg, json.loads(dec_bytes[:len(jb)].decode()), cb)["meaning"]
                except Exception:
                    base_meaning = 0.0

        rows.append({
            "i": len(rows),
            "sem_meaning": round(sem_meaning * 100, 1),
            "sem_conf": round(sem_conf, 3),
            "alerts": list(dm.quality.get("alerts", [])),
            "base_meaning": round(base_meaning * 100, 1),
            "sem_bits": int(sem_bits.size),
            "base_bits": int(base_bits.size),
        })
    n = max(1, len(rows))
    return {
        "flip_p": flip_p,
        "R": R,
        "n": len(rows),
        "note": "baseline erasure search capped at 40/63 trials for demo latency "
                "(identical to the benchmark for flip < 0.025)",
        "summary": {
            "sem_mean": round(sum(r["sem_meaning"] for r in rows) / n, 1),
            "sem_min": round(min(r["sem_meaning"] for r in rows), 1) if rows else 0.0,
            "base_mean": round(sum(r["base_meaning"] for r in rows) / n, 1),
            "base_min": round(min(r["base_meaning"] for r in rows), 1) if rows else 0.0,
        },
        "rows": rows,
    }
