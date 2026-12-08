"""BSC head-to-head harness for the four channel-code baselines (webApp demo).

Runs LDPC, polar, convolutional (Viterbi) and Reed-Solomon codecs over a binary
symmetric channel at a chosen flip probability and reports per-codec BER (info
bits), BLER, rate and decode time.  All codecs transmit on the same BSC; the
flip probability is the only channel knob, so the table is a direct head-to-head.

BER convention (uniform across codecs): a frame the decoder cannot recover
counts as its whole information payload in error (polar CRC rejection, RS decode
failure), matching the ``comparisons/bench_codes.py`` benchmark.
"""
from __future__ import annotations

import math
import time

import numpy as np

from semcom import rs
from semcom.channels import BSCChannel
from comparisons.ldpc import LDPCCodec
from comparisons.polar import PolarCodec
from comparisons.convcodes import conv_encode, soft_viterbi

LDPC = LDPCCodec()
POLAR = PolarCodec()
RS_CODE = rs.ReedSolomon(191)
CONV_L = 512


def bsc_llr(soft, p):
    """Channel LLR for a BSC of flip probability ``p`` (positive <-> bit 1)."""
    if p <= 0.0:
        return np.where(soft < 0, 1e9, -1e9)
    if p >= 0.5:
        return np.zeros_like(soft)
    return -math.log((1.0 - p) / p) * soft


def _row(name, n, k, err, bad, frames, dt):
    return {
        "name": name,
        "n": n,
        "k": k,
        "rate": round(k / n, 3),
        "ber": err / (frames * k),
        "bler": bad / frames,
        "decode_ms": round(1000.0 * dt, 1),
    }


def run_ldpc(p, n, rng):
    ch = BSCChannel(p, rng)
    err = bad = 0
    t0 = time.perf_counter()
    for _ in range(n):
        info = rng.integers(0, 2, LDPC.k, np.int8)
        cw = LDPC.encode(info)
        out, _ = LDPC.decode(bsc_llr(ch.transmit(cw).soft, p), max_iter=20)
        oi = LDPC.extract_info(out)
        err += int(np.count_nonzero(oi != info))
        bad += int(np.any(oi != info))
    dt = time.perf_counter() - t0
    return _row("LDPC", LDPC.n, LDPC.k, err, bad, n, dt)


def run_polar(p, n, rng):
    ch = BSCChannel(p, rng)
    err = bad = 0
    t0 = time.perf_counter()
    for _ in range(n):
        bits = rng.integers(0, 2, POLAR.payload, np.int8)
        cw = POLAR.encode_payload(bits)
        out = POLAR.decode_block(bsc_llr(ch.transmit(cw).soft, p))
        if out is None or not np.array_equal(out, bits):
            bad += 1
            err += POLAR.payload
    dt = time.perf_counter() - t0
    return _row("Polar", POLAR.n, POLAR.payload, err, bad, n, dt)


def run_conv(p, n, rng):
    ch = BSCChannel(p, rng)
    L = CONV_L
    err = bad = 0
    t0 = time.perf_counter()
    for _ in range(n):
        bits = rng.integers(0, 2, L, np.int8)
        cw = conv_encode(bits)
        out = np.asarray(soft_viterbi(np.asarray(ch.transmit(cw).soft, float), L), np.int8)
        err += int(np.count_nonzero(out != bits))
        bad += int(not np.array_equal(out, bits))
    dt = time.perf_counter() - t0
    return _row("Conv (2,1,7)", 2 * (L + 6), L, err, bad, n, dt)


def run_rs(p, n, rng):
    ch = BSCChannel(p, rng)
    max_eras = None if p < 0.025 else 20
    err = bad = 0
    t0 = time.perf_counter()
    for _ in range(n):
        msg = rng.integers(0, 256, RS_CODE.k, np.uint8)
        cw = RS_CODE.encode(msg)
        res = ch.transmit(np.unpackbits(cw))
        hb = (res.soft < 0).astype(np.uint8)
        sym = np.abs(bsc_llr(res.soft, p)).reshape(-1, 8).mean(axis=1)
        try:
            m, _ = RS_CODE.decode_soft(np.packbits(hb), sym, max_erasures=max_eras)
        except rs.ReedSolomonError:
            bad += 1
            err += 8 * RS_CODE.k
        else:
            if not np.array_equal(m, msg):
                bad += 1
                err += int(np.unpackbits(np.bitwise_xor(m, msg)).sum())
    dt = time.perf_counter() - t0
    return _row("RS(255,191)", 8 * RS_CODE.n, 8 * RS_CODE.k, err, bad, n, dt)


def run_all(flip_p: float, n: int, seed: int = 42) -> list:
    """Run the four codecs over one BSC; returns their result rows."""
    rng = np.random.default_rng(seed)
    return [
        run_ldpc(flip_p, n, rng),
        run_polar(flip_p, n, rng),
        run_conv(flip_p, n, rng),
        run_rs(flip_p, n, rng),
    ]
