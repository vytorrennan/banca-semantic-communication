"""Brute-force verification of the Reed-Solomon errors+erasures decoder.

Tries random (errors, erasures) patterns within the correction bound and asserts
exact recovery.  Run:  python tests/verify_rs.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from semcom import rs


def test_gf():
    # field properties
    for _ in range(200):
        a, b, c = np.random.randint(0, 256, 3).tolist()
        assert rs.gf_mul(a, b) == rs.gf_mul(b, a)
        assert rs.gf_mul(rs.gf_mul(a, b), c) == rs.gf_mul(a, rs.gf_mul(b, c))
        if a != 0 and b != 0:
            assert rs.gf_div(rs.gf_mul(a, b), b) == a
    assert rs.gf_mul(0, 5) == 0
    assert rs.gf_mul(1, 5) == 5
    print("GF arithmetic OK")


def test_errors_only():
    rng = np.random.default_rng(42)
    for k in (223, 191, 127):
        code = rs.ReedSolomon(k)
        t = code.t
        for trial in range(60):
            msg = rng.integers(0, 256, k).astype(np.uint8)
            cw = code.encode(msg)
            nerr = rng.integers(0, t + 1)
            pos = rng.choice(code.n, size=nerr, replace=False)
            rx = cw.copy()
            rx[pos] ^= rng.integers(1, 256, size=nerr).astype(np.uint8)
            m2, _ = code.decode(rx)
            assert np.array_equal(m2, msg), (k, trial, nerr)
    print("errors-only decode OK")


def test_erasures_only():
    rng = np.random.default_rng(7)
    for k in (223, 127):
        code = rs.ReedSolomon(k)
        maxv = code.d - 1
        for trial in range(60):
            msg = rng.integers(0, 256, k).astype(np.uint8)
            cw = code.encode(msg)
            v = rng.integers(0, min(maxv, 40) + 1)
            pos = rng.choice(code.n, size=v, replace=False)
            rx = cw.copy()
            rx[pos] = 0  # erasure
            m2, _ = code.decode(rx, erasures=pos)
            assert np.array_equal(m2, msg), (k, trial, v)
    print("erasures-only decode OK")


def test_errors_and_erasures():
    rng = np.random.default_rng(99)
    for k in (191, 127):
        code = rs.ReedSolomon(k)
        for trial in range(60):
            msg = rng.integers(0, 256, k).astype(np.uint8)
            cw = code.encode(msg)
            v = rng.integers(0, min(code.d, 24))
            remaining = code.d - 1 - v
            nerr = rng.integers(0, remaining // 2 + 1)
            allpos = rng.choice(code.n, size=v + nerr, replace=False)
            epos = allpos[:nerr]
            pos = allpos[nerr:]
            rx = cw.copy()
            rx[pos] = 0
            rx[epos] ^= rng.integers(1, 256, size=nerr).astype(np.uint8)
            m2, _ = code.decode(rx, erasures=pos)
            assert np.array_equal(m2, msg), (k, trial, v, nerr)
    print("errors+erasures decode OK")


def test_at_boundary():
    rng = np.random.default_rng(3)
    k = 127
    code = rs.ReedSolomon(k)  # t = (255-127)/2 = 64
    msg = rng.integers(0, 256, k).astype(np.uint8)
    cw = code.encode(msg)
    nerr = code.t
    pos = rng.choice(code.n, size=nerr, replace=False)
    rx = cw.copy()
    rx[pos] ^= rng.integers(1, 256, size=nerr).astype(np.uint8)
    m2, _ = code.decode(rx)
    assert np.array_equal(m2, msg)
    print("boundary t errors OK")


def test_soft_decode():
    rng = np.random.default_rng(11)
    k = 127
    code = rs.ReedSolomon(k)
    t = code.t
    for trial in range(100):
        msg = rng.integers(0, 256, k).astype(np.uint8)
        cw = code.encode(msg)
        bits = np.unpackbits(cw)
        nerr_bits = rng.integers(0, 15)
        pos = rng.choice(len(bits), size=nerr_bits, replace=False)
        rx_bits = bits.copy()
        rx_bits[pos] ^= 1
        # fake LLR: +5 where bit==0, -5 where bit==1, corrupted bits get |llr|~0.5
        llr = np.where(rx_bits == 0, 5.0, -5.0)
        llr[pos] = rng.choice([0.4, -0.3, 0.2, -0.6])
        hard = np.unpackbits(cw).copy()
        # recompute hard from rx_bits
        hard = rx_bits
        msgs = np.packbits(hard)
        m2, _ = code.decode_soft(msgs, llr)
        assert np.array_equal(m2, msg), trial
    print("soft decode OK")


if __name__ == "__main__":
    test_gf()
    test_errors_only()
    test_erasures_only()
    test_errors_and_erasures()
    test_at_boundary()
    test_soft_decode()
    print("\nALL RS TESTS PASSED")
