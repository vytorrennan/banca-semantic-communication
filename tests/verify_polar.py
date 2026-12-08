"""Verification of the polar codec (comparisons/polar.py).

Regression test for the SC/SCL g-node: the update for the right child must use
the polar transform of the left-half decoded bits, (uL . G) [t], NOT the raw
leaf bit uL[t].  The old formula decoded the wrong bits and gave ~44% BER at
every SNR.  Run:  python tests/verify_polar.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from comparisons.polar import PolarCodec, _polar_transform, _f
from semcom.channels import AWGNChannel


def test_transform():
    F = np.array([[1, 0], [1, 1]], np.int8)
    G = np.ones((1, 1), dtype=np.int8)
    for _ in range(8):
        G = np.kron(G, F)
    rng = np.random.default_rng(0)
    for t in range(5):
        u = rng.integers(0, 2, 256, dtype=np.int8)
        x = _polar_transform(u)
        assert np.array_equal((u @ G) % 2, x)     # x = u . G with G = F^{otimes m}
        assert np.array_equal(_polar_transform(x), u)  # G self-inverse
    print("transform (u . F^{otimes m}, self-inverse) OK")


def sc_all_info(llr_in, n):
    """SC decoder, all bits info, using the corrected g-node."""
    llr = np.asarray(llr_in, dtype=np.float64).copy()
    u = np.zeros(n, np.int8)

    def rec(lo, length):
        if length == 1:
            u[lo] = 1 if llr[lo] > 0 else 0
            return
        half = length // 2
        f = np.array([_f(llr[lo + t], llr[lo + t + half]) for t in range(half)])
        save = llr.copy()
        llr[lo:lo + half] = f
        rec(lo, half)
        a = _polar_transform(u[lo:lo + half])  # (uL . G)[t], not raw leaf bits
        llr[lo + half:lo + length] = (save[lo + half:lo + length]
                                      + (1.0 - 2.0 * a) * save[lo:lo + half])
        rec(lo + half, half)

    rec(0, n)
    return u


def test_sc_noiseless_all_info():
    """Regression: with the wrong (raw-leaf) g-node this fails at n>=4."""
    rng = np.random.default_rng(1)
    for m in range(1, 9):
        n = 2 ** m
        for t in range(10):
            u0 = rng.integers(0, 2, n, dtype=np.int8)
            x = _polar_transform(u0)
            llr = np.where(x == 1, 100.0, -100.0)
            assert np.array_equal(sc_all_info(llr, n), u0), (m, t)
    print("SC noiseless all-info recovery OK (n=2..256)")


def test_noiseless_roundtrip():
    rng = np.random.default_rng(2)
    pc = PolarCodec()
    for t in range(20):
        bits = rng.integers(0, 2, pc.payload, dtype=np.int8)
        cw = pc.encode_payload(bits)
        llr = np.where(cw == 1, 100.0, -100.0)
        out = pc.decode_block(llr)
        assert out is not None and np.array_equal(out, bits), t
    print("noiseless CA-SCL round-trip OK")


def test_awgn_recovery():
    rng = np.random.default_rng(3)
    pc = PolarCodec()
    ch = AWGNChannel(3.0, rng)
    sigma2 = ch.sigma2
    exact = 0
    N = 100
    for t in range(N):
        bits = rng.integers(0, 2, pc.payload, dtype=np.int8)
        cw = pc.encode_payload(bits)
        res = ch.transmit(cw)
        llr = -2.0 * res.soft / sigma2
        out = pc.decode_block(llr)
        if out is not None and np.array_equal(out, bits):
            exact += 1
    assert exact >= 95, exact
    print(f"AWGN 3 dB exact recovery {exact}/{N} OK")


def test_crc_rejection():
    rng = np.random.default_rng(4)
    pc = PolarCodec()
    ch = AWGNChannel(-2.0, rng)
    sigma2 = ch.sigma2
    rejects = 0
    N = 50
    for t in range(N):
        bits = rng.integers(0, 2, pc.payload, dtype=np.int8)
        cw = pc.encode_payload(bits)
        res = ch.transmit(cw)
        llr = -2.0 * res.soft / sigma2
        out = pc.decode_block(llr)
        if out is None:
            rejects += 1
    assert rejects >= 30, rejects  # heavily corrupted blocks mostly rejected
    print(f"CRC rejection at -2 dB: {rejects}/{N} blocks rejected OK")


if __name__ == "__main__":
    test_transform()
    test_sc_noiseless_all_info()
    test_noiseless_roundtrip()
    test_awgn_recovery()
    test_crc_rejection()
    print("\nALL POLAR TESTS PASSED")
