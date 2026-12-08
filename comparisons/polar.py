"""Polar codec (Tier 3 baseline) -- rate-1/2 polar code, SC-List (SCL) decoding.

Block length n=256, k=136 "information" subchannels of which 8 carry a CRC-8
over the 128 payload bits (CA-SCL): the decoder keeps L=8 candidate paths and
selects the best one whose CRC passes.  Subchannel reliability comes from the
**Gaussian approximation** of the LLR mean (Trifonov), computed at the design
SNR ``design_snr_db`` -- the standard AWGN design point for polar codes.  (The
plain BEC Bhattacharyya recursion ranks channels differently and is a poor
frozen-set choice on the AWGN/BPSK link used by the benchmark.)

Frame:  payload(128 bits) -> CRC8(8 bits) -> polar block(256 bits).
Effective rate = 128/256 = 0.5, equal to the LDPC baseline.

LLR convention matches the rest of the codebase:
    LLR = log P(b=1)/P(b=0)   (positive LLR => bit 1),
so the same channel LLRs fed to the semantic / RS / Viterbi decoders are fed
here unchanged.  With this convention the min-sum f-node is
    f = -sign(a)*sign(b)*min(|a|,|b|)
and the g-node is  g = b + (1 - 2*u_left) * a.
"""
from __future__ import annotations

import numpy as np

from semcom.bits import crc8

N_POLAR = 256
K_POLAR = 136
CRC_BITS = 8
PAYLOAD = K_POLAR - CRC_BITS          # 128
L_POLAR = 8


def _phi(x):
    """Approx. of the Gaussian-approximation function phi(x) (Trifonov)."""
    x = np.asarray(x, dtype=np.float64)
    return np.where(x < 60.0,
                    np.exp(-0.4527 * np.power(x, 0.86) + 0.0218),
                    np.sqrt(np.pi / x) * np.exp(-x / 4.0) * (1.0 - 1.0 / (7.0 * x)))


def _phi_inv(y):
    lo, hi = 1e-6, 1000.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _phi(mid) > y:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _ga_order(n, mu0):
    """Subchannels sorted by reliability (ascending Z = best first) via GA."""
    mu = np.full(n, float(mu0))
    m = int(np.log2(n))
    for i in range(1, m + 1):
        step = 1 << i
        half = step // 2
        for j in range(0, n, step):
            for h in range(half):
                a = mu[j + h]
                b = mu[j + h + half]
                p = 1.0 - (1.0 - _phi(a)) * (1.0 - _phi(b))
                mu[j + h] = _phi_inv(p)
                mu[j + h + half] = a + b
    return np.argsort(np.exp(-mu / 4.0))


def _f(a, b):
    return -np.sign(a) * np.sign(b) * np.minimum(np.abs(a), np.abs(b))


def _polar_transform(u):
    n = len(u)
    x = u.copy()
    m = int(np.log2(n))
    for i in range(1, m + 1):
        step = 1 << i
        half = step // 2
        for j in range(0, n, step):
            for h in range(half):
                a = x[j + h]
                b = x[j + h + half]
                x[j + h] = a ^ b
                x[j + h + half] = b
    return x


class PolarCodec:
    def __init__(self, n=N_POLAR, k=K_POLAR, crc_bits=CRC_BITS, L=L_POLAR,
                 design_snr_db=2.0):
        self.n = n
        self.k = k
        self.crc_bits = crc_bits
        self.L = L
        self.payload = k - crc_bits
        sigma2 = 1.0 / (2.0 * 10.0 ** (design_snr_db / 10.0))
        order = _ga_order(n, 2.0 / sigma2)
        self.data_idx = set(order[:self.payload].tolist())
        self.crc_idx = set(order[self.payload:k].tolist())
        self.info_idx = self.data_idx | self.crc_idx
        self.frozen = np.array([0 if i in self.info_idx else 1 for i in range(n)],
                               dtype=np.int8)
        self.m = int(np.log2(n))

    # ------------------------------------------------------------- encode
    def encode_payload(self, payload_bits) -> np.ndarray:
        """payload_bits (128) -> 256-bit codeword."""
        payload_bits = np.asarray(payload_bits, dtype=np.int8)
        crc = crc8(payload_bits.tolist())
        u = np.zeros(self.n, np.int8)
        di = sorted(self.data_idx)
        ci = sorted(self.crc_idx)
        u[di] = payload_bits[:self.payload]
        u[ci] = np.array([(crc >> b) & 1 for b in range(self.crc_bits - 1, -1, -1)],
                         dtype=np.int8)
        return _polar_transform(u)

    # ------------------------------------------------------------- decode
    def decode_block(self, llr_in) -> np.ndarray | None:
        """SCL(+CRC) decode a 256-bit block -> 128 payload bits, or None."""
        L = self.L
        n = self.n
        llr_root = [np.asarray(llr_in, dtype=np.float64).copy() for _ in range(L)]
        u = np.zeros((L, n), np.int8)
        pm = np.zeros(L)
        stack = [llr_root]

        def reorder(cands, pms, order, paths):
            """Place surviving candidate rows/PMs, permute LLR stacks by path map."""
            u[:] = np.array([cands[c] for c in order])
            pm[:] = np.array([pms[c] for c in order])
            for arrlist in stack:
                arrlist[:] = [arrlist[i] for i in paths]

        def rec(lo, length):
            if length == 1:
                idx = lo
                cand_u = []
                cand_pm = []
                cand_path = []
                for p in range(L):
                    l = float(stack[-1][p][0])
                    if idx in self.info_idx:
                        for b in (0, 1):
                            pl = pm[p] + (0.0 if (b == 0 and l < 0) or (b == 1 and l > 0)
                                          else abs(l))
                            row = u[p].copy()
                            row[idx] = b
                            cand_u.append(row)
                            cand_pm.append(pl)
                            cand_path.append(p)
                    else:
                        row = u[p]
                        row[idx] = 0
                        cand_u.append(row)
                        cand_pm.append(pm[p])
                        cand_path.append(p)
                order = np.argsort(cand_pm, kind="stable")[:L]
                reorder(cand_u, cand_pm, order, [cand_path[c] for c in order])
                return
            half = length // 2
            arr = stack[-1]  # this node's per-path LLR lists (in-place reordered by prunes)
            left = [_f(arr[p][:half], arr[p][half:]) for p in range(L)]
            stack.append(left)
            rec(lo, half)
            stack.pop()
            a = [_polar_transform(u[p][lo:lo + half]) for p in range(L)]
            right = [arr[p][half:] + (1.0 - 2.0 * a[p]) * arr[p][:half]
                     for p in range(L)]
            stack.append(right)
            rec(lo + half, half)
            stack.pop()

        rec(0, n)
        # pick best path with valid CRC
        di = sorted(self.data_idx)
        ci = sorted(self.crc_idx)
        for p in range(L):
            payload = np.array([u[p][i] for i in di], dtype=np.int8)
            want = crc8(payload.tolist())
            got = 0
            for i in ci:
                got = (got << 1) | int(u[p][i])
            if want == got:
                return payload
        return None

    # ------------------------------------------------------------- framing
    def block_capacity(self) -> int:
        return self.payload
