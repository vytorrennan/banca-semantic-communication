"""LDPC codec (Tier 3 baseline) -- (3,6)-regular Gallager code, sum-product
min-sum belief propagation.

Rate 1/2, block length n=576, m=288 parity checks.  Encoding is systematic:
a GF(2) Gaussian elimination finds an invertible m-column submatrix B of the
parity-check matrix H; parity bits p = B^{-1} A s.  Decoding is normalized
min-sum BP (alpha=0.8) with early termination on a zero syndrome -- the same
soft LLR input the semantic decoder consumes.
"""

from __future__ import annotations

import numpy as np

DV = 3
DC = 6
N_LDPC = 576
M_LDPC = N_LDPC * DV // DC          # 288 rows
K_LDPC = N_LDPC - M_LDPC            # 288 info bits (rate 1/2)


def _build_h(n=N_LDPC, dv=DV, dc=DC, seed=7):
    """Gallager regular LDPC parity-check matrix (bit-packed rows)."""
    rng = np.random.default_rng(seed)
    rows = n * dv // dc               # m
    sub_rows = rows // dv             # rows per submatrix (n/dc)
    H = []
    # submatrix 0: row i has dc consecutive ones from i*dc
    base = []
    for i in range(sub_rows):
        mask = 0
        for t in range(dc):
            col = (i * dc + t) % n
            mask |= 1 << col
        base.append(mask)
    H.extend(base)
    # dv-1 scrambled copies
    for _ in range(dv - 1):
        perm = rng.permutation(n)
        H.extend([sum((1 << int(perm[col])) for col in range(i * dc, i * dc + dc))
                  for i in range(sub_rows)])
    return H


def _gf2_invert_pivot(H, n):
    """Gauss-Jordan over GF(2) on bit-packed rows.

    Returns (pivot_cols, nonpivot_cols, BinvA_cols, rank).
    ``BinvA_cols[j]`` is the bitmask (over pivot columns) of B^{-1} A e_j, i.e.
    parity bits contributed by info bit j.
    """
    m = len(H)
    rows = H[:]
    # augmented: identity on the right
    aug = [1 << (m - 1 - i) for i in range(m)]
    piv = []
    r = 0
    for col in range(n):
        if r >= m:
            break
        sel = None
        for i in range(r, m):
            if (rows[i] >> col) & 1:
                sel = i
                break
        if sel is None:
            continue
        rows[r], rows[sel] = rows[sel], rows[r]
        aug[r], aug[sel] = aug[sel], aug[r]
        for i in range(m):
            if i != r and ((rows[i] >> col) & 1):
                rows[i] ^= rows[r]
                aug[i] ^= aug[r]
        piv.append(col)
        r += 1
    rank = r
    pivot_set = set(piv)
    nonpiv = [c for c in range(n) if c not in pivot_set]
    # BinvA_cols[j] = bitmask over *row index* r of the reduced rows where
    # rows[r] has a 1 at non-pivot column j.  The reduced matrix R = T H is row-
    # equivalent to H, so R c = 0 <=> H c = 0, and in reduced form the parity at
    # pivot column piv[r] is sum_j R[r][j] s_j.
    BinvA_cols = []
    for col in nonpiv:
        mask = 0
        for r in range(m):
            if (rows[r] >> col) & 1:
                mask |= 1 << r
        BinvA_cols.append(mask)
    return piv, nonpiv, BinvA_cols, rank


class LDPCCodec:
    def __init__(self, n=N_LDPC, m=M_LDPC, k=K_LDPC, seed=7):
        self.n = n
        self.m = m
        self.k = k
        self.H = _build_h(n, DV, DC, seed)
        self.piv, self.nonpiv, self.BinvA_cols, self.rank = _gf2_invert_pivot(self.H, n)
        # Gallager (3,6) H is (as here) usually rank-deficient by a row or two:
        # the code is then (n, n-rank) -- still rate ~1/2.  Encoding is systematic
        # in the pivot columns, so k is whatever the rank leaves free.
        self.k = n - self.rank
        # variable -> checks (edge ids), check -> vars
        self.var_edges = [[] for _ in range(n)]
        self.check_vars = []
        self.check_edge_ids = []
        self.E = 0
        for j, row in enumerate(self.H):
            vars_ = [c for c in range(n) if (row >> c) & 1]
            eids = [self.E + t for t in range(len(vars_))]
            self.check_vars.append(vars_)
            self.check_edge_ids.append(eids)
            for v, e in zip(vars_, eids):
                self.var_edges[v].append(e)
            self.E += len(vars_)

    def encode(self, info: np.ndarray) -> np.ndarray:
        """Systematic encode: codeword = info at non-pivot cols, parity at pivots."""
        info = np.asarray(info, dtype=np.int8)
        p = 0
        for i in range(self.k):
            if info[i]:
                p ^= self.BinvA_cols[i]
        c = np.zeros(self.n, np.int8)
        c[self.nonpiv] = info[:self.k]
        for k, col in enumerate(self.piv):
            c[col] = (p >> k) & 1
        return c

    def extract_info(self, cw: np.ndarray) -> np.ndarray:
        return np.asarray(cw, np.int8)[self.nonpiv][:self.k]

    def syndrome(self, cw) -> bool:
        ok = True
        for j, row in enumerate(self.H):
            s = 0
            for v in self.check_vars[j]:
                s ^= int(cw[v])
            if s:
                ok = False
                break
        return ok

    def decode(self, llr: np.ndarray, max_iter=50, alpha=0.8) -> tuple:
        """Min-sum BP.  Returns (bits, ok).  ok=False = failed to converge."""
        llr = np.asarray(llr, dtype=np.float64)
        v2c = np.zeros(self.E)
        for v in range(self.n):
            for e in self.var_edges[v]:
                v2c[e] = llr[v]
        c2v = np.zeros(self.E)
        n_vars = [len(self.check_vars[j]) for j in range(self.m)]
        for _it in range(max_iter):
            # ---- check update (min-sum) ----
            for j in range(self.m):
                eids = self.check_edge_ids[j]
                msgs = v2c[eids]
                n_v = n_vars[j]
                signs = (msgs < 0).astype(np.int8)
                prod_s = -1 if (int(signs.sum()) & 1) else 1
                absm = np.abs(msgs)
                i0 = int(np.argmin(absm))
                min0 = float(absm[i0])
                min1 = 1e30
                for t in range(n_v):
                    if t != i0 and absm[t] < min1:
                        min1 = float(absm[t])
                for t in range(n_v):
                    s = prod_s * (-1 if signs[t] else 1)
                    mval = alpha * (min1 if t == i0 else min0)
                    c2v[eids[t]] = s * mval
            # ---- variable update + tentative decode ----
            for v in range(self.n):
                tot = float(llr[v])
                for e in self.var_edges[v]:
                    tot += c2v[e]
                for e in self.var_edges[v]:
                    v2c[e] = tot - c2v[e]
                # tentative hard decision (used for syndrome check below)
            cw = np.zeros(self.n, np.int8)
            for v in range(self.n):
                tot = float(llr[v])
                for e in self.var_edges[v]:
                    tot += c2v[e]
                cw[v] = 1 if tot > 0 else 0  # LLR = log P(b=1)/P(b=0)
            if self.syndrome(cw):
                return cw, True
        return cw, self.syndrome(cw)
