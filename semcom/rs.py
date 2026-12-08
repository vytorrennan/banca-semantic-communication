"""Reed-Solomon code over GF(256) -- strong FEC for the bit-by-bit baseline.

Systematic RS(255, k) with full errors+erasures decoding via Berlekamp-Massey
and the Forney formula.  Erasure support lets the baseline exploit soft channel
information (mark low-LLR symbols as erasures), making it as strong a separate
source/channel code as practical.  All GF math is brute-force-verified in
tests/verify_rs.py before use.
"""

from __future__ import annotations

import numpy as np

_PRIM = 0x11D
_N = 255

_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for i in range(_N):
    _GF_EXP[i] = _x
    _GF_LOG[_x] = i
    _x <<= 1
    if _x & 0x100:
        _x ^= _PRIM
for i in range(_N, 512):
    _GF_EXP[i] = _GF_EXP[i - _N]

# precomputed field elements: alpha^0..alpha^254 and their inverses
_ALPHAS = [_GF_EXP[i] for i in range(_N)]
_INV = [0] * _N
for i in range(_N):
    _INV[i] = _GF_EXP[(_N - i) % _N]  # alpha^-i


def gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def gf_div(a: int, b: int) -> int:
    if a == 0:
        return 0
    if b == 0:
        raise ZeroDivisionError("gf_div by zero")
    return _GF_EXP[(_GF_LOG[a] - _GF_LOG[b]) % 255]


def gf_pow(a: int, e: int) -> int:
    if a == 0:
        return 1 if e == 0 else 0
    if e == 0:
        return 1
    return _GF_EXP[(_GF_LOG[a] * (e % 255)) % 255]


def gf_poly_mul(p, q):
    res = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if not a:
            continue
        for j, b in enumerate(q):
            if b:
                res[i + j] ^= gf_mul(a, b)
    return res


def gf_poly_deriv(p):
    return [gf_mul(i % 2, c) for i, c in enumerate(p)][1:]


def gf_poly_eval(p, x):
    # p[0] = constant term (lowest degree); Horner from the highest degree down.
    y = 0
    for c in reversed(p):
        y = gf_mul(y, x) ^ c
    return y


def _bm(synd, erase_loc=None, erase_count=0):
    """Berlekamp-Massey on syndrome list synd[0..d-2], optionally seeded with
    the erasure locator polynomial.  All polynomials use p[0] = constant term.
    Returns the errata locator for the unknown errors (erasure factors are
    folded in by the caller)."""
    err_loc = list(erase_loc) if erase_loc is not None else [1]
    old_loc = list(erase_loc) if erase_loc is not None else [1]
    nsym = len(synd)
    for i in range(nsym - erase_count):
        K = erase_count + i
        if K >= nsym:
            break
        delta = 0
        for j in range(len(err_loc)):
            if K - j >= 0:
                delta ^= gf_mul(err_loc[j], synd[K - j])
        old_loc = [0] + old_loc  # multiply by x
        if delta != 0:
            if len(old_loc) > len(err_loc):
                new_loc = [gf_mul(delta, c) for c in old_loc]
                inv_delta = gf_div(1, delta)
                old_loc = [gf_mul(inv_delta, c) for c in err_loc]
                err_loc = new_loc
            for j in range(len(old_loc)):
                while len(err_loc) <= j:
                    err_loc.append(0)
                err_loc[j] ^= gf_mul(delta, old_loc[j])
    while len(err_loc) > 1 and err_loc[-1] == 0:
        err_loc.pop()
    return err_loc


def _solve_magnitudes(positions, syndromes):
    """Solve sum_p e_p * (alpha^p)^j = synd[j] for j = 0..|P|-1 via Gaussian
    elimination over GF(256).  Vandermonde system -> unique correct magnitudes.
    """
    n = len(positions)
    if n > len(syndromes):
        raise ReedSolomonError("too many positions for syndrome dimension")
    M = [[_GF_EXP[(p * j) % _N] for p in positions] + [syndromes[j]]
         for j in range(n)]
    for col in range(n):
        piv = None
        for row in range(col, n):
            if M[row][col] != 0:
                piv = row
                break
        if piv is None:
            raise ReedSolomonError("singular magnitude system")
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        for k in range(col, n + 1):
            M[col][k] = gf_div(M[col][k], pv)
        for row in range(n):
            if row != col and M[row][col]:
                f = M[row][col]
                for k in range(col, n + 1):
                    M[row][k] ^= gf_mul(f, M[col][k])
    return [M[i][n] for i in range(n)]


class ReedSolomon:
    """Systematic RS(255, k)."""

    def __init__(self, k: int, b: int = 0):
        assert 1 <= k <= 255
        self.k = k
        self.n = 255
        self.d = self.n - self.k + 1
        self.t = (self.d - 1) // 2
        self.b = b
        g = [1]
        for i in range(b, b + self.d - 1):
            g = gf_poly_mul(g, [gf_pow(2, i % 255), 1])
        self.g = g
        self._disc = 1

    # ---------------- encoding ----------------
    def encode(self, msg) -> np.ndarray:
        m = [int(x) & 0xFF for x in np.asarray(msg, dtype=np.uint8).tolist()]
        assert len(m) == self.k
        # m(x)*x^(d-1): shift coefficients up by d-1 -> zeros at the low end
        padded = [0] * (self.d - 1) + m
        rem = self._poly_mod(padded)
        rem = rem + [0] * (self.d - 1 - len(rem))
        return np.array(m + rem, dtype=np.uint8)

    def _poly_mod(self, p):
        """Remainder of p / g.  Arrays use p[0]=constant term (index == degree)."""
        res = list(p)
        g = self.g
        glen = len(g)
        deg_g = glen - 1
        gtop = g[-1]
        for i in range(len(res) - glen, -1, -1):
            coef = res[i + deg_g]
            if coef == 0:
                continue
            coef = gf_div(coef, gtop)
            for j in range(glen):
                res[i + j] ^= gf_mul(coef, g[j])
        return res[:deg_g]

    def _syndromes(self, r):
        return [gf_poly_eval(r, gf_pow(2, self.b + i)) for i in range(self.d - 1)]

    # ---------------- decoding ----------------
    def decode(self, rx, erasures=None, syndromes=None):
        """errors+erasures decode. erasures: list of positions (0..254).

        Corrects if 2*E + V <= d-1  (E unknown errors, V erasures).
        ``syndromes`` may be precomputed by the caller to avoid recomputing the
        (received-word-only) syndromes across erasure attempts.
        Returns (msg, codeword) or raises ReedSolomonError.
        """
        r = [int(x) & 0xFF for x in np.asarray(rx, dtype=np.uint8).tolist()]
        assert len(r) == self.n
        er = sorted(set(int(e) for e in (list(erasures) if erasures is not None else [])))
        S = syndromes if syndromes is not None else self._syndromes(r)
        if all(s == 0 for s in S):
            return np.array(r[: self.k], dtype=np.uint8), np.array(r, dtype=np.uint8)

        # erasure locator  Le(x) = prod (1 - alpha^pos x)
        Le = [1]
        for pos in er:
            Le = gf_poly_mul(Le, [1, _ALPHAS[pos % _N]])
        # erasure-seeded BM on the raw syndrome -> unknown-error locator Lambda(x)
        lam = _bm(S, erase_loc=Le, erase_count=len(er))
        # combined locator
        Ltot = gf_poly_mul(lam, Le)
        # locate roots: Lambda_tot(alpha^-i) == 0
        positions = []
        for i in range(self.n):
            if gf_poly_eval(Ltot, _INV[i]) == 0:
                positions.append(i)
        if len(positions) == 0 and len(er) + (len(lam) - 1) > 0:
            # try root-of-unity form (reverse polynomial)
            positions = []
            Lrev = Ltot[::-1]
            for i in range(self.n):
                if gf_poly_eval(Lrev, _ALPHAS[i]) == 0:
                    positions.append(i)
        if len(positions) == 0:
            raise ReedSolomonError("no roots found")
        if len(positions) > self.d - 1:
            raise ReedSolomonError("too many errata positions")
        # Correctability bound: 2*E + V <= d-1 (E unknown errors, V erasures).
        # Failing this makes _solve_magnitudes hopeless (Vandermonde over more
        # unknowns than the syndrome dimension can resolve), so bail out early.
        E = len(positions) - len(er)
        if 2 * E + len(er) > self.d - 1:
            raise ReedSolomonError("errata exceeds correction capacity")
        magnitudes = _solve_magnitudes(positions, S)
        cw = list(r)
        for p, mag in zip(positions, magnitudes):
            cw[p] ^= mag
        # verification: recomputed word must satisfy syndromes (defensive)
        cw = np.array(cw, dtype=np.uint8)
        if any(gf_poly_eval(cw.tolist(), _ALPHAS[(self.b + i) % _N]) for i in range(self.d - 1)):
            raise ReedSolomonError("decode produced non-codeword")
        return cw[: self.k], cw

    # ---------------- soft-aided erasure front end ----------------
    def decode_soft(self, hard, llr, max_erasures=None, err_budget=2):
        """Soft-decision decode using LLR magnitude to pick erasures.

        Marks the ``e`` lowest-|LLR| symbols as erasures for e in 0..max_erasures
        (try smallest first -- classic soft-aided RS / Chase-lite), returns the
        first successful decode.  ``err_budget`` allows that many un-erased
        errors to be present (decoder still corrects up to t total).
        """
        n = len(hard)
        if max_erasures is None:
            max_erasures = self.d - 1
        r = [int(x) & 0xFF for x in np.asarray(hard, dtype=np.uint8).tolist()]
        S = self._syndromes(r)
        order = np.argsort(np.abs(np.asarray(llr)))
        last_err = None
        for v in range(min(max_erasures, self.d - 1) + 1):
            er = order[:v].tolist()
            try:
                msg, cw = self.decode(r, er, syndromes=S)
                return msg, cw
            except ReedSolomonError as e:
                last_err = e
        raise ReedSolomonError(f"soft decode failed: {last_err}")


class ReedSolomonError(Exception):
    pass


# ---------- framing helpers: split/merge arbitrary bytes into RS blocks ----------

def split_blocks(data: bytes, k: int) -> list[np.ndarray]:
    """Split bytes into RS(k) messages (padded), returns list of k-byte blocks."""
    blocks = []
    for i in range(0, len(data), k):
        blk = bytearray(data[i:i + k])
        if len(blk) < k:
            blk += bytes(k - len(blk))
        blocks.append(np.array(blk, dtype=np.uint8))
    return blocks


def merge_blocks(msgs: list[np.ndarray], total_len: int) -> bytes:
    out = b"".join(bytes(m.tolist()) for m in msgs)
    return out[:total_len]
