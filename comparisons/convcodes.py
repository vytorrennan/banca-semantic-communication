"""Convolutional code + soft-decision Viterbi (Tier 2 baseline).

The classic (2,1,7) NASA/JPL code -- generators [171, 133]_8, constraint
length K=7 (64 states), rate 1/2 -- the same class used in 3G/GSM-class links
and early satellite missions.  The Viterbi decoder is soft-decision: it
maximizes the correlation metric over the received BPSK observations, so it
uses exactly the same soft channel output the semantic decoder consumes.
"""

from __future__ import annotations

import numpy as np

# octal 171, 133 -> binary 0b1111001, 0b1011011 (bit j = tap at position j,
# position K-1 = newest input bit)
G_CC = (0b1111001, 0b1011011)
K_CC = 7


def _parity(v: int) -> int:
    return v.bit_count() & 1


def build_transitions(K=K_CC):
    """Return (next_state, out0, out1) tables indexed by [prev_state][input]."""
    ns = 1 << (K - 1)
    nxt = np.zeros((ns, 2), np.int32)
    out = np.zeros((ns, 2, 2), np.int8)
    for prev in range(ns):
        for u in range(2):
            m = ((u << (K - 1)) | prev) & ((1 << K) - 1)
            nxt[prev, u] = (prev >> 1) | (u << (K - 2))
            for gi, g in enumerate(G_CC):
                out[prev, u, gi] = _parity(m & g)
    return nxt, out


_NXT, _OUT = build_transitions(K_CC)


def conv_encode(bits, K=K_CC, nxt=_NXT, out=_OUT):
    """Rate-1/2 encode ``bits`` (np.ndarray of {0,1}); flush K-1 zeros."""
    bits = np.asarray(bits, dtype=np.int8)
    seq = list(bits) + [0] * (K - 1)
    reg = 0
    coded = np.empty(2 * len(seq), np.int8)
    for i, u in enumerate(seq):
        nxt_state = int(nxt[reg, u])
        coded[2 * i] = out[reg, u, 0]
        coded[2 * i + 1] = out[reg, u, 1]
        reg = nxt_state
    return coded


def soft_viterbi(soft, n_in, K=K_CC, nxt=_NXT, out=_OUT):
    """Soft-decision Viterbi decode ``soft`` (len 2*(n_in+K-1) floats).

    Maximizes the BPSK correlation metric; returns the ``n_in`` info bits.
    """
    soft = np.asarray(soft, dtype=np.float64)
    ns = 1 << (K - 1)
    T = n_in + K - 1
    if len(soft) < 2 * T:
        raise ValueError(f"Viterbi: need {2 * T} soft values, got {len(soft)}")

    sgn = 1.0 - 2.0 * out.astype(np.float64)          # (ns, 2, 2) {+1,-1} symbols
    nxt_arr = np.arange(ns)
    p0 = (nxt_arr & 0x1F) << 1                        # predecessor with LSB 0
    p1 = p0 | 1
    u_arr = (nxt_arr >> (K - 2)) & 1                  # input bit for each state

    pm = np.full(ns, -1e300)
    pm[0] = 0.0
    surv = np.zeros((T, ns), np.int8)

    for step in range(T):
        s0 = soft[2 * step]
        s1 = soft[2 * step + 1]
        cand = pm[:, None] + sgn[:, :, 0] * s0 + sgn[:, :, 1] * s1  # (ns, 2)
        c0 = cand[p0, u_arr]
        c1 = cand[p1, u_arr]
        win = c0 >= c1
        pm = np.where(win, c0, c1)
        surv[step] = np.where(win, 0, 1)

    # traceback from the (terminated) zero state
    state = 0
    bits = np.empty(T, np.int8)
    for step in range(T - 1, -1, -1):
        bits[step] = (state >> (K - 2)) & 1
        state = ((state & 0x1F) << 1) | int(surv[step, state])
    return bits[:n_in]
