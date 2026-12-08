"""Transparent repetition FEC layer for the semantic codec.

The semantic stream is much shorter than the RS-coded baseline (roughly 5x).
A tiny fraction of that headroom buys real error-correction power: repeat the
stream ``r`` times and soft-combine the LLRs at the receiver before the
codebook MAP decoder runs.

Copy layout -- rotated blocks:  within one ``repeat`` call, copy ``j`` is the
stream cyclically shifted by ``j * (n // r)`` bits.  This is the key design
choice:

- AWGN/BSC (independent bit flips): irrelevant, flips are per-position.
- Erasure: irrelevant, erasures are per-symbol.
- Burst: a contiguous burst hits each rotated copy at a *different* data
  offset, so any given data bit is corrupted in at most one copy (for bursts
  shorter than the shift).  Majority / soft-combining then recovers it.

The layer is app-transparent and optional: ``repeat`` wraps the encoder
output, ``combine`` wraps the decoder input.  With r=1 both are identity.

``combine`` also merges *message-level* repeats: if the received symbol stream
carries K copies of the repeated stream (budget mode), all K x r copy LLRs are
summed (max-ratio combining) before the single MAP decode.
"""
from __future__ import annotations

import numpy as np


def _shift(r: int, n: int) -> int:
    return 0 if r <= 1 else max(1, n // r)


def repeat(bits: np.ndarray, r: int) -> np.ndarray:
    """Return ``r`` rotated copies of ``bits`` (identity for r <= 1)."""
    bits = np.asarray(bits, dtype=np.int8)
    if r <= 1:
        return bits
    n = len(bits)
    sh = _shift(r, n)
    parts = [np.roll(bits, k * sh) for k in range(r)]
    return np.concatenate(parts)


def _combine_block(block: np.ndarray, n_bits: int, r: int) -> np.ndarray:
    """Sum the ``r`` rotated copies inside one repeated block."""
    if r <= 1:
        seg = block[:n_bits]
        if len(seg) < n_bits:
            pad = np.zeros(n_bits)
            pad[:len(seg)] = seg
            seg = pad
        return seg.astype(np.float64)
    sh = _shift(r, n_bits)
    c = np.zeros(n_bits)
    for j in range(r):
        seg = block[j * n_bits:(j + 1) * n_bits]
        if len(seg) == 0:
            break
        if len(seg) < n_bits:
            pad = np.zeros(n_bits)
            pad[:len(seg)] = seg
            seg = pad
        c += np.roll(seg, -j * sh)
    return c


def combine(llr: np.ndarray, n_bits: int, r: int) -> np.ndarray:
    """Soft-combine ``llr`` (K message-level copies of ``repeat(bits, r)``)
    into a single length-``n_bits`` LLR vector (max-ratio combining)."""
    llr = np.asarray(llr, dtype=np.float64)
    if n_bits <= 0:
        return llr
    per = r * n_bits
    if per <= 0:
        return llr[:n_bits]
    K = len(llr) // per
    c = np.zeros(n_bits)
    for k in range(K):
        c += _combine_block(llr[k * per:(k + 1) * per], n_bits, r)
    rem = llr[K * per:]
    if len(rem) > 0:
        c += _combine_block(rem, n_bits, r)
    return c


def soft_combine(hard_bits: np.ndarray, llr: np.ndarray, n_bits: int,
                 r: int = None):
    """Return (hard, llr) of length n_bits for a repeated stream.

    ``r`` defaults to ``len(llr) // n_bits`` (a single repeated block); pass it
    explicitly when the stream carries multiple message-level copies whose per-
    message repetition factor is known.
    """
    hard = np.asarray(hard_bits)
    llr = np.asarray(llr, dtype=np.float64)
    if r is None:
        r = 1 if n_bits <= 0 else int(len(llr) // n_bits)
    if r <= 1:
        return hard[:n_bits], llr[:n_bits]
    c_llr = combine(llr, n_bits, r)
    c_hard = (c_llr > 0).astype(np.int8)
    return c_hard, c_llr
