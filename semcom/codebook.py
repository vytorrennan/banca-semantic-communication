"""Semantic codebook -- the *shared* source prior used by encoder and decoder.

This is the heart of semantic communication: both ends share a model of what
messages look like (field vocabulary with Hamming-spread codewords, recurring
string tokens, per-field numeric ranges/types, and a character model).  Because
the structure/values are drawn from a known vocabulary, the *codebook is itself
the channel code*: the decoder does soft nearest-codeword (MAP) decoding instead
of separate error correction.  The codebook is fitted from a training corpus
with `Codebook.fit`, mirroring how a DeepSC-style model is jointly trained on
both ends in the 6G literature -- except here it is statistical, deterministic,
interpretable, and verifiable.

Wire-format constants
---------------------
K_FIELD  : bits per field-path token
K_STR    : bits per string-token
Q_FINE   : bits of numeric fine precision
Q_COARSE : bits of numeric coarse (semantic-sketch) precision
"""

from __future__ import annotations

import math
import json
from math import inf
from collections import Counter
from dataclasses import dataclass, field

K_FIELD_DEFAULT = 7
K_STR_DEFAULT = 6
Q_FINE = 20
Q_COARSE = 8
TYPE_BITS = 2
# type codes
T_NUM, T_STR, T_BOOL, T_NULL = 0, 1, 2, 3


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


@dataclass
class FieldPrior:
    path: str
    freq: float = 0.0
    type_probs: dict = field(default_factory=lambda: {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25})
    is_int: bool = False
    distinct_ints: tuple = ()            # sorted distinct integer values
    vmin: float = 0.0
    vmax: float = 1.0
    is_const: bool = False               # field always has the same value
    const_value: object = None
    str_token_ids: list = field(default_factory=list)   # ids in codebook.str_tokens
    escape_prob: float = 0.2             # P(unknown string for this field)


def _assign_codewords(names_freqs, K, reserved=()):
    """Greedy Hamming-spread codeword assignment.

    ``names_freqs`` : list of (name, weight) sorted by weight descending.
    Returns dict name -> codeword int.  Top-frequency items get the most
    isolated codewords (largest minimum Hamming distance).
    """
    n_code = 1 << K
    used = set(reserved)
    mapping = {}
    for name, weight in names_freqs:
        best = None
        best_min = -1
        best_tie = -1
        for cw in range(n_code):
            if cw in used:
                continue
            if used:
                mins = min(hamming(cw, u) for u in used)
            else:
                mins = K + 1
            # tie-break: prefer codewords that also stay far from the *heavy*
            # already-assigned ones (weighted)
            if mins > best_min:
                best_min = mins
                best = cw
                best_tie = sum(hamming(cw, u) for u in used) if used else 0
            elif mins == best_min:
                tie = sum(hamming(cw, u) for u in used) if used else 0
                if tie > best_tie:
                    best_tie = tie
                    best = cw
        used.add(best)
        mapping[name] = best
    return mapping


class Codebook:
    def __init__(self, K_FIELD=K_FIELD_DEFAULT, K_STR=K_STR_DEFAULT,
                 n_str_tokens=32, max_fields=128):
        self.K_FIELD = K_FIELD
        self.K_STR = K_STR
        self.n_str_tokens = n_str_tokens
        self.max_fields = max_fields
        self.field_paths = []              # ordered by frequency desc
        self.field_codewords = {}          # path -> codeword
        self.escape_field_cw = (1 << K_FIELD) - 1
        self.priors = {}                   # path -> FieldPrior
        self.str_tokens = []               # ordered by frequency desc
        self.str_codewords = {}
        self.escape_str_cw = (1 << K_STR) - 1
        self.char_counts = Counter()
        self._total_chars = 0
        self.fitted = False

    # ---------------------------------------------------------------- fit
    def fit(self, messages, max_fields=None, n_str_tokens=None):
        """Fit codebook statistics from a corpus of JSON-serializable objects."""
        if max_fields is not None:
            self.max_fields = max_fields
        if n_str_tokens is not None:
            self.n_str_tokens = n_str_tokens
            self.escape_str_cw = (1 << self.K_STR) - 1

        path_freq = Counter()
        path_type = Counter()
        path_int_vals = {}
        path_num = {}
        path_strs = {}
        global_strs = Counter()

        def walk(obj, prefix=""):
            if isinstance(obj, dict):
                for k in sorted(obj.keys()):
                    p = f"{prefix}.{k}" if prefix else k
                    walk(obj[k], p)
            elif isinstance(obj, list):
                # array marker handled by codec; index fields are dynamic
                for i, v in enumerate(obj):
                    walk(v, f"{prefix}[{i}]")
            else:
                path_freq[prefix] += 1
                path_type[(prefix, _type_code(obj))] += 1
                if isinstance(obj, bool):
                    pass
                elif isinstance(obj, int):
                    path_int_vals.setdefault(prefix, Counter())[obj] += 1
                elif isinstance(obj, float):
                    lo, hi = path_num.get(prefix, (inf, -inf))
                    path_num[prefix] = (min(lo, obj), max(hi, obj))
                elif isinstance(obj, str):
                    path_strs.setdefault(prefix, Counter())[obj] += 1
                    global_strs[obj] += 1

        for m in messages:
            walk(m)

        # ---- field paths ----
        paths_sorted = [p for p, _ in path_freq.most_common()]
        if max_fields:
            paths_sorted = paths_sorted[:max_fields]
        # build FieldPrior per path
        total_msgs = max(1, len(messages))
        total_path_count = sum(path_freq.values()) or 1
        for p in paths_sorted:
            f = path_freq[p] / total_path_count
            tp = {t: 0.0 for t in range(4)}
            for (pp, t), c in path_type.items():
                if pp == p:
                    tp[t] += c
            denom = sum(tp.values()) or 1
            tp = {t: c / denom for t, c in tp.items()}
            prior = FieldPrior(path=p, freq=f, type_probs=tp)
            if path_int_vals.get(p):
                vals = sorted(path_int_vals[p])
                prior.is_int = True
                prior.distinct_ints = tuple(vals)
                prior.vmin = float(vals[0])
                prior.vmax = float(vals[-1])
                if len(vals) == 1:
                    prior.is_const = True
                    prior.const_value = vals[0]
            if path_num.get(p):
                lo, hi = path_num[p]
                if lo == hi:
                    prior.is_const = True
                    prior.const_value = lo
                prior.vmin = lo
                prior.vmax = hi
            if not prior.is_const and prior.vmin is not None and prior.vmax is not None:
                span = prior.vmax - prior.vmin
                m = max(abs(span) * 0.1, 1e-9)
                prior.vmin -= m
                prior.vmax += m
            if path_strs.get(p):
                sc = path_strs[p]
                prior.escape_prob = max(0.05, 1.0 - sum(c for _, c in sc.most_common(self.n_str_tokens)) / (sum(sc.values()) or 1))
            self.priors[p] = prior

        self.field_paths = paths_sorted
        # codeword assignment (escape reserved at all-ones)
        self.field_codewords = _assign_codewords(
            [(p, self.priors[p].freq) for p in paths_sorted],
            self.K_FIELD, reserved=(self.escape_field_cw,))

        # ---- string tokens ----
        tokens = [s for s, _ in global_strs.most_common(self.n_str_tokens)]
        self.str_tokens = tokens
        self.str_codewords = _assign_codewords(
            [(s, global_strs[s]) for s in tokens],
            self.K_STR, reserved=(self.escape_str_cw,))

        # ---- char model ----
        for s in global_strs:
            for ch in s:
                self.char_counts[ch] += global_strs[s]
        self._total_chars = sum(self.char_counts.values()) or 1

        # map per-field string values to token ids
        for p, prior in self.priors.items():
            prior.str_token_ids = []
            for i, tok in enumerate(tokens):
                if tok in path_strs.get(p, ()):
                    prior.str_token_ids.append(i)
            if prior.str_token_ids:
                prior.escape_prob = max(0.05, 1.0 - sum(
                    path_strs[p][tokens[i]] for i in prior.str_token_ids) /
                    (sum(path_strs[p].values()) or 1))
        self.fitted = True
        return self

    # ---------------------------------------------------------------- lookup
    def field_cw_for(self, path: str) -> int | None:
        return self.field_codewords.get(path)

    def is_known_field(self, path: str) -> bool:
        return path in self.field_codewords

    def str_cw_for(self, s: str) -> int | None:
        return self.str_codewords.get(s)

    def prior_for(self, path: str) -> FieldPrior | None:
        return self.priors.get(path)

    def num_qbits(self, prior: FieldPrior) -> tuple[int, int]:
        if prior.is_const:
            return 0, 0
        if prior.is_int:
            n = len(prior.distinct_ints)
            return max(0, math.ceil(math.log2(n))), 0
        return Q_FINE, Q_COARSE

    def quantize(self, prior: FieldPrior, value: float) -> int:
        """Map a numeric value to its fine index (or int-index)."""
        if prior.is_const:
            return 0
        if prior.is_int:
            try:
                idx = prior.distinct_ints.index(int(value))
                return idx
            except ValueError:
                pass
        v = min(max(value, prior.vmin), prior.vmax)
        span = (prior.vmax - prior.vmin) or 1.0
        return int(round((v - prior.vmin) / span * ((1 << Q_FINE) - 1)))

    def coarse_quantize(self, prior: FieldPrior, value: float) -> int:
        v = min(max(value, prior.vmin), prior.vmax)
        span = (prior.vmax - prior.vmin) or 1.0
        return int(round((v - prior.vmin) / span * ((1 << Q_COARSE) - 1)))

    def dequantize(self, prior: FieldPrior, idx: int, exact_int: bool = True) -> float:
        if prior.is_int:
            if exact_int and 0 <= idx < len(prior.distinct_ints):
                return float(prior.distinct_ints[idx])
            span = (prior.vmax - prior.vmin) or 1.0
            return prior.vmin + span * idx / ((1 << Q_FINE) - 1)
        span = (prior.vmax - prior.vmin) or 1.0
        return prior.vmin + span * idx / ((1 << Q_FINE) - 1)

    def coarse_dequantize(self, prior: FieldPrior, idx: int) -> float:
        span = (prior.vmax - prior.vmin) or 1.0
        return prior.vmin + span * idx / ((1 << Q_COARSE) - 1)

    def char_prob(self, ch: str) -> float:
        c = self.char_counts.get(ch, 0)
        return (c + 0.5) / (self._total_chars + 128.0)

    def n_int_bits(self, prior: FieldPrior) -> int:
        return max(0, math.ceil(math.log2(len(prior.distinct_ints)))) if prior.is_int and not prior.is_const else 0


def _type_code(v) -> int:
    if v is None:
        return T_NULL
    if isinstance(v, bool):
        return T_BOOL
    if isinstance(v, int):
        return T_NUM
    if isinstance(v, float):
        return T_NUM
    if isinstance(v, str):
        return T_STR
    raise TypeError(f"unsupported type {type(v)}")
