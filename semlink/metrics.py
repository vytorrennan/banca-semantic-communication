"""Meaning metrics: verify what arrived against what was sent.

The whole system is meaning-preserving, not bit-preserving: strings, bools,
ints and nulls must come back exact; numerics may drift within 0.5% of the
learned value span (the codebook's quantization tolerance).
"""

from __future__ import annotations

import json

from semcom.codebook import Codebook, FieldPrior, T_NUM, T_STR, T_BOOL, T_NULL
from semcom.codec import flatten

_TYPE_NAMES = {T_NUM: "num", T_STR: "str", T_BOOL: "bool", T_NULL: "null"}
_NUM_TOLERANCE = 0.005


def json_bytes(msg) -> int:
    return len(json.dumps(msg, separators=(",", ":")).encode())


def meaning_score(orig, decoded, cb: Codebook) -> dict:
    """Overall meaning-preservation fraction (0..1) over all fields."""
    o = {p: (t, v) for p, t, v in flatten(orig)}
    d = {p: (t, v) for p, t, v in flatten(decoded)}
    n = len(o) or 1
    ok = 0
    for p, (t, v) in o.items():
        dv = d.get(p)
        if dv is None or dv[0] != t:
            continue
        if t == T_NUM:
            prior = cb.priors.get(p) or FieldPrior(p)
            span = max(1.0, (prior.vmax - prior.vmin))
            same = (float(v) == float(dv[1])) if (prior.is_int and not prior.is_const) \
                else abs(float(v) - float(dv[1])) <= _NUM_TOLERANCE * span
        else:
            same = v == dv[1]
        ok += 1 if same else 0
    return {"meaning": ok / n}


def field_report(orig, decoded, cb: Codebook) -> dict:
    """Send/receive comparison: every field side by side with a verdict.

    Verdicts: 'exact', 'within 0.5% span' (numeric, inside the learned
    tolerance), 'wrong' (differs beyond tolerance), 'missing' (not recovered).
    """
    o = {p: (t, v) for p, t, v in flatten(orig)}
    d = {p: (t, v) for p, t, v in flatten(decoded)}
    fields = []
    ok = 0
    n = len(o) or 1
    for p, (t, v) in o.items():
        dv = d.get(p)
        if dv is None or dv[0] != t:
            fields.append(dict(path=p, type=_TYPE_NAMES.get(t, "?"), sent=v,
                               received=None, verdict="missing"))
            continue
        rv = dv[1]
        if t == T_NUM:
            prior = cb.priors.get(p) or FieldPrior(p)
            span = max(1.0, (prior.vmax - prior.vmin))
            if prior.is_int and not prior.is_const:
                same = float(v) == float(rv)
                verdict = "exact" if same else "wrong"
            else:
                diff = abs(float(v) - float(rv))
                if diff == 0.0:
                    verdict, same = "exact", True
                elif diff <= _NUM_TOLERANCE * span:
                    verdict, same = "within 0.5% span", True
                else:
                    verdict, same = "wrong", False
        else:
            same = v == rv
            verdict = "exact" if same else "wrong"
        ok += 1 if same else 0
        fields.append(dict(path=p, type=_TYPE_NAMES.get(t, "?"), sent=v,
                           received=rv, verdict=verdict))
    return {"fields": fields, "fields_ok": ok, "fields_total": len(fields),
            "meaning": ok / n}
