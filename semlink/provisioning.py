"""Codebook provisioning: serialize a fitted semcom codebook to JSON and back.

The serialized form is the *one-time handshake payload* -- it carries the shared
vocabulary (field paths, string tokens, per-field ranges/types, codeword
assignments, character model) so a remote peer can rebuild the exact decoder.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter

from semcom.codebook import Codebook, FieldPrior

VERSION = 1


def codebook_to_dict(cb: Codebook) -> dict:
    return {
        "version": VERSION,
        "K_FIELD": cb.K_FIELD,
        "K_STR": cb.K_STR,
        "n_str_tokens": cb.n_str_tokens,
        "max_fields": cb.max_fields,
        "escape_field_cw": cb.escape_field_cw,
        "escape_str_cw": cb.escape_str_cw,
        "field_paths": cb.field_paths,
        "field_codewords": {p: cw for p, cw in cb.field_codewords.items()},
        "str_tokens": cb.str_tokens,
        "str_codewords": {s: cw for s, cw in cb.str_codewords.items()},
        "priors": [
            {
                "path": pr.path,
                "freq": pr.freq,
                "type_probs": pr.type_probs,
                "is_int": pr.is_int,
                "distinct_ints": list(pr.distinct_ints),
                "vmin": pr.vmin,
                "vmax": pr.vmax,
                "is_const": pr.is_const,
                "const_value": pr.const_value,
                "str_token_ids": pr.str_token_ids,
                "escape_prob": pr.escape_prob,
            }
            for pr in (cb.priors.get(p) for p in cb.field_paths)
            if pr is not None
        ],
        "char_counts": dict(cb.char_counts),
        "_total_chars": cb._total_chars,
        "fitted": cb.fitted,
    }


def codebook_hash(cb: Codebook) -> str:
    """Short stable hash of the serialized codebook (handshake identity)."""
    blob = json.dumps(codebook_to_dict(cb), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def dict_to_codebook(d: dict) -> Codebook:
    cb = Codebook(K_FIELD=d["K_FIELD"], K_STR=d["K_STR"],
                  n_str_tokens=d["n_str_tokens"], max_fields=d["max_fields"])
    cb.field_paths = list(d["field_paths"])
    cb.field_codewords = dict(d["field_codewords"])
    cb.escape_field_cw = d["escape_field_cw"]
    cb.str_tokens = list(d["str_tokens"])
    cb.str_codewords = dict(d["str_codewords"])
    cb.escape_str_cw = d["escape_str_cw"]
    cb.char_counts = Counter(d["char_counts"])
    cb._total_chars = d["_total_chars"]
    cb.priors = {}
    for p in d["priors"]:
        cb.priors[p["path"]] = FieldPrior(
            path=p["path"],
            freq=p.get("freq", 0.0),
            type_probs=dict(p["type_probs"]),
            is_int=bool(p.get("is_int", False)),
            distinct_ints=tuple(p.get("distinct_ints", [])),
            vmin=p.get("vmin", 0.0),
            vmax=p.get("vmax", 1.0),
            is_const=bool(p.get("is_const", False)),
            const_value=p.get("const_value"),
            str_token_ids=list(p.get("str_token_ids", [])),
            escape_prob=p.get("escape_prob", 0.2),
        )
    cb.fitted = True
    return cb
