"""Minimal canonical CBOR (RFC 8949) encoder/decoder for the Tier-1 baseline.

Covers the message shapes used by the benchmark corpora (dicts, arrays,
strings, ints, floats, bool, null).  Map keys are sorted by their encoded
bytes (canonical determinism, RFC 7049/8949 §4.2.1) so the encoding is stable
like the compact-JSON variant.  Indefinite-length items and the bignum/simple
extensions are not needed by the corpus and raise.
"""

from __future__ import annotations

import struct


def _head(major: int, a: int) -> bytes:
    if a < 24:
        return bytes([(major << 5) | a])
    if a < 0x100:
        return bytes([(major << 5) | 24, a])
    if a < 0x10000:
        return bytes([(major << 5) | 25]) + a.to_bytes(2, "big")
    if a < 0x100000000:
        return bytes([(major << 5) | 26]) + a.to_bytes(4, "big")
    return bytes([(major << 5) | 27]) + a.to_bytes(8, "big")


def encode(obj) -> bytes:
    if obj is None:
        return b"\xf6"
    if obj is False:
        return b"\xf4"
    if obj is True:
        return b"\xf5"
    if isinstance(obj, int):
        if obj >= 0:
            return _head(0, obj)
        return _head(1, -1 - obj)
    if isinstance(obj, float):
        return b"\xfb" + struct.pack(">d", obj)
    if isinstance(obj, str):
        b = obj.encode("utf-8")
        return _head(3, len(b)) + b
    if isinstance(obj, (list, tuple)):
        return _head(4, len(obj)) + b"".join(encode(x) for x in obj)
    if isinstance(obj, dict):
        items = sorted(obj.items(), key=lambda kv: encode(kv[0]))
        return _head(5, len(items)) + b"".join(encode(k) + encode(v) for k, v in items)
    raise TypeError(f"CBOR: unsupported type {type(obj)}")


def _decode(data: bytes, i: int):
    ib = data[i]
    i += 1
    major, ai = ib >> 5, ib & 0x1F
    if ai < 24:
        val = ai
    elif ai == 24:
        val = data[i]; i += 1
    elif ai == 25:
        val = int.from_bytes(data[i:i + 2], "big"); i += 2
    elif ai == 26:
        val = int.from_bytes(data[i:i + 4], "big"); i += 4
    elif ai == 27:
        val = int.from_bytes(data[i:i + 8], "big"); i += 8
    else:
        raise ValueError("CBOR: indefinite-length items not supported")
    if major == 0:
        return val, i
    if major == 1:
        return -1 - val, i
    if major == 2:
        return data[i:i + val], i + val
    if major == 3:
        return data[i:i + val].decode("utf-8"), i + val
    if major == 4:
        out = []
        for _ in range(val):
            x, i = _decode(data, i)
            out.append(x)
        return out, i
    if major == 5:
        out = {}
        for _ in range(val):
            k, i = _decode(data, i)
            v, i = _decode(data, i)
            out[k] = v
        return out, i
    if major == 7:
        if ai == 20:
            return False, i
        if ai == 21:
            return True, i
        if ai == 22:
            return None, i
        if ai == 27:
            return struct.unpack(">d", data[i:i + 8])[0], i + 8
        raise ValueError(f"CBOR: unsupported simple value {ai}")
    raise ValueError(f"CBOR: unsupported major type {major}")


def decode(data: bytes):
    obj, end = _decode(data, 0)
    if end != len(data):
        raise ValueError("CBOR: trailing bytes")
    return obj
