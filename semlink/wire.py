"""Wire format for semantic payloads (the HTTP ``Content-Encoding`` unit).

    SCM1 | uint32 bitlen (big-endian) | packed semantic bits
"""

from __future__ import annotations

import struct

import numpy as np

MAGIC = b"SCM1"
VERSION = 1


def pack(bits) -> bytes:
    """Semantic bit stream -> opaque body."""
    bits = np.asarray(bits, dtype=np.uint8)
    n = bits.size
    if n == 0:
        return MAGIC + struct.pack(">I", 0)
    return MAGIC + struct.pack(">I", n) + np.packbits(bits, bitorder="big").tobytes()


def unpack(body: bytes) -> np.ndarray:
    """Opaque body -> semantic bits (int8 array)."""
    if not body.startswith(MAGIC) or len(body) < 8:
        raise ValueError("not a semcom body (missing SCM1 header)")
    n = struct.unpack(">I", body[4:8])[0]
    payload = body[8:]
    if len(payload) * 8 < n:
        raise ValueError(f"truncated semcom body: need {n} bits, have {len(payload) * 8}")
    return np.unpackbits(np.frombuffer(payload, np.uint8), bitorder="big")[:n]
