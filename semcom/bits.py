"""Bit-stream helpers for the semantic codec (MSB-first) and CRCs."""
from __future__ import annotations

import numpy as np


class BitWriter:
    def __init__(self):
        self.bits = []

    def w(self, val: int, n: int):
        if n <= 0:
            return
        for i in range(n - 1, -1, -1):
            self.bits.append(1 if (val >> i) & 1 else 0)

    def w_bits(self, bitlist):
        self.bits.extend(int(b) for b in bitlist)

    def w_bytes(self, data: bytes):
        for byte in data:
            self.w(byte, 8)

    def to_array(self) -> np.ndarray:
        return np.array(self.bits, dtype=np.int8)


class BitReader:
    def __init__(self, bits: np.ndarray, llr: np.ndarray = None):
        self.bits = np.asarray(bits, dtype=np.int8)
        self.llr = np.asarray(llr, dtype=np.float64) if llr is not None else None
        self.pos = 0

    def read(self, n: int):
        if self.pos + n > len(self.bits):
            n = max(0, len(self.bits) - self.pos)
        b = self.bits[self.pos:self.pos + n]
        l = self.llr[self.pos:self.pos + n] if self.llr is not None else np.zeros(n)
        self.pos += n
        return b, l

    def peek(self, n: int, offset: int = 0):
        start = self.pos + offset
        if start + n > len(self.bits):
            n = max(0, len(self.bits) - start)
        b = self.bits[start:start + n]
        l = self.llr[start:start + n] if self.llr is not None else np.zeros(n)
        return b, l

    def read_int(self, n: int) -> int:
        b, _ = self.read(n)
        v = 0
        for x in b:
            v = (v << 1) | int(x)
        return v

    @property
    def remaining(self) -> int:
        return max(0, len(self.bits) - self.pos)


def crc4(bits) -> int:
    """CRC-4 (poly x^4+x+1 = 0x3) over a bit list."""
    reg = 0
    for b in bits:
        top = (reg >> 3) & 1
        reg = ((reg << 1) | (1 if b else 0)) & 0xF
        if top:
            reg ^= 0x3
    return reg


def crc8(bits) -> int:
    """CRC-8 (poly x^8+x^2+x+1 = 0x07) over a bit list."""
    reg = 0
    for b in bits:
        top = (reg >> 7) & 1
        reg = ((reg << 1) | (1 if b else 0)) & 0xFF
        if top:
            reg ^= 0x07
    return reg


def llr_from_soft(soft: np.ndarray, sigma2: float) -> np.ndarray:
    """Per-bit LLR = log P(b=1|y)/P(b=0|y) for BPSK with noise variance sigma2."""
    return -2.0 * soft / sigma2
