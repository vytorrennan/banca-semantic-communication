"""Adapter that runs the first-generation codec (v1) inside the sembench evaluator.

It plugs the unchanged v1 pipeline into sembench's Factory/sender/receiver
interface so v1 is measured under the same data, channels, modulations and
shared-state accounting as the second generation (v2) and the conventional
baselines:

    JSON -> v1 SemanticEncoder bits -> [16-bit length | bits] -> v1 rotated
    repetition (fec.repeat, R copies) -> sembench binary block (BPSK/QAM)
    -> channel -> per-bit LLRs -> v1 soft-combining (fec.soft_combine)
    -> v1 soft-MAP SemanticDecoder -> JSON

Public settings (profile ``settings``):
    repetitions      v1 repetition factor R (>= 1)
    bits_per_symbol  1 (BPSK), 2, 4, 6 or 8 (Gray QAM, sembench's mapper)

Framing. v1's own wire body (``SCM1 | uint32 bitlen | bits``) carries the
semantic bit count in a header. Here the same information travels as a 16-bit
length field placed in front of the semantic bits and protected by the same
repetition, so the receiver never gets the original length for free. The
unrepeated stream is zero-padded to a whole number of QAM symbols before
repetition, so the block length divided by R is the padded stream length.

Acceptance. The receiver accepts a message only when v1's own message-level
CRC-8 passes and the decoder raised no alert (truncation, etc.); this is the
v1 ``quality`` verdict. v1's graceful-degradation output is still returned as
the value, so a confident wrong output counts as a silent error.

Shared state. The exported state is the serialized v1 codebook (the
``semlink`` provisioning JSON, compact separators), i.e. exactly the one-time
handshake payload v1 ships to its peers. sembench charges it per session.
"""

from __future__ import annotations

import json

import numpy as np
from sembench.core import Decoded, TxBlock

from semcom import fec
from semcom.codebook import Codebook
from semcom.codec import SemanticDecoder, SemanticEncoder

from .provisioning import codebook_to_dict, dict_to_codebook

LEN_BITS = 16


def _settings(config):
    r = int(config.get("repetitions", 1))
    m = int(config.get("bits_per_symbol", 1))
    if r < 1:
        raise ValueError("repetitions must be >= 1")
    if m not in (1, 2, 4, 6, 8):
        raise ValueError("bits_per_symbol must be 1, 2, 4, 6 or 8")
    return r, m


def _export(cb: Codebook) -> bytes:
    return json.dumps(codebook_to_dict(cb), sort_keys=True, separators=(",", ":")).encode()


def _import(state: bytes) -> Codebook:
    return dict_to_codebook(json.loads(state.decode()))


class Sender:
    def __init__(self, cb: Codebook, config):
        self.enc = SemanticEncoder(cb)
        self.r, self.m = _settings(config)

    def encode(self, value):
        sem = np.asarray(self.enc.encode(value).bits, dtype=np.int8)
        n = int(sem.size)
        if n >= 1 << LEN_BITS:
            raise ValueError(f"v1 message of {n} bits exceeds the {LEN_BITS}-bit length field")
        head = np.array([(n >> (LEN_BITS - 1 - i)) & 1 for i in range(LEN_BITS)], dtype=np.int8)
        base = np.concatenate([head, sem])
        pad = (-base.size) % self.m
        if pad:
            base = np.concatenate([base, np.zeros(pad, dtype=np.int8)])
        coded = fec.repeat(base, self.r)
        return [TxBlock(coded.astype(np.uint8), kind="bits", bits_per_symbol=self.m)]


class Receiver:
    def __init__(self, cb: Codebook, config):
        self.dec = SemanticDecoder(cb)
        self.r, self.m = _settings(config)

    def decode(self, observations):
        obs = [o for o in observations if o.kind == "bits"]
        if not obs:
            return Decoded(None, False, {"error": "no block"})
        llr = np.asarray(obs[0].values, dtype=np.float64)  # positive for bit 1
        if llr.size % self.r:
            return Decoded(None, False, {"error": "length not a multiple of R"})
        n_base = llr.size // self.r
        hard = (llr > 0).astype(np.int8)
        hb, cllr = fec.soft_combine(hard, llr, n_base, self.r)
        if n_base < LEN_BITS:
            return Decoded(None, False, {"error": "short block"})
        n = int("".join(str(int(b)) for b in hb[:LEN_BITS]), 2)
        if n == 0 or LEN_BITS + n > n_base or n_base - (LEN_BITS + n) >= self.m:
            return Decoded(None, False, {"error": "length field inconsistent"})
        bits = hb[LEN_BITS:LEN_BITS + n]
        soft = cllr[LEN_BITS:LEN_BITS + n]
        try:
            dm = self.dec.decode(bits, soft, n_bits=n)
        except Exception as exc:  # corrupted header/records can break parsing
            return Decoded(None, False, {"error": f"decode failed: {type(exc).__name__}"})
        q = dm.quality
        accepted = bool(q.get("crc_ok")) and not q.get("alerts")
        return Decoded(dm.obj, accepted, {
            "crc_ok": bool(q.get("crc_ok")),
            "alerts": list(q.get("alerts", [])),
            "message_conf": float(q.get("message_conf", 0.0)),
            "semantic_bits": n,
        })


class Factory:
    def fit(self, train_values, config, modality):
        if modality != "structured":
            raise ValueError("v1 (semlink) only codes JSON structured data")
        cb = Codebook().fit([v for v in train_values])
        state = _export(cb)
        cb = _import(state)  # the sender uses exactly what the receiver will rebuild
        return Sender(cb, config), state

    def restore(self, state, config, modality):
        return Receiver(_import(state), config)

    def sender_from_state(self, state, config, modality):
        return Sender(_import(state), config)
