"""The high-level API: one ``Codec`` object for any project.

    from semlink import Codec

    codec = Codec.fit(training_messages)   # one per message shape / endpoint
    body  = codec.encode(msg)              # -> opaque wire bytes
    dm    = codec.decode(body)             # -> DecodedMessage(.obj, .quality)
    codec.verify(original, decoded)        # -> per-field meaning verdicts

    # HTTP negotiation (framework-agnostic):
    codec.request_headers()                # what a client sends
    codec.wants_encoded(headers)           # server-side check
    body, headers = codec.payload(msg)     # response body + X-Semcom-* headers

The codebook is fitted offline from a corpus of messages that the endpoint
actually produces.  It is serialized once (``to_json`` / ``load`` / ``save``)
and shipped to peers as the one-time handshake payload; ``hash`` is its
identity in the negotiation.
"""

from __future__ import annotations

import json

from semcom.codebook import Codebook
from semcom.codec import SemanticEncoder, SemanticDecoder, DecodedMessage

from .wire import pack, unpack
from .provisioning import codebook_to_dict, dict_to_codebook, codebook_hash
from .metrics import json_bytes, field_report
from .testing import noisy_sem_roundtrip

NEGOTIATION_HEADER = "X-Semcom-Encoding"
HASH_HEADER = "X-Semcom-Hash"
CONTENT_TYPE = "application/vnd.semcom+json"
NEGOTIATION_VALUE = "semcom+json"


class Codec:
    NEGOTIATION_HEADER = NEGOTIATION_HEADER
    HASH_HEADER = HASH_HEADER
    CONTENT_TYPE = CONTENT_TYPE
    NEGOTIATION_VALUE = NEGOTIATION_VALUE

    def __init__(self, codebook: Codebook | None = None):
        self.codebook = codebook
        self._enc = SemanticEncoder(codebook) if codebook is not None else None
        self._dec = SemanticDecoder(codebook) if codebook is not None else None

    # ------------------------------------------------------------- provisioning
    @classmethod
    def fit(cls, corpus, **fit_kwargs) -> "Codec":
        """Learn a codebook from a corpus of JSON-serializable messages."""
        return cls(Codebook().fit(list(corpus), **fit_kwargs))

    @classmethod
    def from_json(cls, doc: dict) -> "Codec":
        return cls(dict_to_codebook(doc))

    @classmethod
    def load(cls, path) -> "Codec":
        with open(path) as f:
            return cls.from_json(json.load(f))

    def save(self, path) -> None:
        with open(path, "w") as f:
            json.dump(self.to_json(), f)

    def to_json(self) -> dict:
        return codebook_to_dict(self.codebook)

    @property
    def hash(self) -> str:
        return codebook_hash(self.codebook)

    # --------------------------------------------------------------- encoding
    def encode(self, msg) -> bytes:
        """Message -> opaque wire body (``SCM1`` + bits)."""
        return pack(self._enc.encode(msg).bits)

    def decode(self, body: bytes, llr=None) -> DecodedMessage:
        """Wire body -> DecodedMessage (``.obj`` message, ``.quality`` dict)."""
        bits = unpack(body)
        return self._dec.decode(bits, llr=llr, n_bits=len(bits))

    def bit_count(self, msg) -> int:
        return int(self._enc.encode(msg).bits.size)

    def verify(self, orig, decoded=None, body=None) -> dict:
        """Per-field send/receive report (meaning score + verdicts)."""
        if decoded is None:
            if body is None:
                raise ValueError("verify needs either `decoded` or `body`")
            decoded = self.decode(body).obj
        return field_report(orig, decoded, self.codebook)

    # ----------------------------------------------------------- HTTP negotiation
    def request_headers(self) -> dict:
        """Headers a client sends to request an encoded response."""
        return {NEGOTIATION_HEADER: NEGOTIATION_VALUE, HASH_HEADER: self.hash}

    def wants_encoded(self, headers: dict) -> bool:
        """Server-side check: did this peer negotiate semcom correctly?"""
        enc = str(headers.get(NEGOTIATION_HEADER) or
                  headers.get("Accept-Encoding") or "").lower()
        return "semcom" in enc and str(headers.get(HASH_HEADER) or "") == self.hash

    def payload(self, msg) -> tuple[bytes, dict]:
        """Response body + headers for a negotiated HTTP response."""
        body = self.encode(msg)
        dm = self.decode(body)
        jb = json_bytes(msg)
        hdrs = {
            "Content-Type": CONTENT_TYPE,
            NEGOTIATION_HEADER: "1",
            HASH_HEADER: self.hash,
            "X-Semcom-Bits": str(len(unpack(body))),
            "X-Semcom-Json-Bytes": str(jb),
            "X-Semcom-Body-Bytes": str(len(body)),
            "X-Semcom-Saving": "%.1f%%" % (100 * (1 - len(body) / max(1, jb))),
            "X-Semcom-Confidence": "%.3f" % dm.quality.get("message_conf", 0.0),
            "X-Semcom-Alerts": ",".join(dm.quality.get("alerts", [])) or "none",
        }
        return body, hdrs

    # ------------------------------------------------------------ testing tools
    def noisy_roundtrip(self, msg, flip: float = 0.0, rng=None) -> dict:
        """Send/receive report with an optional BSC channel in between."""
        if flip <= 0.0:
            dm = self.decode(self.encode(msg))
            R = 1
        else:
            dm, R, _ = noisy_sem_roundtrip(self.codebook, msg, flip, rng)
        report = self.verify(msg, decoded=dm.obj)
        body = self.encode(msg)
        jb = json_bytes(msg)
        return {
            "sent": msg,
            "received": dm.obj,
            "flip": flip,
            "R": R,
            "meaning": round(report["meaning"], 4),
            "fields_ok": report["fields_ok"],
            "fields_total": report["fields_total"],
            "confidence": round(dm.quality.get("message_conf", 0.0), 3),
            "alerts": dm.quality.get("alerts", []),
            "encoding": {
                "content_type": CONTENT_TYPE,
                "body_bytes": len(body),
                "json_bytes": jb,
                "saving": round(100 * (1 - len(body) / max(1, jb)), 1),
                "bits": len(unpack(body)),
                "hex": body[:40].hex(" "),
            },
            "fields": report["fields"],
        }
