"""semlink - drop-in semantic payload codec for any project.

One class to learn:

    from semlink import Codec

    codec = Codec.fit(training_messages)     # learn the message vocabulary
    body  = codec.encode(msg)                # opaque wire bytes (SCM1)
    dm    = codec.decode(body)               # .obj (message) + .quality (conf)

    # HTTP negotiation (works with Flask/Django/anything):
    codec.wants_encoded(request_headers)     # did this peer ask for semcom?
    codec.request_headers()                  # what a client should send
    body, headers = codec.payload(msg)       # response body + X-Semcom-* headers

    # verify + resilience testing:
    codec.verify(original, decoded)          # per-field meaning verdicts
    codec.noisy_roundtrip(msg, flip=0.03)    # send/receive report over BSC

Framework adapters in ``semlink.flask`` and ``semlink.django``.
"""

import os
import sys

# Make ``semcom`` importable even when the package is copied around without a
# proper install (this project historically relies on repo-root path tricks).
try:  # pragma: no cover - import guard
    import semcom  # noqa: F401
except ImportError:  # pragma: no cover
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _root not in sys.path:
        sys.path.insert(0, _root)

from .codec import Codec  # noqa: E402
from .codec import DecodedMessage  # noqa: E402

__version__ = "1.0.0"
__all__ = ["Codec", "DecodedMessage", "__version__"]
