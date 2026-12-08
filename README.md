# semlink — a semantic payload codec you can drop into any project

`semlink` turns JSON messages into a short, **semantic** bit stream: a shared
**codebook** (fitted once from a training corpus) captures your message
vocabulary — field paths, recurring string tokens, per-field types and numeric
ranges — so the sender transmits *indices* instead of bytes, and the receiver
recovers **meaning** with soft-MAP decoding instead of separate error
correction. It is the drop-in HTTP/payload layer over the `semcom` core.

**The one thing to remember:** it is *meaning*-preserving, not *bit*-preserving
(see [Accuracy & limitations](#accuracy--limitations)). Strings, bools and
integers come back exact; floats come back within 0.5% of the learned value
span — and a message with corrupted bits still decodes to something usable.

---

## Install

```bash
pip install .            # both `semlink` and `semcom` are installed
pip install -e .         # editable, for development
pip install -e '.[flask]'  # + Flask adapter (also: [django], [webapp])
```

Requires Python ≥ 3.10 and `numpy`. No network at runtime; the codebook is
fitted and shipped as a ~2 KB JSON document (see [Provisioning](#provisioning)).

---

## 10-second example

```python
from semlink import Codec

# 1) fit a codebook from a corpus of messages your endpoint actually produces
codec = Codec.fit([
    {"sensor": "temp", "node": "a1", "value": 21.5, "battery": 87, "ok": True},
    {"sensor": "temp", "node": "a2", "value": 22.0, "battery": 84, "ok": True},
    {"sensor": "hum",  "node": "b1", "value": 55.2, "battery": 12, "ok": False},
    {"sensor": "hum",  "node": "b1", "value": 54.9, "battery": 11, "ok": False},
])

msg = {"sensor": "temp", "node": "a1", "value": 21.8, "battery": 85, "ok": True}

body   = codec.encode(msg)      # opaque wire bytes, starts with b"SCM1"
dm     = codec.decode(body)     # DecodedMessage
msg2   = dm.obj                 # the reconstructed JSON object
quality = dm.quality            # {"message_conf": ..., "alerts": [...], ...}

report = codec.verify(msg, decoded=dm.obj)   # per-field verdicts + meaning score
print(report["meaning"])                      # 1.0 = every field preserved
```

`dm.quality` contains `message_conf` (min per-field soft confidence, 0..1),
`crc_ok`, `alerts` (e.g. `"message_crc_fail"`, `"truncated_stream"`), and
per-field confidences.

---

## How it behaves on the wire

A body is `application/vnd.semcom+json`:

```
SCM1 | uint32 bit-length | packed semantic bits
```

| thing | value |
|---|---|
| body magic | `SCM1` (`b"SCM1"`) |
| `Content-Type` | `application/vnd.semcom+json` |
| negotiation flag | `X-Semcom-Encoding: semcom+json` (or `Accept-Encoding`) |
| handshake identity | `X-Semcom-Hash: <16-hex>` |
| response stats | `X-Semcom-Bits`, `-Json-Bytes`, `-Body-Bytes`, `-Saving`, `-Confidence`, `-Alerts` |

The protocol is three steps:

1. **Provisioning (one-time).** The server exposes the serialized codebook
   (JSON) plus its hash. The peer rebuilds the exact decoder from it.
2. **Negotiation.** A client that wants an encoded response sends
   `X-Semcom-Encoding: semcom+json` **and** the matching `X-Semcom-Hash`.
   Anything else gets plain JSON — the codec is strictly opt-in.
3. **Round-trip.** Server emits an `SCM1` body; the peer soft-MAP decodes it
   back to the message plus confidence.

A peer that never provisions simply receives ordinary JSON forever.

---

## One codec per message shape

Fit **one `Codec` per endpoint / message schema**. The codebook encodes the
vocabulary of that specific shape; a different shape is a different corpus.

```python
codec = Codec.fit(corpus)                              # defaults
codec = Codec.fit(corpus, max_fields=64,               # tune the vocabulary size
                  n_str_tokens=16)
```

Tips:

* The corpus should look like what the endpoint *actually* sends — value ranges
  and recurring strings are what the codec exploits. 50–500 messages is plenty.
* Known fields and known strings are replaced by codewords (cheap). Unseen
  fields/strings fall back to **escape** coding — they still work, just cost
  more bits.
* Integer fields with few distinct values are coded almost for free; constant
  fields cost zero bits.
* The codec is deterministic and has no neural network — the same corpus always
  produces the same codebook and the same hash.

---

## Provisioning (fitting once, shipping everywhere)

`Codec` serializes to JSON and back. That JSON **is** the one-time handshake
payload — ship it to every peer over any channel:

```python
codec.save("codebook.json")          # ~2 KB provisioning payload
peer = Codec.load("codebook.json")   # rebuild the exact decoder

peer.hash == codec.hash              # True — identity for negotiation
```

Any of these are equivalent:

```python
Codec.from_json(codec.to_json())
Codec.load("codebook.json")
codec.save("codebook.json")
```

---

## Integration recipes

### Plain Python (no web stack)

```python
codec = Codec.fit(training_messages)
body = codec.encode(msg)              # send body over any channel
dm   = codec.decode(body)             # receiver: .obj + .quality
```

### Flask

```python
from flask import Flask, request, jsonify
from semlink import Codec
from semlink.flask import semlink_response, decode_request, provision_blueprint

codec = Codec.fit(training_messages)
app = Flask(__name__)
app.register_blueprint(provision_blueprint(codec))   # GET /_semlink/codebook + /_semlink/info

@app.get("/telemetry")
def telemetry():
    return semlink_response(codec, build_message(), request.headers)

@app.post("/telemetry")
def ingest():
    msg, quality = decode_request(codec, request)   # accepts semcom OR plain JSON
    return jsonify({"received": msg,
                    "confidence": (quality or {}).get("message_conf")})
```

`semlink_response` negotiates for you: encoded body if the peer sent the right
headers, plain JSON otherwise. `decode_request` accepts either encoding.

### Django

```python
from django.http import JsonResponse, HttpRequest
from semlink import Codec
from semlink.django import semlink_response, decode_request

codec = Codec.fit(training_messages)

def telemetry(request: HttpRequest):
    return semlink_response(codec, build_message(), request)

def ingest(request: HttpRequest):
    msg, quality = decode_request(codec, request)
    return JsonResponse({"received": msg})
```

### Any other HTTP stack (manual negotiation)

The whole negotiation is two method calls, so it drops into any framework:

```python
# server side, in your handler
if codec.wants_encoded(request_headers):        # peer sent matching hash?
    body, headers = codec.payload(msg)           # (SCM1 body, X-Semcom-* headers)
    return Response(body, content_type=codec.CONTENT_TYPE, headers=headers)
return json_response(msg)                        # fallback: plain JSON
```

```python
# client side, in any language
from semlink import Codec
peer = Codec.load("codebook.json")               # one-time handshake
response_headers = peer.request_headers()        # {"X-Semcom-Encoding": ..., "X-Semcom-Hash": ...}
# ...GET with those headers...
dm = peer.decode(body_bytes)                     # dm.obj, dm.quality
```

Reference client against the included demo server:

```python
import json, urllib.request
from semlink import Codec

BASE = "http://127.0.0.1:5055"
peer = Codec.from_json(json.load(urllib.request.urlopen(BASE + "/api/codebook")))

req = urllib.request.Request(BASE + "/api/telemetry", headers=peer.request_headers())
with urllib.request.urlopen(req) as r:
    body = r.read()
dm = peer.decode(body)
print(dm.obj)                 # the message
print(r.headers["X-Semcom-Saving"])   # e.g. "60.8%"
```

---

## Verifying meaning & testing resilience

```python
# clean-channel send/receive report, field by field
report = codec.verify(msg, decoded=dm.obj)     # or codec.verify(msg, body=body)
# report = {"meaning": 1.0, "fields": [{path, type, sent, received, verdict}, ...]}

# noisy-channel round-trip over a simulated BSC link
rep = codec.noisy_roundtrip(msg, flip=0.03)    # BSC bit-flip probability p
# rep = {"meaning": ..., "R": 5, "confidence": ..., "alerts": [...],
#        "encoding": {"body_bytes": ..., "json_bytes": ..., "saving": ...},
#        "fields": [...], ...}

# semantic vs RS(255,191) baseline over the same channel (demo/benchmark)
from semlink.testing import run_noisy_demo
run_noisy_demo(codec.codebook, messages, flip_p=0.03)
```

Verdicts are `"exact"`, `"within 0.5% span"` (numeric, inside the learned
tolerance), `"wrong"`, or `"missing"`.

---

## Accuracy & limitations

* **Lossy by design.** Floats are quantized onto a 20-bit fine grid over the
  learned `[min, max]` span — meaning-preserving within 0.5% of the span, but
  not byte-exact. Exactness is an all-or-nothing property of the RS baseline,
  not this codec. Applications that need bit-perfect reconstruction (encrypted
  payloads, checksums over raw bytes) should not use the semantic path.
* **Per-domain vocabulary.** The codebook is fitted per message shape. Real
  long-tailed logs mean more escape coding → savings shrink toward ~1.3–1.5x.
  Domain shift needs retraining (refit + re-provision + new hash).
* **Message bounds.** At most 63 flat records per message; escaped strings and
  escaped field paths are truncated to 63 bytes. Non-JSON types (sets, tuples,
  datetime) raise `TypeError` — serialize them first.
* **The win.** At typical channel conditions the semantic stream is ~2x shorter
  than UTF-8 JSON, and it stays ≥95% meaning-preserving on channels where a
  Reed–Solomon bit-by-bit baseline collapses to 0%. The full benchmark and an
  honest discussion of the fairness setup are in
  [WALKTHROUGH.md](WALKTHROUGH.md).

---

## HTTP wire protocol (for non-Python peers)

The only things a peer must implement are the `SCM1` framing and the codebook
reconstruction:

* **Codebook JSON** — `codec.to_json()`; keys: `version`, `K_FIELD`, `K_STR`,
  `n_str_tokens`, `max_fields`, `escape_field_cw`, `escape_str_cw`,
  `field_paths`, `field_codewords`, `str_tokens`, `str_codewords`, `priors[]`
  (per-field `freq`, `type_probs`, `is_int`, `distinct_ints`, `vmin`, `vmax`,
  `is_const`, `const_value`, `str_token_ids`, `escape_prob`), `char_counts`,
  `_total_chars`, `fitted`. Its SHA-256 (first 16 hex) is the handshake hash.
* **Body framing** — `SCM1` (4 B) | big-endian uint32 bit length | packed bits
  (MSB-first). Decoding is the soft-MAP algorithm in `semcom.codec`; in
  practice, run `semlink` on the peer if it has Python, or use the documented
  framing + hash checks to integrate a native implementation.

---

## Where things live

| path | what |
|---|---|
| `semlink/` | this package: `Codec`, wire framing, provisioning, metrics, channel-sim testing, `flask.py` / `django.py` adapters |
| `semcom/` | the core codec (`SemanticEncoder` / `SemanticDecoder`, codebook, RS, FEC) |
| `webApp/` | reference Flask deployment + CLI client + interactive demo page |
| `bench/` | 6-domain corpus + the full 168-scenario benchmark |
| `tests/verify_semlink.py` | 22-check standalone verification (`python tests/verify_semlink.py`) |
| `WALKTHROUGH.md` | line-level walkthrough of the whole system and its results |
