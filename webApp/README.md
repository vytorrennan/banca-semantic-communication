# semcom+json — semantic communication as a web payload layer

A Flask demo that exposes the in-repo `semcom` codec as a **negotiated HTTP
payload encoding**: the payload of a normal HTTP request/response is replaced by
an opaque semantic bit stream when both ends share a codebook, with transparent
fallback to plain JSON otherwise.

**Important:** this is a *payload codec*, not a transport. TCP/TLS/HTTP still
guarantee byte-exactness, ordering, and security. The semantic layer only
shrinks (and makes decodable-under-loss) the JSON payloads that ride on top —
the same role it plays over a radio link in `bench/`.

## The protocol (3 steps)

1. **Provisioning.** `GET /api/codebook` returns the serialized shared codebook
   (field vocabulary, string tokens, per-field numeric ranges, codeword
   assignments) plus its hash in `X-Semcom-Hash`. This is the one-time handshake
   payload — ~2 KB here.
2. **Negotiation.** To get an encoded response the client sends
   `X-Semcom-Encoding: semcom+json` **and** `X-Semcom-Hash: <hash>`. The server
   replies `Content-Type: application/vnd.semcom+json` whose body is
   `SCM1 | uint32 bitlen | packed semantic bits`, plus `X-Semcom-*` headers
   (confidence, savings, alerts). (`Accept-Encoding` is accepted too, but
   browsers forbid overriding it, so the custom header is the primary flag.)
3. **Decode.** The client rebuilds the codebook from step 1 and soft-MAP decodes
   the body back to the JSON object. A client that never provisions just gets
   plain JSON forever.

Uplink works the same way: `POST` with `Content-Type:
application/vnd.semcom+json` and the opaque body; the server reconstructs the
message.

## Run it

```bash
cd /home/developer/Projects/semantic/first
.venv/bin/pip install -r webApp/requirements.txt

# terminal 1 — server
.venv/bin/python webApp/app.py            # http://127.0.0.1:5055

# terminal 2 — full Python client (handshake → downstream → uplink → noisy demo)
.venv/bin/python webApp/client.py --flip 0.03
```

Then open <http://127.0.0.1:5055> for the interactive page (negotiation demo,
fallback demo, noisy-channel comparison).

## Endpoints

| method | path | notes |
|---|---|---|
| GET | `/` | demo page |
| GET | `/api/info` | capabilities + codebook hash |
| GET | `/api/codebook` | serialized codebook (one-time, cacheable) |
| GET | `/api/telemetry` | one telemetry message; semcom body **if** negotiated |
| GET | `/api/telemetry/batch?count=5` | plain-JSON list (inspection) |
| POST | `/api/telemetry` | accepts plain JSON **or** a `semcom+json` body; returns the receiver's reconstruction + confidence |
| GET | `/api/demo/noisy?flip=0.03&n=12` | semantic vs RS(255,191) over a simulated BSC channel |
| GET | `/api/demo/codes?flip=0.05&n=8` | head-to-head of the four channel codes (LDPC, polar, conv/Viterbi, RS) over a BSC — BER/BLER/decode-time per codec + semantic meaning for context |
| GET | `/api/demo/roundtrip?flip=0&i=0` | send/receive report: original vs decoded, field-by-field verdicts |

## What the demo shows

* **~2.5x byte savings** on a typical `iot_sensor` message (58 B semantic body
  vs 146 B JSON) at 100% meaning, confidence ~0.90.
* **Graceful degradation:** at BSC p=0.03–0.05 the semantic stream (adaptive
  repetition + soft-combine + MAP) still recovers ~98% meaning while
  RS(255,191) collapses toward 0% (see `/api/demo/noisy`).
* **Fallback:** any client that does not negotiate the hash gets ordinary JSON.

## Files

```
webApp/
  app.py          Flask app: Codec-driven negotiation + endpoints (see ../README.md)
  client.py       reference client: handshake, downstream, uplink, fallback, noisy demo
  templates/index.html   interactive demo page
  requirements.txt
```

For the `semlink` library API (fitting, provisioning, Flask/Django adapters,
resilience testing) see the top-level [`README.md`](../README.md).
