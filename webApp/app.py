"""Flask app exposing the semantic codec as a negotiated HTTP payload layer.

Run:  python app.py            (then open http://127.0.0.1:5055)

Endpoints
---------
GET  /                    demo page
GET  /api/info            capabilities + codebook hash
GET  /api/codebook        serialized codebook (one-time provisioning)
GET  /api/telemetry       one telemetry message; responds `semcom+json`
                          if the client negotiates, else plain JSON
GET  /api/telemetry/batch plain-JSON list (for inspection / fallback)
POST /api/telemetry       uplink: accepts either plain JSON or a `semcom+json`
                          body and returns the receiver's reconstruction
GET  /api/demo/noisy      semantic-vs-RS(255,191) report over a BSC channel

This is the reference deployment of the ``semlink`` package (the drop-in
semantic payload codec): one ``Codec`` object drives encoding, decoding, HTTP
negotiation, provisioning, and the channel-simulation demos.  A lightweight
alternative for the telemetry + provisioning routes is
``semlink.flask.semlink_response`` / ``decode_request`` / ``provision_blueprint``.

Negotiation
-----------
Client sends:  Accept-Encoding: semcom+json  and  X-Semcom-Hash: <hash>
Server replies with an opaque `application/vnd.semcom+json` body carrying the
semantic bit stream plus X-Semcom-* headers.  No matching hash -> plain JSON.
"""

import json
import os
import sys

import numpy as np

_SEMCOM_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SEMCOM_ROOT not in sys.path:
    sys.path.insert(0, _SEMCOM_ROOT)

from flask import Flask, Response, request, jsonify, render_template

from bench.corpus import DOMAINS
from semlink import Codec
from semlink.flask import semlink_response, decode_request
from semlink.metrics import json_bytes, meaning_score
from semlink.testing import noisy_sem_roundtrip, run_noisy_demo

app = Flask(__name__)

# ---- provision the shared codebook from the iot_sensor corpus ----
TRAIN, TEST = DOMAINS["iot_sensor"]()
CODEC = Codec.fit(TRAIN)
CB_HASH = CODEC.hash
CODEBOOK_JSON = json.dumps(CODEC.to_json(), separators=(",", ":"))
CODEBOOK_BYTES = CODEBOOK_JSON.encode()
TEST_ITER = iter(TEST)


def _next_message():
    try:
        return next(TEST_ITER)
    except StopIteration:
        return TEST[0]


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/info")
def api_info():
    return jsonify({
        "codebook_hash": CB_HASH,
        "codebook_version": 1,
        "fields": len(CODEC.codebook.field_paths),
        "string_tokens": len(CODEC.codebook.str_tokens),
        "codebook_json_bytes": len(CODEBOOK_BYTES),
        "channel": "BPSK over Es/N0 (simulated)",
        "meaning_tolerance": "0.5% of learned span",
    })


@app.get("/api/codebook")
def api_codebook():
    return Response(
        CODEBOOK_JSON,
        mimetype="application/json",
        headers={"X-Semcom-Hash": CB_HASH, "Cache-Control": "public, max-age=86400"},
    )


@app.get("/api/telemetry")
def api_telemetry():
    resp = semlink_response(CODEC, _next_message(), request.headers)
    resp.headers["X-Semcom-Version"] = "1"
    resp.headers["Access-Control-Allow-Origin"] = "*"
    return resp


@app.get("/api/telemetry/batch")
def api_telemetry_batch():
    count = min(int(request.args.get("count", 5)), 20)
    return jsonify(list(TEST[:count]))


@app.route("/api/telemetry", methods=["POST"])
def api_telemetry_post():
    ctype = (request.content_type or "").lower()
    if "semcom" in ctype:
        try:
            msg, quality = decode_request(CODEC, request)
        except ValueError as e:
            return jsonify({"error": str(e)}), 422
        return jsonify({
            "received_encoding": ctype,
            "decoded": msg,
            "confidence": round(quality["message_conf"], 3),
            "alerts": quality.get("alerts", []),
        })
    try:
        msg = request.get_json(force=True)
    except Exception:
        return jsonify({"error": "invalid JSON"}), 400
    try:
        dm = CODEC.decode(CODEC.encode(msg))
    except Exception as e:
        return jsonify({"error": f"message outside codebook domain: {e}"}), 422
    return jsonify({
        "received_encoding": "application/json",
        "decoded": dm.obj,
        "confidence": round(dm.quality["message_conf"], 3),
        "json_bytes": json_bytes(msg),
        "body_bytes": len(CODEC.encode(msg)),
    })


@app.get("/api/demo/noisy")
def api_demo_noisy():
    try:
        flip = float(request.args.get("flip", 0.03))
    except ValueError:
        flip = 0.03
    if not (0 <= flip <= 0.5):
        flip = 0.03
    n = min(int(request.args.get("n", 12)), len(TEST))
    return jsonify(run_noisy_demo(CODEC.codebook, list(TEST[:n]), flip))


@app.get("/api/demo/codes")
def api_demo_codes():
    """Head-to-head of the four channel codes over a BSC of flip prob ``flip``.

    ``flip`` in [0, 0.5], ``n`` frames per codec (default 8, max 12). Returns
    per-codec BER/BLER/rate/decode-time, the uncoded-BSC reference, and the
    semantic codec's meaning score (context row, different metric)."""
    try:
        flip = float(request.args.get("flip", 0.05))
    except ValueError:
        flip = 0.05
    flip = min(max(flip, 0.0), 0.5)
    try:
        n = min(int(request.args.get("n", 8)), 12)
    except ValueError:
        n = 8
    from codes_demo import run_all
    codes = run_all(flip, n)
    rng = np.random.default_rng(7)
    sem_meaning, sem_min, Rs = [], [], []
    for msg in TEST[:min(n, len(TEST))]:
        dm, R, _ = noisy_sem_roundtrip(CODEC.codebook, msg, flip, rng=rng)
        m = meaning_score(msg, dm.obj, CODEC.codebook)["meaning"]
        sem_meaning.append(m)
        sem_min.append(m)
        Rs.append(R)
    return jsonify({
        "flip": flip,
        "n": n,
        "uncoded_ber": round(flip, 4),
        "codes": codes,
        "semantic": {
            "sem_mean": round(100.0 * sum(sem_meaning) / len(sem_meaning), 1) if sem_meaning else 0.0,
            "sem_min": round(100.0 * min(sem_min), 1) if sem_min else 0.0,
        },
        "R": max(Rs) if Rs else 1,
        "note": "BER = info-bit error rate; polar CRC-reject and RS decode "
                "failure count the whole frame. Semantic is meaning% within "
                "0.5% span (shown for context, not bit-exact BER).",
    })


@app.get("/api/demo/roundtrip")
def api_demo_roundtrip():
    """Send/receive verification: original message vs decoded, field-by-field.

    ``flip`` runs the bits through a BSC channel first (0 = clean round-trip),
    ``i`` pins a specific corpus message for reproducibility."""
    try:
        flip = float(request.args.get("flip", 0.0))
    except ValueError:
        flip = 0.0
    if not (0 <= flip <= 0.5):
        flip = 0.0
    i = request.args.get("i")
    if i is None:
        msg = _next_message()
    else:
        msg = TEST[int(i) % len(TEST)]
    report = CODEC.noisy_roundtrip(msg, flip=flip)
    report["exact"] = 0.0
    return jsonify(report)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5055, debug=False, use_reloader=False)
