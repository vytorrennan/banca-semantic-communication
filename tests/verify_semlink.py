"""End-to-end verification of the ``semlink`` package (standalone script).

Matches the repo convention (no pytest; verification via scripts):

    python tests/verify_semlink.py

Covers: fit + encode/decode round-trip, codebook provisioning
(to_json/from_json/save/load) and hash stability, HTTP negotiation
(request_headers / wants_encoded / payload), per-field verify() verdicts,
a noisy-channel round-trip, and the Flask adapter (semlink_response /
decode_request / provision_blueprint) exercised through a test client.
"""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from semlink import Codec  # noqa: E402

CORPUS = [
    {"sensor": "temp", "node": "a1", "value": 21.5, "battery": 87, "ok": True},
    {"sensor": "temp", "node": "a2", "value": 22.0, "battery": 84, "ok": True},
    {"sensor": "hum", "node": "b1", "value": 55.2, "battery": 12, "ok": False},
    {"sensor": "hum", "node": "b1", "value": 54.9, "battery": 11, "ok": False},
    {"sensor": "temp", "node": "c3", "value": 19.7, "battery": 99, "ok": True},
]
MSG = {"sensor": "temp", "node": "a1", "value": 21.8, "battery": 85, "ok": True}

_passed = 0


def check(name, cond, detail=""):
    global _passed
    if not cond:
        raise SystemExit(f"FAIL {name}  {detail}")
    _passed += 1
    print(f"ok  {name}")


codec = Codec.fit(CORPUS)

# 1) clean round-trip preserves meaning
body = codec.encode(MSG)
dm = codec.decode(body)
rep = codec.verify(MSG, decoded=dm.obj)
check("clean round-trip meaning", rep["meaning"] == 1.0,
      f"got {rep['meaning']}")
check("clean round-trip alerts", dm.quality["alerts"] == [], dm.quality["alerts"])
check("wire header", body[:4] == b"SCM1")

# 2) per-field verdicts
verdicts = {f["path"]: f["verdict"] for f in rep["fields"]}
check("verify verdicts", all(v in ("exact", "within 0.5% span") for v in verdicts.values()),
      str(verdicts))
check("verify via body only", codec.verify(MSG, body=body)["meaning"] == 1.0)

# 3) provisioning: to_json/from_json + save/load, stable hash
codec2 = Codec.from_json(codec.to_json())
check("from_json hash stable", codec2.hash == codec.hash)
with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
    path = f.name
codec.save(path)
codec3 = Codec.load(path)
os.unlink(path)
check("save/load hash stable", codec3.hash == codec.hash)
check("rebuilt decode matches", codec3.decode(codec3.encode(MSG)).obj == dm.obj)

# 4) HTTP negotiation
hdr = codec.request_headers()
check("request headers advertise semcom", "semcom" in hdr[codec.NEGOTIATION_HEADER])
check("wants_encoded positive", codec.wants_encoded({**hdr, "X-Semcom-Hash": codec.hash}))
check("wants_encoded rejects wrong hash",
      not codec.wants_encoded({"X-Semcom-Encoding": "semcom+json",
                               "X-Semcom-Hash": "0" * 16}))
check("wants_encoded rejects plain peer",
      not codec.wants_encoded({}))
pb, ph = codec.payload(MSG)
check("payload content-type", ph["Content-Type"] == codec.CONTENT_TYPE)
check("payload saving positive", float(ph["X-Semcom-Saving"].rstrip("%")) > 0)
check("payload body decodable", codec.decode(pb).obj == dm.obj)

# 5) noisy channel (BSC p=1%) still meaning-preserving
nrt = codec.noisy_roundtrip(MSG, flip=0.01)
check("noisy round-trip meaning", nrt["meaning"] == 1.0,
      f"got {nrt['meaning']} alerts={nrt['alerts']}")
check("noisy report shape", set(nrt) >= {"sent", "received", "flip", "R",
                                         "meaning", "encoding", "fields"})

# 6) Flask adapter via test client
from semlink.flask import semlink_response, decode_request, provision_blueprint  # noqa: E402
from flask import Flask, request  # noqa: E402

app = Flask(__name__)
app.register_blueprint(provision_blueprint(codec))

@app.get("/t")
def _t():
    return semlink_response(codec, MSG, request.headers)

@app.post("/u")
def _u():
    msg, quality = decode_request(codec, request)
    return {"decoded": msg, "conf": round(quality["message_conf"], 3)}

c = app.test_client()
h = codec.request_headers()
h["X-Semcom-Hash"] = codec.hash
raw = c.get("/t", headers=h)
check("flask negotiated response", "semcom" in raw.content_type)
check("flask blueprint info", c.get("/_semlink/info").get_json()["codebook_hash"] == codec.hash)
cb = c.get("/_semlink/codebook").get_json()
check("flask blueprint codebook rebuilds", Codec.from_json(cb).hash == codec.hash)
up = c.post("/u", data=raw.data, content_type=codec.CONTENT_TYPE).get_json()
check("flask uplink decode", up["decoded"] == dm.obj, str(up["decoded"]))
plain = c.get("/t")
check("flask JSON fallback", plain.content_type.startswith("application/json"))

print(f"\nALL SEMLINK TESTS PASSED ({_passed} checks)")
