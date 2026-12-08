"""Semantic-link client: negotiates `semcom+json` over HTTP and round-trips.

Run after starting the server (python app.py):

    python client.py [--flip 0.03]

Flow
----
1.  GET /api/info            -> codebook hash
2.  GET /api/codebook        -> provision + cache the shared codebook (one-time)
3.  GET /api/telemetry with  Accept-Encoding: semcom+json + X-Semcom-Hash
    -> opaque body -> unpack -> soft MAP decode -> message + confidence + saving
4.  POST the decoded message back as a `semcom+json` body -> server reconstructs
    (proves the uplink direction end to end)
5.  GET /api/demo/noisy?flip=.. -> semantic vs RS(255,191) over a BSC channel
"""

import argparse
import json
import os
import sys
import urllib.request

_SEMCOM_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SEMCOM_ROOT not in sys.path:
    sys.path.insert(0, _SEMCOM_ROOT)

from semlink import Codec  # noqa: E402

BASE = "http://127.0.0.1:5055"
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".client_codebook.json")


def http(method, path, body=None, headers=None, want_bytes=False):
    req = urllib.request.Request(BASE + path, data=body, method=method)
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    with urllib.request.urlopen(req) as r:
        data = r.read()
        return data if want_bytes else json.loads(data), dict(r.headers)


def provision():
    info, _ = http("GET", "/api/info")
    h = info["codebook_hash"]
    if os.path.exists(CACHE):
        with open(CACHE) as f:
            blob = json.load(f)
        if blob["hash"] == h:
            print(f"[provision] codebook cache hit  (hash {h})")
            return Codec.from_json(blob["codebook"]), h
    print(f"[provision] fetching codebook (hash {h})")
    blob, _ = http("GET", "/api/codebook")
    with open(CACHE, "w") as f:
        json.dump({"hash": h, "codebook": blob}, f)
    codec = Codec.from_json(blob)
    print(f"[provision] rebuilt codebook: {len(codec.codebook.field_paths)} fields, "
          f"{len(codec.codebook.str_tokens)} string tokens, {len(blob['char_counts'])} chars")
    return codec, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flip", type=float, default=0.03, help="BSC flip prob for noisy demo")
    args = ap.parse_args()

    print("== 1) provision shared codebook ==")
    codec, h = provision()

    print("\n== 2) downstream: negotiated semcom+json response ==")
    raw, headers = http("GET", "/api/telemetry",
                        headers={"X-Semcom-Encoding": "semcom+json",
                                 "X-Semcom-Hash": h, "Accept": "*/*"},
                        want_bytes=True)
    ctype = headers.get("Content-Type")
    if "semcom" not in ctype:
        print("negotiation failed (expected semcom+json); aborting")
        return
    dm = codec.decode(raw)
    print("  Content-Type        :", ctype)
    print("  confidence          :", dm.quality["message_conf"])
    print("  alerts              :", dm.quality.get("alerts"))
    print("  body bytes          :", headers.get("X-Semcom-Body-Bytes"),
          " vs JSON", headers.get("X-Semcom-Json-Bytes"),
          f"({headers.get('X-Semcom-Saving')} saved)")
    print("  decoded message     :", json.dumps(dm.obj, separators=(",", ":")))

    print("\n== 3) uplink: POST the decoded message back as semcom+json ==")
    up, _ = http("POST", "/api/telemetry", body=raw,
                 headers={"Content-Type": "application/vnd.semcom+json"})
    print("  server reconstructed:", json.dumps(up["decoded"], separators=(",", ":")))
    print("  server confidence   :", up["confidence"], "alerts:", up.get("alerts"))
    identical = json.dumps(up["decoded"], sort_keys=True) == json.dumps(dm.obj, sort_keys=True)
    print("  matches what client decoded:", identical)

    print(f"\n== 4) send/receive verification (BSC p={args.flip}) ==")
    rt, _ = http("GET", f"/api/demo/roundtrip?flip={args.flip}")
    print("  meaning : %.1f%% (%d/%d fields ok)  confidence: %.2f  alerts: %s"
          % (rt["meaning"] * 100, rt["fields_ok"], rt["fields_total"],
             rt["confidence"], rt["alerts"] or "none"))
    print("  wire    : %d B vs %d B JSON (%.1f%% saved, %d bits, R=%d)"
          % (rt["encoding"]["body_bytes"], rt["encoding"]["json_bytes"],
             rt["encoding"]["saving"], rt["encoding"]["bits"], rt["R"]))
    bad = [f for f in rt["fields"] if f["verdict"] not in ("exact", "within 0.5% span")]
    print("  SENT    :", json.dumps(rt["sent"], separators=(",", ":")))
    print("  RECEIVED:", json.dumps(rt["received"], separators=(",", ":")))
    if bad:
        print("  fields NOT meaning-preserved:")
        for f in bad:
            print(f"    {f['path']}  sent={json.dumps(f['sent'])}  got={json.dumps(f['received'])}  [{f['verdict']}]")
    else:
        print("  all fields meaning-preserved")

    print("\n== 5) fallback: no negotiation -> plain JSON ==")
    plain, _ = http("GET", "/api/telemetry")
    print("  Content-Type        : application/json")
    print("  message             :", json.dumps(plain, separators=(",", ":")))

    print(f"\n== 6) noisy channel demo (BSC p={args.flip}) ==")
    demo, _ = http("GET", f"/api/demo/noisy?flip={args.flip}&n=12")
    s = demo["summary"]
    print(f"  R(repetition) = {demo['R']} | messages = {demo['n']}")
    print(f"  semantic meaning : mean {s['sem_mean']}%  min {s['sem_min']}%")
    print(f"  bit+RS(255,191)  : mean {s['base_mean']}%  min {s['base_min']}%")
    bad = [r for r in demo["rows"] if r["base_meaning"] < 50 and r["sem_meaning"] >= 90]
    print(f"  {len(bad)}/{len(demo['rows'])} messages where RS <50% but semantic >=90%")


if __name__ == "__main__":
    main()
