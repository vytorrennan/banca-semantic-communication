"""Flask integration helpers.

    from flask import Flask, request
    from semlink import Codec
    from semlink.flask import semlink_response, decode_request, provision_blueprint

    codec = Codec.fit(training_messages)
    app = Flask(__name__)
    app.register_blueprint(provision_blueprint(codec))     # /_semlink/codebook + /info

    @app.get("/api/telemetry")
    def telemetry():
        return semlink_response(codec, build_message(), request.headers)

    @app.post("/api/telemetry")
    def ingest():
        msg, quality = decode_request(codec, request)       # semcom OR plain JSON
        ...

Framework dependencies are imported lazily so the core library stays dependency-free.
"""

from __future__ import annotations


def semlink_response(codec, msg, headers=None):
    """Return a ``flask.Response``: the semcom body if the peer negotiated it,
    otherwise plain JSON.  ``headers`` is usually ``request.headers``."""
    from flask import Response, jsonify
    headers = headers or {}
    if codec.wants_encoded(headers):
        body, hdrs = codec.payload(msg)
        return Response(body, mimetype=codec.CONTENT_TYPE, headers=hdrs)
    return jsonify(msg)


def decode_request(codec, request):
    """Decode an incoming request: a ``semcom+json`` body or plain JSON.

    Returns ``(message, quality_or_None)``.  Raises ``ValueError`` on a
    malformed body; semcom bodies that fail to decode raise too.
    """
    ctype = (request.content_type or "").lower()
    if "semcom" in ctype:
        dm = codec.decode(request.data)
        return dm.obj, dm.quality
    return request.get_json(force=True), None


def provision_blueprint(codec, url_prefix="/_semlink"):
    """Blueprint exposing ``GET /codebook`` (provisioning) and ``GET /info``."""
    import json as _json

    from flask import Blueprint, Response, jsonify

    bp = Blueprint("semlink", __name__, url_prefix=url_prefix)

    @bp.get("/codebook")
    def _codebook():
        return Response(
            _json.dumps(codec.to_json(), separators=(",", ":")),
            mimetype="application/json",
            headers={codec.HASH_HEADER: codec.hash,
                     "Cache-Control": "public, max-age=86400"},
        )

    @bp.get("/info")
    def _info():
        return jsonify({
            "codebook_hash": codec.hash,
            "codebook_version": 1,
            "fields": len(codec.codebook.field_paths),
            "string_tokens": len(codec.codebook.str_tokens),
        })

    return bp
