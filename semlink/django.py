"""Django integration helpers (mirror of ``semlink.flask``).

    from django.http import HttpRequest
    from semlink import Codec
    from semlink.django import semlink_response, decode_request

    codec = Codec.fit(training_messages)

    def telemetry(request: HttpRequest):
        return semlink_response(codec, build_message(), request)

    def ingest(request: HttpRequest):
        msg, quality = decode_request(codec, request)   # semcom OR plain JSON

Django is imported lazily so the core library stays framework-independent.
"""

from __future__ import annotations


def semlink_response(codec, msg, request):
    """Return an ``HttpResponse``: the semcom body if negotiated, else JSON."""
    from django.http import HttpResponse, JsonResponse
    if codec.wants_encoded(request.headers):
        body, hdrs = codec.payload(msg)
        resp = HttpResponse(body, content_type=codec.CONTENT_TYPE)
        for k, v in hdrs.items():
            if k.lower() != "content-type":
                resp[k] = v
        return resp
    return JsonResponse(msg)


def decode_request(codec, request):
    """Decode an incoming request: ``semcom+json`` body or plain JSON.

    Returns ``(message, quality_or_None)``.
    """
    import json as _json
    ctype = (request.content_type or "").lower()
    if "semcom" in ctype:
        dm = codec.decode(request.body)
        return dm.obj, dm.quality
    return _json.loads(request.body or b"{}"), None
