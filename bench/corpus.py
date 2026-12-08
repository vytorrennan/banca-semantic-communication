"""Real-world-ish JSON payload corpus across application domains.

Each generator yields (train_messages, test_messages) with realistic, varied
data.  Fields and value ranges are drawn from distributions so train/test share
structure (a fitted codebook) while values stay distinct.
"""
from __future__ import annotations

import random


def _pick(rng, choices):
    return choices[rng.randrange(len(choices))]


def iot_sensor():
    """Smart-home / industrial sensor telemetry."""
    devs = ["thermo-01", "thermo-02", "co2-kitchen", "hum-bath", "motion-hall",
            "power-main", "valve-b2", "temp-lab", "pres-basement", "air-heat"]
    units = ["celsius", "ppm", "percent", "kwh", "bar"]
    locs = ["kitchen", "bathroom", "hall", "lab", "basement", "living", "garage",
            "server", "roof", "storage"]

    def gen(rng):
        d = {
            "device": _pick(rng, devs),
            "ts": f"2026-08-11T{rng.randrange(0, 24):02d}:{rng.randrange(0, 60):02d}:{rng.randrange(0, 60):02d}Z",
            "location": _pick(rng, locs),
            "status": _pick(rng, ["ok", "ok", "ok", "warn", "alert"]),
            "battery": round(rng.uniform(20, 100), 1),
        }
        if d["device"].startswith("co2"):
            d.update({"metric": "co2", "value": round(rng.uniform(380, 2000), 1),
                      "unit": "ppm"})
        elif d["device"].startswith("thermo"):
            d.update({"metric": "temperature", "value": round(rng.uniform(-10, 45), 1),
                      "unit": "celsius"})
        elif d["device"].startswith("hum"):
            d.update({"metric": "humidity", "value": round(rng.uniform(15, 90), 1),
                      "unit": "percent"})
        elif d["device"].startswith("power"):
            d.update({"metric": "power", "value": round(rng.uniform(0.05, 12.0), 2),
                      "unit": "kwh"})
        else:
            d.update({"metric": "pressure", "value": round(rng.uniform(0.5, 6.0), 2),
                      "unit": "bar"})
        return d
    return [gen(random.Random(s)) for s in range(400)], [gen(random.Random(s + 10000)) for s in range(300)]


def web_analytics():
    """Web server / analytics event payloads."""
    pages = ["/home", "/pricing", "/docs", "/api/auth", "/checkout", "/blog/6g",
             "/login", "/signup", "/dashboard", "/settings"]
    ua = ["chrome/131", "firefox/132", "safari/18", "edge/131", "curl/8.9"]
    countries = ["US", "DE", "FR", "JP", "BR", "IN", "GB", "CA", "AU", "NL"]
    browsers = ["chrome", "firefox", "safari", "edge"]

    def gen(rng):
        return {
            "event": _pick(rng, ["pageview", "pageview", "pageview", "click",
                                 "purchase", "signup_complete"]),
            "session_id": f"{rng.randrange(10**7, 10**8)}",
            "user": {"id": rng.randrange(1000, 99999),
                     "country": _pick(rng, countries),
                     "is_premium": rng.random() < 0.2},
            "page": _pick(rng, pages),
            "referrer": _pick(rng, ["google.com", "direct", "newsletter", "github.com", "bing.com", None]),
            "browser": _pick(rng, browsers),
            "ua": _pick(rng, ua),
            "load_ms": rng.randrange(40, 4000),
            "value": round(rng.uniform(0, 150), 2),
            "ts": f"2026-08-11T{rng.randrange(0,24):02d}:{rng.randrange(0,60):02d}:{rng.randrange(0,60):02d}Z",
        }
    return [gen(random.Random(s)) for s in range(400)], [gen(random.Random(s + 10000)) for s in range(300)]


def fleet():
    """Vehicle / fleet telemetry with nested position data."""
    vehicles = ["car-4521", "car-9987", "van-110", "truck-88", "bus-03",
                "taxi-774", "truck-7", "car-3320", "van-99", "car-1102"]
    statuses = ["moving", "moving", "moving", "idle", "stopped", "charging"]
    cities = ["berlin", "paris", "tokyo", "sf", "amsterdam", "stockholm", "lisbon"]
    drv = ["alice", "bob", "carol", "dave", "erin", "frank", "grace", "heidi"]

    def gen(rng):
        return {
            "vehicle": _pick(rng, vehicles),
            "driver": _pick(rng, drv),
            "status": _pick(rng, statuses),
            "city": _pick(rng, cities),
            "position": {"lat": round(rng.uniform(35, 60), 6),
                         "lon": round(rng.uniform(-10, 30), 6)},
            "speed_kmh": round(rng.uniform(0, 130), 1),
            "battery_pct": rng.randrange(5, 100),
            "odometer_km": round(rng.uniform(0, 200000), 1),
            "trip": {"id": rng.randrange(1, 99999),
                     "distance_km": round(rng.uniform(0.1, 900), 1),
                     "eta_min": rng.randrange(1, 240)},
            "maintenance": rng.random() < 0.08,
            "ts": f"2026-08-11T{rng.randrange(0,24):02d}:{rng.randrange(0,60):02d}Z",
        }
    return [gen(random.Random(s)) for s in range(400)], [gen(random.Random(s + 10000)) for s in range(300)]


def banking():
    """Payment / banking transaction messages (desktop+mobile)."""
    ccys = ["EUR", "USD", "GBP", "JPY", "SEK", "CHF"]
    methods = ["card", "card", "sepa", "swift", "paypal", "applepay"]
    statuses = ["approved", "approved", "approved", "declined", "pending", "failed"]
    merchants = ["amazon.de", "netflix", "spotify", "lidl", "ikea", "hugo-boss",
                 "db-bahn", "airbnb", "steam", "local-cafe"]
    ctry = ["DE", "FR", "US", "NL", "GB", "SE", "CH", "JP"]

    def gen(rng):
        return {
            "txn": {"id": f"txn-{rng.randrange(10**6, 10**7)}",
                    "amount": round(rng.uniform(0.5, 5000), 2),
                    "currency": _pick(rng, ccys),
                    "status": _pick(rng, statuses),
                    "method": _pick(rng, methods),
                    "merchant": _pick(rng, merchants),
                    "country": _pick(rng, ctry),
                    "risk_score": round(rng.uniform(0, 1), 3)},
            "customer": {"id": rng.randrange(10000, 999999),
                         "tier": _pick(rng, ["basic", "basic", "gold", "platinum"]),
                         "verified": rng.random() < 0.9},
            "ts": f"2026-08-11T{rng.randrange(0,24):02d}:{rng.randrange(0,60):02d}:{rng.randrange(0,60):02d}Z",
        }
    return [gen(random.Random(s)) for s in range(400)], [gen(random.Random(s + 10000)) for s in range(300)]


def app_health():
    """App / service heartbeat & health messages (IoT + backend)."""
    services = ["auth-svc", "db-primary", "db-replica", "search", "ingest",
                "ml-infer", "cdn-edge", "queue", "scheduler", "api-gw"]
    regions = ["eu-central-1", "us-east-1", "ap-northeast-1", "eu-west-2"]
    langs = ["python", "rust", "go", "java", "node"]
    vers = ["1.4.2", "2.0.1", "3.1.0", "2.9.4", "1.2.0"]

    def gen(rng):
        return {
            "service": _pick(rng, services),
            "region": _pick(rng, regions),
            "instance": f"i-{rng.randrange(10**7, 10**8)}",
            "version": _pick(rng, vers),
            "language": _pick(rng, langs),
            "healthy": rng.random() < 0.92,
            "uptime_s": rng.randrange(10, 10**6),
            "cpu": round(rng.uniform(0, 100), 1),
            "mem": round(rng.uniform(0, 100), 1),
            "latency_ms": round(rng.uniform(0.5, 900), 2),
            "requests": rng.randrange(0, 10**6),
            "errors": rng.randrange(0, 200),
            "ts": f"2026-08-11T{rng.randrange(0,24):02d}:{rng.randrange(0,60):02d}Z",
        }
    return [gen(random.Random(s)) for s in range(400)], [gen(random.Random(s + 10000)) for s in range(300)]


def market():
    """Market / finance stream messages."""
    symbols = ["AAPL", "TSLA", "NVDA", "EURUSD", "BTCUSD", "GOOGL", "MSFT",
               "AMZN", "ETHUSD", "XAUUSD"]
    kinds = ["quote", "trade", "quote", "trade", "order"]
    sides = ["buy", "sell"]
    venues = ["NYSE", "NASDAQ", "FXCM", "BINANCE", "LSE"]
    states = ["open", "open", "closed", "halted", "open"]

    def gen(rng):
        base = {"symbol": _pick(rng, symbols), "ts": f"2026-08-11T{rng.randrange(0,24):02d}:{rng.randrange(0,60):02d}:{rng.randrange(0,60):02d}.{rng.randrange(100,999)}Z"}
        kind = _pick(rng, kinds)
        if kind == "quote":
            px = round(rng.uniform(1, 4000), 2)
            base.update({"type": "quote", "bid": px, "ask": round(px + rng.uniform(0.01, 3), 2),
                         "venue": _pick(rng, venues), "market_state": _pick(rng, states)})
        elif kind == "trade":
            base.update({"type": "trade", "price": round(rng.uniform(1, 4000), 2),
                         "qty": rng.randrange(1, 5000), "side": _pick(rng, sides),
                         "venue": _pick(rng, venues)})
        else:
            base.update({"type": "order", "action": _pick(rng, ["limit", "stop", "cancel"]),
                         "price": round(rng.uniform(1, 4000), 2),
                         "qty": rng.randrange(1, 1000)})
        return base
    return [gen(random.Random(s)) for s in range(400)], [gen(random.Random(s + 10000)) for s in range(300)]


DOMAINS = {
    "iot_sensor": iot_sensor,
    "web_analytics": web_analytics,
    "fleet": fleet,
    "banking": banking,
    "app_health": app_health,
    "market": market,
}


def all_domains():
    for name, fn in DOMAINS.items():
        train, test = fn()
        yield name, train, test
