"""Baseline vs v1 vs v2 on the GHCN-Daily development split (same protocol).

Selection rule = sembench's calibration rule (runner.select_policies) with the
point-estimate target: per family, condition and session length, the cheapest
profile (uses + state_bits/session) reaching >= 99% success; if none reaches it,
the profile with the highest success. Profiles with clean-channel failures are
excluded, as in sembench.
"""
import glob
import json
import sys

HERE = sys.argv[1]
base = json.load(open(HERE + "/ghcnd_dev_v2_baselines_summary.json"))
v1 = json.load(open(HERE + "/v1_summary.json"))
rows = base + v1
cfg = json.load(open(HERE + "/v1-ghcnd.json"))
conds = [c["id"] for c in cfg["channels"]]
CONV = ("rs", "conv", "ldpc5g", "polar5g")
T = 0.99


def pick(fam_rows, session):
    cand = [r for r in fam_rows if r["clean_failures"] == 0]
    if not cand:
        return None
    cost = lambda r: r["uses_mean"] + r["state_bits"] / session
    q = [r for r in cand if r["success"] >= T]
    if q:
        return min(q, key=lambda r: (cost(r), -r["success"], r["profile"]))
    return min(cand, key=lambda r: (-r["success"], cost(r), r["profile"]))


out = {"sessions": {}, "state": {}, "silent": {}}
for fam in ("semlink", "semcom") + CONV:
    fr = [r for r in rows if r["family"] == fam]
    out["silent"][fam] = [sum(r["silent_errors"] for r in fr), sum(r["trials"] for r in fr)]
    out["state"][fam] = sorted({r["raw_state_bytes"] for r in fr})
for session in cfg["session_lengths"]:
    tab = []
    for c in conds:
        cr = [r for r in rows if r["condition"] == c]
        sel = {}
        for fam in ("semlink", "semcom") + CONV:
            p = pick([r for r in cr if r["family"] == fam], session)
            if p:
                sel[fam] = {"profile": p["profile"], "success": p["success"],
                            "cost": p["uses_mean"] + p["state_bits"] / session,
                            "uses": p["uses_mean"], "state_bits": p["state_bits"]}
        conv = [dict(sel[f], family=f) for f in CONV if f in sel]
        okc = [x for x in conv if x["success"] >= T]
        best = min(okc, key=lambda x: x["cost"]) if okc else max(conv, key=lambda x: (x["success"], -x["cost"]))
        tab.append({"condition": c, "best_conv": best, "v1": sel.get("semlink"), "v2": sel.get("semcom")})
    out["sessions"][session] = tab


def ladder_tol(prefix_list, sysname, session):
    """Noisiest step of each ladder still >= 99%, before the first miss."""
    res = {}
    tab = {r["condition"]: r for r in out["sessions"][session]}
    for name, steps in prefix_list.items():
        last = None
        for s in steps:
            x = tab[s][sysname]
            if x is None or x["success"] < T:
                break
            last = s
        res[name] = last
    return res


ladders = {
    "AWGN": ["awgn-16", "awgn-12", "awgn-8", "awgn-4", "awgn-0", "awgn-m3", "awgn-m6"],
    "BSC": ["bsc-0.005", "bsc-0.02", "bsc-0.05", "bsc-0.1"],
    "Celular": ["cellular-20", "cellular-15", "cellular-10", "cellular-5", "cellular-0"],
    "Wi-Fi": ["wifi-25", "wifi-20", "wifi-15", "wifi-10", "wifi-5"],
    "IoT": ["iot-20", "iot-10", "iot-5", "iot-0", "iot-m5", "iot-m10"],
}
out["tolerance"] = {s: {k: ladder_tol(ladders, k, 1) for k in ("best_conv", "v1", "v2")} for s in [1]}
json.dump(out, open(HERE + "/comparison.json", "w"), indent=1)

for session in cfg["session_lengths"]:
    print(f"\n=== session {session}: success% / mean channel uses incl. state ===")
    print(f"{'condition':18s} {'best conventional':>30s} {'v1 semlink':>28s} {'v2 semcom':>20s}")
    for t in out["sessions"][session]:
        b, a, c = t["best_conv"], t["v1"], t["v2"]
        f = lambda x: f"{100*x['success']:6.1f}%/{x['cost']:9.0f}"
        print(f"{t['condition']:18s} {b['family']:>8s} {f(b):>21s} {f(a):>22s} {a['profile'][8:]:>6s} {f(c):>20s}")
print("\nstate bytes", out["state"])
print("silent", out["silent"])
print("tolerance", json.dumps(out["tolerance"], indent=1))
