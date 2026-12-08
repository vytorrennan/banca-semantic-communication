"""BER / BLER vs SNR benchmark for the four Tier-2 channel codecs.

LDPC(576,290) rate 0.50 | Polar(256,128+CRC) rate 0.50 | conv (2,1,7) rate 0.50 |
RS(255,191) rate 0.75, all over BPSK/AWGN with soft-decision decoders.  Reports
per-SNR bit error rate (BER, over decoded info bits), frame error rate (BLER)
and decoding throughput (info bits/sec), saved to comparisons/results/.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from semcom.channels import AWGNChannel
from semcom.rs import ReedSolomon, ReedSolomonError
from comparisons.ldpc import LDPCCodec
from comparisons.polar import PolarCodec
from comparisons.convcodes import conv_encode, soft_viterbi

OUT = os.path.join(os.path.dirname(__file__), "results")


def _llr(res, sigma2):
    return -2.0 * np.asarray(res.soft, np.float64) / sigma2


def run_ldpc(ld, rng, snr, max_trials, stop_err):
    ch = AWGNChannel(snr, rng)
    s2 = ch.sigma2
    n_bad = n_frames = n_bits = n_err = 0
    t0 = time.perf_counter()
    while n_frames < max_trials and n_bad < stop_err:
        info = rng.integers(0, 2, ld.k, np.int8)
        cw = ld.encode(info)
        llr = _llr(ch.transmit(cw), s2)
        out, _ = ld.decode(llr, max_iter=20)
        if not np.array_equal(ld.extract_info(out), info):
            n_bad += 1
        n_err += int(np.count_nonzero(ld.extract_info(out) != info))
        n_bits += ld.k
        n_frames += 1
    dt = time.perf_counter() - t0
    return n_bits, n_err, n_frames, n_bad, dt


def run_polar(pc, rng, snr, max_trials, stop_err):
    ch = AWGNChannel(snr, rng)
    s2 = ch.sigma2
    n_bad = n_frames = n_bits = n_err = 0
    t0 = time.perf_counter()
    while n_frames < max_trials and n_bad < stop_err:
        bits = rng.integers(0, 2, pc.payload, np.int8)
        cw = pc.encode_payload(bits)
        llr = _llr(ch.transmit(cw), s2)
        out = pc.decode_block(llr)
        if out is None or not np.array_equal(out, bits):
            n_bad += 1
            n_err += pc.payload          # failed frame ~ whole payload in error
        n_bits += pc.payload
        n_frames += 1
    dt = time.perf_counter() - t0
    return n_bits, n_err, n_frames, n_bad, dt


def run_conv(codec, rng, snr, max_trials, stop_err, L=1024):
    ch = AWGNChannel(snr, rng)
    s2 = ch.sigma2
    n_bad = n_frames = n_bits = n_err = 0
    t0 = time.perf_counter()
    while n_frames < max_trials and n_bad < stop_err:
        bits = rng.integers(0, 2, L, np.int8)
        cw = conv_encode(bits)
        res = ch.transmit(cw)
        out = np.asarray(soft_viterbi(np.asarray(res.soft, np.float64), L), np.int8)
        if not np.array_equal(out, bits):
            n_bad += 1
        n_err += int(np.count_nonzero(out != bits))
        n_bits += L
        n_frames += 1
    dt = time.perf_counter() - t0
    return n_bits, n_err, n_frames, n_bad, dt


def run_rs(rs, rng, snr, max_trials, stop_err, max_erasures=24):
    ch = AWGNChannel(snr, rng)
    s2 = ch.sigma2
    n_bad = n_frames = n_bits = n_err = 0
    t0 = time.perf_counter()
    while n_frames < max_trials and n_bad < stop_err:
        msg = rng.integers(0, 256, rs.k, np.uint8)
        cw = rs.encode(msg)
        res = ch.transmit(np.unpackbits(cw))
        llr = _llr(res, s2)
        hard = (res.soft < 0).astype(np.uint8)
        sym_llr = np.abs(llr).reshape(-1, 8).mean(axis=1)
        try:
            m, _ = rs.decode_soft(np.packbits(hard), sym_llr, max_erasures=max_erasures)
        except ReedSolomonError:
            n_bad += 1
            n_err += rs.k              # failed frame ~ whole message in error
        else:
            if not np.array_equal(m, msg):
                n_bad += 1
                n_err += int(np.count_nonzero(m != msg))
        n_bits += 8 * rs.k
        n_frames += 1
    dt = time.perf_counter() - t0
    return n_bits, n_err, n_frames, n_bad, dt


def main():
    os.makedirs(OUT, exist_ok=True)
    snrs = [round(0.25 * i, 2) for i in range(0, 29)]   # 0.0 .. 7.0 dB
    plan = [
        ("ldpc", run_ldpc, LDPCCodec(), snrs, 200, 40, {}),
        ("polar", run_polar, PolarCodec(), snrs, 120, 30, {}),
        ("conv", run_conv, None, snrs, 150, 40, {"L": 1024}),
        ("rs", run_rs, ReedSolomon(191), snrs, 150, 30, {"max_erasures": 24}),
    ]
    all_rows = []
    for name, fn, codec, grid, max_trials, stop_err, kw in plan:
        rows = []
        for snr in grid:
            rng = np.random.default_rng(abs(hash((name, snr))) % (2 ** 32))
            n_bits, n_err, n_frames, n_bad, dt = fn(codec, rng, snr, max_trials,
                                                    stop_err, **kw)
            ber = n_err / n_bits if n_bits else float("nan")
            bler = n_bad / n_frames if n_frames else float("nan")
            thr = n_bits / dt if dt > 0 else 0.0
            rows.append({"snr_db": snr, "ber": ber, "bler": bler,
                         "throughput_bps": thr, "frames": n_frames})
            print(f"{name:<6} {snr:4.2f} dB  BER {ber:.2e}  BLER {bler:.2e}  "
                  f"{n_bits/dt/1e3:8.1f} kbit/s  ({n_frames} frm)", flush=True)
        with open(os.path.join(OUT, f"{name}.json"), "w") as f:
            json.dump(rows, f, indent=2)
        all_rows.append({"codec": name, "rows": rows})
    with open(os.path.join(OUT, "all.json"), "w") as f:
        json.dump(all_rows, f, indent=2)
    print("\nSaved comparisons/results/{ldpc,polar,conv,rs}.json and all.json")


if __name__ == "__main__":
    main()
