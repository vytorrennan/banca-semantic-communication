import sys, time
sys.path.insert(0, '/home/developer/Projects/semantic/first')
sys.path.insert(0, '/home/developer/Projects/semantic/first/bench')
import numpy as np
import run_benchmark as RB
from run_benchmark import (Codebook, SemanticEncoder, SemanticDecoder,
                           message_metrics, channel_factory, to_hard_llr,
                           sem_decode, baseline_encode, baseline_decode)
from semcom import fec
from corpus import iot_sensor
from semcom import rs

train, test = iot_sensor()
code = rs.ReedSolomon(191)
cb = Codebook().fit(train)
enc = SemanticEncoder(cb)
dec = SemanticDecoder(cb)

def sem_only(chan, snr, R):
    n = 120
    agg = dict(exact=0.0, meaning=0.0, field=0.0, rmse=0.0, conf=0.0)
    rng = np.random.default_rng(42)
    sigma2 = chan.esn0_db_to_noise_var(snr) if chan == "awgn" else None
    for msg in test[:n]:
        sem_bits = enc.encode(msg).bits
        fec_bits = fec.repeat(sem_bits, R)
        cr = channel_factory(chan, rng, snr).transmit(fec_bits)
        hb, llr = to_hard_llr(cr, sigma2)
        hb, llr = fec.soft_combine(hb, llr, len(sem_bits), R)
        dm = sem_decode(dec, hb, llr, len(sem_bits))
        if dm is None:
            m = dict(exact=0.0, meaning=0.0, field=0.0, rmse=0.0, conf=0.0)
        else:
            m = message_metrics(msg, dm.obj, dm.quality, cb)
        for k in agg:
            agg[k] += m[k]
    return {k: v / n for k, v in agg.items()}

def base_only(chan, snr):
    n = 120
    agg = dict(exact=0.0, meaning=0.0, field=0.0, rmse=0.0, conf=0.0)
    rng = np.random.default_rng(42)
    sigma2 = chan.esn0_db_to_noise_var(snr) if chan == "awgn" else None
    for msg in test[:n]:
        json_bytes = RB.json.dumps(msg, separators=(",", ":")).encode()
        base_bits = baseline_encode(json_bytes, code)
        cr = channel_factory(chan, rng, snr).transmit(base_bits)
        hb, llr = to_hard_llr(cr, sigma2)
        out = baseline_decode(hb, llr, code, len(json_bytes))
        if out is None:
            m = dict(exact=0.0, meaning=0.0, field=0.0, rmse=0.0, conf=0.0)
        else:
            try:
                obj = RB.json.loads(out.decode())
                m = message_metrics(msg, obj, {"message_conf": 1.0}, cb)
            except Exception:
                m = dict(exact=0.0, meaning=0.0, field=0.0, rmse=0.0, conf=0.0)
        for k in agg:
            agg[k] += m[k]
    return {k: v / n for k, v in agg.items()}

for chan, snr, Rs in [('bsc', 0.02, [4]), ('burst', 'burst', [3, 4]), ('erasure', 0.20, [3, 4])]:
    t0 = time.time()
    b = base_only(chan, snr)
    print('base %-5s %-5s meaning %.1f%% (%.0fs)' % (chan, snr, b['meaning'] * 100, time.time() - t0), flush=True)
    for R in Rs:
        t0 = time.time()
        a = sem_only(chan, snr, R)
        print('sem R=%d %-5s %-5s meaning %.1f%% (%.0fs)' % (R, chan, snr, a['meaning'] * 100, time.time() - t0), flush=True)
