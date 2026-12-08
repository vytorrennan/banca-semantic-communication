import sys
sys.path.insert(0, '/home/developer/Projects/semantic/first')
sys.path.insert(0, '/home/developer/Projects/semantic/first/bench')
import numpy as np
from semcom import fec
from semcom import channels as ch
from run_benchmark import (Codebook, SemanticEncoder, SemanticDecoder, message_metrics,
                           channel_factory, to_hard_llr, sem_decode)
from corpus import all_domains

def sem_only(train, test, enc, dec, chan_name, snr, R, n=120):
    agg = dict(exact=0.0, meaning=0.0, field=0.0, rmse=0.0, conf=0.0)
    rng = np.random.default_rng(42)
    sigma2 = ch.esn0_db_to_noise_var(snr) if chan_name == "awgn" else None
    for msg in test[:n]:
        sem_bits = enc.encode(msg).bits
        fec_bits = fec.repeat(sem_bits, R)
        cr = channel_factory(chan_name, rng, snr).transmit(fec_bits)
        hb, llr = to_hard_llr(cr, sigma2)
        hb, llr = fec.soft_combine(hb, llr, len(sem_bits), R)
        dm = sem_decode(dec, hb, llr, len(sem_bits))
        m = message_metrics(msg, dm.obj, dm.quality, dec.cb) if dm else \
            dict(exact=0.0, meaning=0.0, field=0.0, rmse=0.0, conf=0.0)
        for k in agg:
            agg[k] += m[k]
    return agg['meaning'] / n * 100

chans = [('awgn', 2), ('awgn', 4), ('awgn', 6), ('awgn', 8),
         ('bsc', 0.001), ('bsc', 0.005), ('bsc', 0.01), ('bsc', 0.02), ('bsc', 0.05),
         ('burst', 'burst'), ('erasure', 0.05), ('erasure', 0.1), ('erasure', 0.2)]
print('%-13s' % 'domain', *['%-11s' % ('%s%s' % (c, s)) for c, s in chans])
for name, train, test in all_domains():
    cb = Codebook().fit(train)
    enc = SemanticEncoder(cb); dec = SemanticDecoder(cb)
    vals = []
    for c, s in chans:
        vals.append(sem_only(train, test, enc, dec, c, s, 3))
    print('%-13s' % name, *['%-11.1f' % v for v in vals], flush=True)
