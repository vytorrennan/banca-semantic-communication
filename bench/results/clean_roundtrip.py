import sys
sys.path.insert(0, '/home/developer/Projects/semantic/first')
sys.path.insert(0, '/home/developer/Projects/semantic/first/bench')
import numpy as np
from run_benchmark import Codebook, SemanticEncoder, SemanticDecoder, message_metrics
from corpus import all_domains

for name, train, test in all_domains():
    cb = Codebook().fit(train)
    enc = SemanticEncoder(cb)
    dec = SemanticDecoder(cb)
    ok = bad = 0
    fails = []
    for i, msg in enumerate(test):
        bits = enc.encode(msg).bits
        dm = dec.decode(bits, np.where(bits == 1, 8.0, -8.0), n_bits=len(bits))
        if dm is None:
            bad += 1
            fails.append((i, 'NONE', msg))
            continue
        m = message_metrics(msg, dm.obj, dm.quality, cb)
        if m['meaning'] >= 1.0:
            ok += 1
        else:
            bad += 1
            fails.append((i, repr(dm.obj)[:110], msg))
    print('%-14s test=%3d clean ok=%d/%d  (%.2f%%)' % (name, len(test), ok, len(test), ok / len(test) * 100), flush=True)
    for f in fails[:3]:
        print('   FAIL[%d] got=%s\n          want=%s' % f, flush=True)
