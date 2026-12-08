import sys, json
sys.path.insert(0, '/home/developer/Projects/semantic/first')
sys.path.insert(0, '/home/developer/Projects/semantic/first/bench')
import numpy as np
import run_benchmark as RB
from corpus import iot_sensor
import semcom.channels as ch
from semcom import fec

train, test = iot_sensor()
cb = RB.Codebook().fit(train)
enc = RB.SemanticEncoder(cb)
dec = RB.SemanticDecoder(cb)
rng = np.random.default_rng(42)
snr = 0.0
sigma2 = ch.esn0_db_to_noise_var(snr)
R = 3

field_fail = {}
msg_fail = 0
tot = 0
ex = []
for i, msg in enumerate(test[:120]):
    sem_bits = enc.encode(msg).bits
    fec_bits = fec.repeat(sem_bits, R)
    cr = ch.AWGNChannel(snr, rng).transmit(fec_bits)
    hb, llr = RB.to_hard_llr(cr, sigma2)
    hb, llr = fec.soft_combine(hb, llr, len(sem_bits), R)
    dm = RB.sem_decode(dec, hb, llr, len(sem_bits))
    tot += 1
    if dm is None:
        msg_fail += 1
        continue
    m = RB.message_metrics(msg, dm.obj, dm.quality, cb)
    o_map = {p: (t, v) for p, t, v in RB.flatten(msg)}
    d_map = {p: (t, v) for p, t, v in RB.flatten(dm.obj)}
    if m["meaning"] < 1.0:
        msg_fail += 1
        fails = [p for p, (t, v) in o_map.items()
                 if p not in d_map or d_map[p][1] != v]
        for p in fails:
            field_fail[p] = field_fail.get(p, 0) + 1
        if len(ex) < 5:
            ex.append((msg, dm.obj, m["meaning"], dm.quality["alerts"]))
print("total", tot, "failed_msgs", msg_fail, "meaning", round(100*(tot-msg_fail)/tot,1) if tot else 0)
for p, c in sorted(field_fail.items(), key=lambda x: -x[1]):
    print("  field", p, c)
for o, d, mm, al in ex:
    print("--- meaning %.2f alerts %s" % (mm, al[:4]))
    print("  orig:", json.dumps(o, separators=(",", ":")))
    print("  dec :", json.dumps(d, separators=(",", ":"))[:200])
