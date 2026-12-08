import sys, time
sys.path.insert(0, '/home/developer/Projects/semantic/first')
sys.path.insert(0, '/home/developer/Projects/semantic/first/bench')
import run_benchmark as RB
from corpus import iot_sensor

train, test = iot_sensor()
code = RB.rs.ReedSolomon(191)
scen = [('awgn',0.0),('awgn',2.0),('awgn',4.0),('awgn',6.0),
        ('bsc',0.005),('bsc',0.01),('burst','burst'),('erasure',0.10)]
for R in (1, 2, 3, 4):
    out = []
    for chan, snr in scen:
        t0 = time.time()
        a, n, s, b = RB.run_domain('iot_sensor', train, test, code, chan, snr, 'natural', n_msg=80, R=R)
        bs, bb = a['sem']['meaning']/n*100, a['base']['meaning']/n*100
        out.append(f"{chan} {str(snr):<6} sem {bs:5.1f}% base {bb:5.1f}%")
    print(f"--- R={R}  syms {s} (ratio {b/s:.1f}x) ---")
    for line in out:
        print("   ", line, flush=True)
