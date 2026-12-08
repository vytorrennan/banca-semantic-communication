import sys, time
sys.path.insert(0, '/home/developer/Projects/semantic/first')
sys.path.insert(0, '/home/developer/Projects/semantic/first/bench')
import run_benchmark as RB
from corpus import iot_sensor

train, test = iot_sensor()
code = RB.rs.ReedSolomon(191)
scen = [('awgn',0.0),('awgn',2.0),('awgn',4.0),('awgn',6.0),
        ('bsc',0.005),('bsc',0.01),('burst','burst'),('erasure',0.10)]
base_mean = {}
for chan, snr in scen:
    t0 = time.time()
    a, n, s, b = RB.run_domain('iot_sensor', train, test, code, chan, snr, 'natural', n_msg=30, R=1)
    base_mean[(chan, snr)] = a['base']['meaning']/n*100
    print(f"base {chan} {snr}: {base_mean[(chan,snr)]:.1f}%  ({time.time()-t0:.0f}s)", flush=True)
print("=== semantic sweep ===")
for R in (1, 2, 3, 4):
    line = []
    for chan, snr in scen:
        a, n, s, b = RB.run_domain('iot_sensor', train, test, code, chan, snr, 'natural', n_msg=80, R=R)
        bs = a['sem']['meaning']/n*100
        bb = base_mean[(chan, snr)]
        line.append(f"{chan} {str(snr):<6} {bs:5.1f} vs {bb:5.1f}")
    print(f"R={R}: " + " | ".join(line), flush=True)
