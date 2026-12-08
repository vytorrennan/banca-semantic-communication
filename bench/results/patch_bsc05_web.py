import os, sys
sys.path.insert(0, '/home/developer/Projects/semantic/first')
sys.path.insert(0, '/home/developer/Projects/semantic/first/bench')
from run_benchmark import run_domain, fmt_row
from corpus import DOMAINS
from semcom import rs

train, test = DOMAINS['web_analytics']()
code = rs.ReedSolomon(191)
for mode in ('natural', 'budget'):
    agg, nt, ss, bs = run_domain('web_analytics', train, test, code, 'bsc', 0.05, mode, R=6)
    print(fmt_row('web_analytics', 'bsc', 0.05, mode, agg, nt, ss, bs), flush=True)
