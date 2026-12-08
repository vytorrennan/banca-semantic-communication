import sys
sys.path.insert(0, '/home/developer/Projects/semantic/first')
sys.path.insert(0, '/home/developer/Projects/semantic/first/bench')
from concurrent.futures import ProcessPoolExecutor
from run_benchmark import run_domain, fmt_row
from corpus import DOMAINS
from semcom import rs

def one(t):
    dname, R, mode = t
    train, test = DOMAINS[dname]()
    code = rs.ReedSolomon(191)
    agg, nt, ss, bs = run_domain(dname, train, test, code, 'bsc', 0.05, mode, R=R)
    return fmt_row(dname, 'bsc', 0.05, mode, agg, nt, ss, bs) + '  [R=%d]' % R

tasks = []
for d in ('app_health', 'market'):
    tasks.append((d, 6, 'natural')); tasks.append((d, 6, 'budget'))
for R in (6, 7, 8):
    tasks.append(('banking', R, 'natural'))
tasks.append(('banking', 7, 'budget'))
with ProcessPoolExecutor(max_workers=4) as ex:
    for row in ex.map(one, tasks):
        print(row, flush=True)
