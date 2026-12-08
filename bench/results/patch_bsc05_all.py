import sys
sys.path.insert(0, '/home/developer/Projects/semantic/first')
sys.path.insert(0, '/home/developer/Projects/semantic/first/bench')
from concurrent.futures import ProcessPoolExecutor
from run_benchmark import run_domain, fmt_row, rep_for
from corpus import all_domains
from semcom import rs

def one(t):
    dname, mode = t
    from corpus import DOMAINS
    train, test = DOMAINS[dname]()
    code = rs.ReedSolomon(191)
    agg, nt, ss, bs = run_domain(dname, train, test, code, 'bsc', 0.05, mode, R=rep_for('bsc', 0.05))
    return fmt_row(dname, 'bsc', 0.05, mode, agg, nt, ss, bs)

tasks = [(d, m) for d, _, _ in all_domains() for m in ('natural', 'budget')]
with ProcessPoolExecutor(max_workers=4) as ex:
    for row in ex.map(one, tasks):
        print(row, flush=True)
