import sys
sys.path.insert(0, '/home/developer/Projects/semantic/first')
sys.path.insert(0, '/home/developer/Projects/semantic/first/bench')
from run_benchmark import Codebook, SemanticEncoder
from semcom.codec import BitReader, flatten, crc4, crc8, T_NUM, T_STR, T_BOOL, T_NULL, Q_FINE, Q_COARSE, INT_BITS
from corpus import fleet

train, test = fleet()
cb = Codebook().fit(train)
enc = SemanticEncoder(cb)
msg = test[0]
bits = enc.encode(msg).bits

def to_i(bits):
    v = 0
    for b in bits:
        v = (v << 1) | (1 if b else 0)
    return v

r = BitReader(list(bits), None)
r.read(4); r.read(6)
recs = flatten(msg)
for (path, typ, value) in recs:
    start = r.pos
    cw = cb.field_cw_for(path)
    if cw is None:
        r.read(cb.K_FIELD)
        lb, _ = r.read(6)
        plen = to_i(lb)
        r.read(8 * plen)
    else:
        r.read(cb.K_FIELD)
    r.read(2)
    prior = cb.prior_for(path)
    if typ == T_NUM:
        ib, _ = r.read(1)
        if ib[0]:
            f, _ = r.read(1)
            if f[0]:
                nb = max(1, cb.n_int_bits(prior))
                r.read(nb)
                r.read(4)
            else:
                r.read(1)   # sign
                lb, _ = r.read(5)
                nb = to_i(lb)
                r.read(nb)
                r.read(4)
        else:
            r.read(Q_FINE); r.read(4)
            r.read(Q_COARSE); r.read(4)
    elif typ == T_STR:
        kb, _ = r.read(1)
        if kb[0]:
            r.read(cb.K_STR)
            r.read(4)
        else:
            lb, _ = r.read(6)
            slen = to_i(lb)
            r.read(8 * slen)
            r.read(8)   # content crc
            r.read(4)
    elif typ == T_BOOL:
        r.read(1)
        r.read(4)
    else:
        r.read(4)
    print('%-18s pos %d->%d (%3d bits)  val=%r' % (path, start, r.pos, r.pos - start, value))
