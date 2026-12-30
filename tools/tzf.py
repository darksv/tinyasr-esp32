"""Parse a .tzf model: config, tensor sizes. Usage: tzf.py model.tzf"""
import struct, sys, collections, json
b = open(sys.argv[1], 'rb').read(); p = 0
def rd(f):
    global p
    v = struct.unpack_from('<' + f, b, p); p += struct.calcsize('<' + f); return v[0]
def s():
    global p
    n = rd('H'); v = b[p:p+n].decode(); p += n; return v
def al():
    global p
    p = (p + 3) & ~3
magic = b[:4]; p = 4
cfg = {}
for _ in range(rd('I')):
    k = s(); cfg[k] = rd('i')
text = {}
for _ in range(rd('I')):
    k = s(); text[k] = s()
T = {}
for _ in range(rd('I')):
    k = s(); integer = rd('B') == 1; nd = rd('B'); d = [rd('I') for _ in range(nd)]
    n = 1
    for x in d: n *= x
    if not integer:
        al(); T[k] = (d, 'f32', 0, 4*n); p += 4*n; continue
    bits, group, st = rd('B'), rd('I'), rd('B'); al()
    row = -(-(n//d[0])//group)*group; tot = d[0]*row
    raw = tot if bits == 8 else (tot+1)//2
    p += raw; al(); sc = tot//group*(2 if st == 1 else 4); p += sc
    T[k] = (d, f'i{bits}', group, raw+sc)
npieces = rd('I')
print(magic, 'end of tensors at', p, 'pieces', npieces)
print(json.dumps(cfg)); print({k: v for k, v in text.items() if len(v) < 60})
tot = collections.Counter(); par = collections.Counter()
for k, (d, t, g, sz) in T.items():
    n = 1
    for x in d: n *= x
    tot[t] += sz; par[t] += n
print('bytes', dict(tot), 'params', dict(par))
grp = collections.OrderedDict()
for k, (d, t, g, sz) in T.items():
    import re
    kk = re.sub(r'layers\.\d+', 'layers.N', k)
    e = grp.setdefault((kk, str(d), t, g), [0, 0]); e[0] += 1; e[1] += sz
for (k, d, t, g), (c, sz) in grp.items():
    if sz > 3000: print(f'{c:3}x {sz:9} {t:4} g{g:<5} {d:22} {k}')
