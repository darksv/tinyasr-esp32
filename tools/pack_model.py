"""Packs a tinyasr .tzf (Zipformer2) into the flash image read by src/encoder.c.

Usage: pack_model.py model.tzf out.bin [calib.f32] [lang=pl]

- Encoder matrices: int4 in panels of 16 outputs (step-major, as the PIE kernel reads them), each tensor with its own
  Huffman code of up to 6 bits, in two streams (one per core). One scale per output plus an int8 factor per group of 64.
- Front end and decoder: int8. Output rows and embeddings: only the tokens the language may write.
OUT.crc holds the CRC-32 of every matrix's codes, for the check in host/.
"""
import struct, sys, zlib
import numpy as np

SRC, OUT = sys.argv[1], sys.argv[2]
CALIB = next((a for a in sys.argv[3:] if '=' not in a), None)
LANG = next((a[5:] for a in sys.argv[3:] if a.startswith('lang=')), 'pl')


def read_tzf(path):
    b = open(path, 'rb').read(); p = 4
    assert b[:4] in (b'TZF3', b'TZF4', b'TZF5', b'TZF6'), b[:4]
    def rd(f):
        nonlocal p
        v = struct.unpack_from('<'+f, b, p)[0]; p += struct.calcsize('<'+f); return v
    def st():
        nonlocal p
        n = rd('H'); v = b[p:p+n].decode(); p += n; return v
    cfg = {}; text = {}; T = {}
    for _ in range(rd('I')):
        k = st(); cfg[k] = rd('i')
    for _ in range(rd('I')):
        k = st(); text[k] = st()
    for _ in range(rd('I')):
        k = st(); integer = rd('B') == 1; d = [rd('I') for _ in range(rd('B'))]; n = int(np.prod(d)) if d else 1
        if not integer:
            p = (p+3) & ~3; T[k] = (d, np.frombuffer(b, '<f4', n, p), None, 0); p += 4*n; continue
        bits, g, half = rd('B'), rd('I'), rd('B'); p = (p+3) & ~3
        row = -(-(n//d[0])//g)*g; tot = d[0]*row; raw = tot if bits == 8 else (tot+1)//2
        c = np.frombuffer(b, np.uint8, raw, p); p = (p+raw+3) & ~3
        if bits == 8: q = c.view(np.int8).reshape(d[0], row)
        else: q = (np.stack([c & 15, c >> 4], 1).reshape(-1).astype(np.int8)-8).reshape(d[0], row)
        ns = tot//g; s = np.frombuffer(b, '<f2' if half == 1 else '<f4', ns, p).astype(np.float32).reshape(d[0], -1); p += ns*(2 if half == 1 else 4)
        T[k] = (d, q, s, bits)
    return cfg, text, T, [st() for _ in range(rd('I'))]


def lengths(cnt, L=6):
    """Package-merge: code lengths of at most L bits for 16 symbols."""
    base = sorted((int(c), (i,)) for i, c in enumerate(cnt)); cur = list(base)
    for _ in range(L-1):
        cur = sorted(base+[(cur[i][0]+cur[i+1][0], cur[i][1]+cur[i+1][1]) for i in range(0, len(cur)-1, 2)])
    n = [0]*16
    for _, s in cur[:30]:
        for i in s: n[i] += 1
    return n


def codes(l):
    """Canonical codes, first bit lowest."""
    code = [0]*16; c = 0
    for ln in range(1, 7):
        for i in range(16):
            if l[i] == ln: code[i] = int(format(c, f'0{ln}b')[::-1], 2); c += 1
        c <<= 1
    return code


def stream(sym, l, code):
    l = np.array(l)[sym]; c = np.array(code)[sym]; pos = np.concatenate([[0], np.cumsum(l)]); bits = np.zeros(int(pos[-1]), np.uint8)
    for b in range(6):
        m = l > b; bits[pos[:-1][m]+b] = (c[m] >> b) & 1
    r = np.packbits(bits, bitorder='little').tobytes()
    return r+bytes(-len(r) % 4+12)


def decode(buf, n, l, code):
    """Slow reference decoder (for the check)."""
    lut = {(l[i], code[i]): i for i in range(16)}; bits = np.unpackbits(np.frombuffer(buf, np.uint8), bitorder='little').tolist(); p = 0; out = []
    for _ in range(n):
        v = 0
        for b in range(6):
            v |= bits[p] << b; p += 1
            if (b+1, v) in lut: out.append(lut[(b+1, v)]); break
        else: raise ValueError('bad code')
    return np.array(out)


def fnv(s):
    h = 2166136261
    for c in s.encode(): h = ((h ^ c)*16777619) & 0xffffffff
    return h


F, LIN4, RAW4, LIN8, ROW8, BYTES = range(6)
entries, blob = [], bytearray(); sizes = {}
def put(b, align=8):
    blob.extend(bytes(-len(blob) % align)); o = len(blob); blob.extend(b); return o
def entry(name, kind, n, k, off, off2=0, fo=0, so=0, bo=0):
    entries.append((fnv(name), kind, n, k, off, off2, fo, so, bo))
def half(a): return np.asarray(a, np.float32).astype('<f2').tobytes()
def pad(a, r, c): return np.pad(a, ((0, -a.shape[0] % r), (0, -a.shape[1] % c)))
def panels(q): return q.reshape(-1, 16, q.shape[1]).transpose(0, 2, 1)  # panel x step x lane
worst = 0.0; crcs = {}

def floats(name, a, exact=False):
    a = np.asarray(a, np.float32).reshape(-1); s = len(blob)
    entry(name, F, len(a), 4 if exact else 2, put(a.astype('<f4').tobytes() if exact else half(a)))
    sizes['floats'] = sizes.get('floats', 0)+len(blob)-s

def lin4(name, q, sc, bias, split, order=None):
    """q: n x k codes (k a multiple of 64), sc: n x k / 64."""
    global worst
    s0 = len(blob); q, sc = pad(q, 16, 64), pad(sc, 16, 1); n, k = q.shape; assert sc.shape == (n, k//64)
    smax = np.maximum(np.abs(sc).max(1), 1e-12); assert (sc >= 0).all()
    f = np.rint(127*sc/smax[:, None]).astype(np.int8); out = smax*128/(127*16)
    w8 = ((q.astype(np.int32)*16)*np.repeat(f, 64, 1)) >> 7
    worst = max(worst, float((np.abs(w8*out[:, None]-q*np.repeat(sc, 64, 1)).max(1)/smax).max()))
    # the panels in the order in which the two cores need them
    first, second = order(n//16) if order else (list(range(n//32)), list(range(n//32, n//16))); assert sorted(first+second) == list(range(n//16))
    sym = (panels(q)[first+second]+8).reshape(-1).astype(np.uint8); l = lengths(np.bincount(sym, minlength=16)); code = codes(l)
    cut = len(first)*16*k if split else 0; a, b = stream(sym[:cut], l, code) if cut else b'', stream(sym[cut:], l, code)
    m = min(2000, len(sym[:cut] if cut else sym)); assert (decode(a if cut else b, m, l, code) == sym[:m]).all()
    crcs[fnv(name)] = zlib.crc32((sym[::2] | sym[1::2] << 4).tobytes())
    off = put(bytes(l[i] | l[i+1] << 4 for i in range(0, 16, 2))+a); off2 = put(b, 4)
    fo = put(f.reshape(-1, 16, k//64).transpose(0, 2, 1).tobytes(), 16)
    so = put(half(out)); bo = put(half(np.pad(bias, (0, n-len(bias))))) if bias is not None else 0
    entry(name, LIN4 | len(first) << 8 if split else RAW4, n, k, off, off2, fo, so, bo); sizes['int4'] = sizes.get('int4', 0)+len(blob)-s0

def raw4(name, q, sc):
    """Codes in their own order (rows of groups of 64), one f16 scale per group; read as floats."""
    s0 = len(blob); sym = (q+8).reshape(-1).astype(np.uint8); l = lengths(np.bincount(sym, minlength=16)); c = codes(l)
    off = put(bytes(l[i] | l[i+1] << 4 for i in range(0, 16, 2))+stream(sym, l, c)); so = put(half(sc))
    entry(name, RAW4, q.shape[0], q.shape[1], off, 0, 0, so); sizes['int4 conv'] = sizes.get('int4 conv', 0)+len(blob)-s0

def lin8(name, q, sc, bias):
    s0 = len(blob); q = pad(q, 16, 32); n, k = q.shape; sc = np.pad(sc, (0, n-len(sc)))
    entry(name, LIN8, n, k, put(panels(q).tobytes(), 16), 0, 0, put(half(sc)), put(half(np.pad(bias, (0, n-len(bias))))) if bias is not None else 0)
    sizes['int8 front end'] = sizes.get('int8 front end', 0)+len(blob)-s0


# matrices of the decoder read again for every token: the time goes on reading them
INT4 = next((a[5:].split(',') for a in sys.argv[3:] if a.startswith('int4=')), ['dec.hh', 'dec.proj', 'dec.dec', 'dec.out'])
def ORDER(name, h):
    """The panels each core reads, in its order (the loops of keys_job, nonlin_job and gate_job in encoder.c)."""
    half = lambda n, c: range(c*n//2, (c+1)*n//2)
    if name == 'att': return lambda n: [[(key*h+hh)*2+i for hh in half(h, c) for key in (0, 1) for i in (0, 1)]+[h*4+p for p in half(h//4, c)] for c in (0, 1)]
    if name == 'nla': return lambda n: [[p+i*(n//3) for p in half(n//3, c) for i in (0, 1, 2)] for c in (0, 1)]
    if name in ('cv1a', 'cv2a'): return lambda n: [[p+i*(n//2) for p in half(n//2, c) for i in (0, 1)] for c in (0, 1)]
cfg, text, T, pieces = read_tzf(SRC)
NL = [v for k, v in sorted(cfg.items()) if k.startswith('num_encoder_layers.')]; C = lambda k: [cfg[f'{k}.{s}'] for s in range(cfg['n_stacks'])]
used = set()
def take(k): used.add(k); return T[k]
bias = lambda k: take(k+'.bias')[1]
floats('config', [cfg['n_stacks']]+sum(([d, n, s, h, kk] for d, n, s, h, kk in zip(C('encoder_dim'), C('num_encoder_layers'), C('downsampling_factor'), C('num_heads'), C('cnn_module_kernel'))), []), True)
assert set(C('query_head_dim')) == {32} and set(C('pos_head_dim')) == {4} and set(C('value_head_dim')) == {12} and cfg['pos_dim'] == 48
if CALIB: floats('calib', np.fromfile(CALIB, '<f4'), True)

def perlin(name, k, perm=None):
    d, q, s, bits = take(k+'.weight'); q = q[:, :int(np.prod(d[1:]))]; assert bits == 8 and s.shape[1] == 1, k
    lin8(name, q if perm is None else q[:, perm], s[:, 0], bias(k))
for i, (c, cin) in enumerate(((0, 1), (4, 8), (7, 32))):
    perlin(f'c{i}', f'encoder_embed.conv.{c}', [(p % cin)*9+p//cin for p in range(9*cin)])
perlin('pw1', 'encoder_embed.convnext.pointwise_conv1'); perlin('pw2', 'encoder_embed.convnext.pointwise_conv2')
perlin('dw', 'encoder_embed.convnext.depthwise_conv'); perlin('emb', 'encoder_embed.out', [(p % 128)*19+p//128 for p in range(2432)])
floats('emb.norm', bias('encoder_embed.out_norm')); floats('emb.scale', np.exp(take('encoder_embed.out_norm.log_scale')[1]), True)
def table(k, row, n):
    d, q, s, bits = take(k); return (q*np.repeat(s, q.shape[1]//s.shape[1], 1))[row, :n]
li = next(i for i in range(cfg['n_langs']) if text[f'lang.{i}'] == LANG)
floats('lang', table('lang_embed.weight', li, cfg['encoder_dim.0']), True)
softmax = lambda b: np.exp(b-b.max())/np.exp(b-b.max()).sum()
floats('down', softmax(take('encoder.downsample_output.bias')[1]), True)
for s in range(cfg['n_stacks']):
    d, h, kk, ds = (cfg[f'{x}.{s}'] for x in ('encoder_dim', 'num_heads', 'cnn_module_kernel', 'downsampling_factor'))
    base = f'encoder.encoders.{s}'+('' if ds == 1 else '.encoder')
    if ds > 1:
        floats(f'{s}.down', softmax(take(f'encoder.encoders.{s}.downsample.bias')[1]), True); floats(f'{s}.comb', take(f'encoder.encoders.{s}.out_combiner.bypass_scale')[1])
    for l in range(cfg[f'num_encoder_layers.{s}']):
        p, o = f'{base}.layers.{l}', f'{s}.{l}'
        def lin(name, k, b=True, rows=None, cols=None):
            _, q, sc, bits = take(f'{p}.{k}.weight'); assert bits == 4; B = bias(f'{p}.{k}') if b else None
            if rows is not None:  # heads of 12 values: each in its own panel of 16
                n = max(rows)+1+(-(max(rows)+1) % 16); q2, s2, b2 = np.zeros((n, q.shape[1]), np.int8), np.zeros((n, sc.shape[1]), np.float32), np.zeros(n, np.float32)
                q2[rows], s2[rows], b2[rows] = q, sc, B; q, sc, B = q2, s2, b2
            if cols is not None:
                n = max(cols)+1; n += -n % 64; q2 = np.zeros((q.shape[0], n), np.int8); s2 = np.zeros((q.shape[0], n//64), np.float32)
                nc = len(cols); x = q[:, :nc]*np.repeat(sc, 64, 1)[:, :nc]
                # the groups move with the columns: codes stay exact when one group covers a new one, else rescaled
                for g in range(n//64):
                    src = [i for i, c in enumerate(cols) if c//64 == g]; gs = sorted({i//64 for i in src})
                    if len(gs) == 1: q2[:, [cols[i] for i in src]] = q[:, src]; s2[:, g] = sc[:, gs[0]]
                    else:
                        m = sc[:, gs].max(1); s2[:, g] = m; q2[:, [cols[i] for i in src]] = np.clip(np.rint(x[:, src]/np.maximum(m, 1e-12)[:, None]), -8, 7)
                q, sc = q2, s2
            lin4(f'{o}.{name}', q, sc, B, True, ORDER(name, h))
        heads = [i//12*16+i % 12 for i in range(12*h)]
        lin('att', 'self_attn_weights.in_proj'); lin('pos', 'self_attn_weights.linear_pos', False)
        for i in (1, 2, 3): lin(f'ff{i}a', f'feed_forward{i}.in_proj'); lin(f'ff{i}b', f'feed_forward{i}.out_proj')
        for i in (1, 2): lin(f'sa{i}a', f'self_attn{i}.in_proj', rows=heads); lin(f'sa{i}b', f'self_attn{i}.out_proj', cols=heads)
        lin('nla', 'nonlin_attention.in_proj'); lin('nlb', 'nonlin_attention.out_proj')
        for i in (1, 2):
            c = f'conv_module{i}'; lin(f'cv{i}a', c+'.in_proj'); lin(f'cv{i}b', c+'.out_proj')
            for n, k in (('causal', 'causal_conv.weight'), ('chunk', 'chunkwise_conv.weight'), ('edge', 'chunkwise_conv_scale')):
                _, q, sc, _b = take(f'{p}.{c}.depthwise_conv.{k}'); raw4(f'{o}.cv{i}.{n}', q, sc)
            for n in ('causal', 'chunk'): floats(f'{o}.cv{i}.{n}.b', bias(f'{p}.{c}.depthwise_conv.{n}'+('_conv' if n == 'causal' else 'wise_conv')))
        floats(f'{o}.norm', bias(f'{p}.norm')); floats(f'{o}.scale', np.exp(take(f'{p}.norm.log_scale')[1]), True)
        floats(f'{o}.byp', take(f'{p}.bypass.bypass_scale')[1]); floats(f'{o}.mid', take(f'{p}.bypass_mid.bypass_scale')[1]); used.add(f'{p}.bypass_scale')

# ---- decoder and joiner: int8 rows as in the file, the vocabulary cut to the language (as Model::from_tensors does)
enc_end = len(blob); shared, size = cfg['shared'], cfg['lang_size']; own = set(text[f'lang.{li}.own'])
theirs = {c for i in range(cfg['n_langs']) for c in text[f'lang.{i}.own']}-own
ids = list(range(shared+size))+(list(range(shared+li*size, shared+(li+1)*size)) if li else [])
ids = [i for i in ids if not theirs & set(pieces[i])]
def rows8(name, k, b=None, rows=None):
    d, q, s, bits = take(k); q = q[:, :d[1]]; s = s[:, 0]; assert bits == 8
    if rows: q, s = q[rows], s[rows]
    if name in INT4:  # each group of 64 with the scale of the least error
        x = pad((q*s[:, None]).astype(np.float32), 1, 64).reshape(len(q), -1, 64); top = np.maximum(abs(x).max(2, keepdims=True), 1e-9)
        best = None
        for r in np.linspace(.5, 1, 21):
            g = top*r/7.5; c = np.clip(np.rint(x/g), -8, 7); e = ((c*g-x)**2).sum(2, keepdims=True)
            if best is None: best = e, g, c
            else: m = e < best[0]; best = np.where(m, e, best[0]), np.where(m, g, best[1]), np.where(m, c, best[2])
        lin4(name, best[2].reshape(len(q), -1).astype(np.int8), best[1][:, :, 0], np.zeros(len(q), np.float32) if b is None else b, True)
        print(name, f'int4 error {10*np.log10((x**2).sum()/best[0].sum()):.1f} dB below'); return
    lin8(name, q, s, b)
rows8('dec.enc', 'joiner.encoder_proj.weight', bias('joiner.encoder_proj')); rows8('dec.dec', 'joiner.decoder_proj.weight', bias('joiner.decoder_proj'))
rows8('dec.out', 'joiner.output_linear.weight', bias('joiner.output_linear')[ids], ids); rows8('dec.dur', 'joiner.duration_linear.weight', bias('joiner.duration_linear'))
rows8('dec.hh', 'decoder.lstm.weight_hh_l0')
rows8('dec.proj', 'decoder.lstm_proj.weight'); floats('dec.gate', take('decoder.lstm_gate_m.g')[1], True)
_, q, s, _ = take('decoder.conv.weight'); floats('dec.conv', q[:, :8]*s); floats('dec.lang', table('lang_dec.weight', li, 512))
_, q, s, _ = take('decoder.embedding.weight'); entry('dec.emb', ROW8, len(ids), 512, put(q[ids].tobytes(), 16), 0, 0, put(half(s[ids])))
# the LSTM's input matrix times every token's embedding: a row to read instead of a matrix
_, qi, si, _ = take('decoder.lstm.weight_ih_l0'); x = (q[ids].astype(np.float32)*s[ids]) @ (qi.astype(np.float32)*si).T
sx = np.maximum(abs(x).max(1, keepdims=True), 1e-9)/127; entry('dec.in', ROW8, len(ids), x.shape[1], put(np.rint(x/sx).astype(np.int8).tobytes(), 16), 0, 0, put(half(sx)))
floats('dec.in.b', take('decoder.lstm.bias_ih_l0')[1]+take('decoder.lstm.bias_hh_l0')[1])
left = [k for k in T if k not in used]; assert not [k for k in left if not k.startswith(('encoder', 'lang_embed'))], left
t = b''.join(bytes([len(pieces[i].encode())])+pieces[i].encode() for i in ids); entry('pieces', BYTES, len(ids), 1, put(t))
sizes['decoder'] = len(blob)-enc_end

# ---- Silero VAD (16 kHz): the STFT is an FFT here, the rest int8
def onnx_tensors(b):
    out = {}
    def fields(b):
        p = 0
        def var():
            nonlocal p
            v = s = 0
            while True:
                c = b[p]; p += 1; v |= (c & 127) << s; s += 7
                if c < 128: return v
        while p < len(b):
            t = var(); f, w = t >> 3, t & 7
            if w == 0: yield f, var()
            elif w == 2: n = var(); yield f, b[p:p+n]; p += n
            else: n = {1: 8, 5: 4}[w]; yield f, b[p:p+n]; p += n
    def tensor(b, name=''):
        raw = b''; kind = 0
        for f, v in fields(b):
            if f == 2: kind = v
            elif f == 8: name = v.decode()
            elif f in (4, 9): raw += v
        if kind == 1: out[name] = np.frombuffer(raw, '<f4')
    def graph(b):
        for f, v in fields(b):
            if f == 5: tensor(v)
            elif f == 1:
                name = ''; at = []
                for g, w in fields(v):
                    if g == 2: name = w.decode()
                    elif g == 5: at.append(w)
                for a in at:
                    for g, w in fields(a):
                        if g == 5: tensor(w, name)
                        elif g == 6: graph(w)
    for f, v in fields(b):
        if f == 7: graph(v)
    return out
import os
V = onnx_tensors(open(os.path.join(os.path.dirname(SRC) or '.', 'silero_vad.onnx'), 'rb').read()); start = len(blob)
pre = next(k for k in V if k.endswith('stft.forward_basis_buffer') and len(V[k]) == 258*256)[:-len('stft.forward_basis_buffer')]
v = lambda k, *d: V[pre+k].reshape(d)
basis = v('stft.forward_basis_buffer', 258, 256); w = basis[0]; ph = 2*np.pi*np.outer(np.arange(129), np.arange(256))/256
assert abs(basis[:129]-w*np.cos(ph)).max() < 1e-4 and abs(abs(basis[129:])-abs(w*np.sin(ph))).max() < 1e-4
floats('vad.win', w, True)
def vlin(name, a, b=None):
    s = np.maximum(abs(a).max(1), 1e-9)/127; lin8(name, np.rint(a/s[:, None]).astype(np.int8), s, b)
for i, (ci, co) in enumerate(((129, 128), (128, 64), (64, 64), (64, 128))):  # inputs in the order [tap][channel]
    vlin(f'vad.c{i}', v(f'encoder.{i}.reparam_conv.weight', co, ci, 3).transpose(0, 2, 1).reshape(co, -1), v(f'encoder.{i}.reparam_conv.bias', co))
vlin('vad.ih', v('decoder.rnn.weight_ih', 512, 128), v('decoder.rnn.bias_ih', 512)+v('decoder.rnn.bias_hh', 512)); vlin('vad.hh', v('decoder.rnn.weight_hh', 512, 128))
floats('vad.out', np.append(v('decoder.decoder.2.weight', 128), v('decoder.decoder.2.bias', 1)), True); sizes['VAD'] = len(blob)-start

missing = [k for k in T if k not in used and k.startswith('encoder')]; assert not missing, missing[:5]
assert len({e[0] for e in entries}) == len(entries)
head = 16+36*len(entries); head += -head % 16
rows = b''.join(struct.pack('<9I', h, kind, n, k, o+head, o2+head if o2 else 0, fo+head if fo else 0, so+head if so else 0, bo+head if bo else 0) for h, kind, n, k, o, o2, fo, so, bo in entries)
data = struct.pack('<4sIII', b'TZE1', len(entries), head+len(blob), 0)+rows; data += bytes(head-len(data))
open(OUT, 'wb').write(data+blob)
open(OUT+'.crc', 'wb').write(b''.join(struct.pack('<II', *e) for e in crcs.items()))
tot = head+len(blob); assert tot <= 0x1E70000, f'{tot} bytes: more than the model partition'
print({k: f'{v/1e6:.2f} MB' for k, v in sizes.items()}, f'{len(ids)} tokens')
print(f'{tot:,} bytes; left of 32 MB of flash: {(32*1048576-tot)/1e6:.2f} MB; int4 to int8 error at most {worst:.3f} of an int4 step')
