"""How far the board's states are from the PC's: states.py BOARD.txt PC.txt (lines "state ...", see encoder_states)"""
import math, sys
def read(f): return [l.split()[2:] for l in open(f, encoding='utf8', errors='replace') if l.startswith('state ') and len(l.split()) == 21]
for i, (a, b) in enumerate(zip(*map(read, sys.argv[1:3]))):
    if a[:2] != b[:2]: print(i, 'different steps', a[:2], b[:2]); break
    x, y = ([float(v) for v in l[2:]] for l in (a, b))
    d = sum((p - q) ** 2 for p, q in zip(x[1:], y[1:])) / 16
    print(f'{i:3} {a[0]:9} {"equal" if not d else f"{10 * math.log10(y[0] / d):.1f} dB"}  energy {x[0] / y[0]:.4f}')
