"""Compares what the board heard with the recording that was played: mic.py MIC.pcm PLAYED.pcm"""
import sys, numpy as np
x, r = (np.fromfile(f, '<i2').astype(float) for f in sys.argv[1:3])
db = lambda v: 20 * np.log10(np.maximum(v, 1e-3) / 32768)
lost = sum(not x[i:i + 512].any() for i in range(0, len(x), 512))
n = 2 * (len(x) + len(r)); c = np.fft.irfft(np.fft.rfft(x, n) * np.conj(np.fft.rfft(r, n)))[:len(x)]; d = int(np.argmax(abs(c)))
print(f'{lost} chunks lost; mean {x.mean():.1f}, peak {db(abs(x).max()):.1f} dBFS, {(abs(x) > 32000).sum()} clipped; the recording starts at {d / 16000:.2f} s')
y = x[d:d + len(r)]; q = r[:len(y)]; m = len(y) // 512; w = np.hanning(512)
Y, Q = (abs(np.fft.rfft(v[:m * 512].reshape(m, 512) * w, axis=1)) ** 2 / (512 * 192) / 32768 ** 2 * 2 for v in (y, q))
ok = np.array([y[i * 512:i * 512 + 512].any() for i in range(m)]); e = Q.sum(1); loud = ok & (e > np.percentile(e, 60)); quiet = ok & (e < 1e-9)
rest = x[d + len(r) + 8000:]; mm = len(rest) // 512  # after the recording: the room
if mm > 10: Y = np.vstack([Y, abs(np.fft.rfft(rest[:mm * 512].reshape(mm, 512) * w, axis=1)) ** 2 / (512 * 192) / 32768 ** 2 * 2]); loud = np.append(loud, np.zeros(mm, bool)); quiet = np.append(np.zeros(m, bool), np.ones(mm, bool)); Q = np.vstack([Q, Q[:1].repeat(mm, 0)])
print(f'{loud.sum()} loud, {quiet.sum()} quiet chunks\n        Hz   speech  silence  SNR  mic/recording (dB)')
for a, b in ((20, 100), (100, 200), (200, 400), (400, 800), (800, 1500), (1500, 2500), (2500, 4000), (4000, 6000), (6000, 7800)):
    i = slice(round(a / 31.25), round(b / 31.25)); p = lambda A, s: 10 * np.log10(A[s][:, i].sum(1).mean() + 1e-15)
    print(f'{a:5}-{b:5} {p(Y, loud):7.1f} {p(Y, quiet):7.1f} {p(Y, loud) - p(Y, quiet):6.1f} {p(Y, loud) - p(Q, loud):6.1f}')
