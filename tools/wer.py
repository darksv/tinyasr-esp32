"""Word errors of the transcripts of `host compare` (line 1: original, 2: ours) against the text read: wer.py TEXT OUT.txt...
Case and punctuation do not count."""
import re, sys
norm = lambda s: re.sub(r'[^\w\s]', ' ', s.lower()).split()
def errors(r, h):
    d = list(range(len(h)+1))
    for i, a in enumerate(r, 1):
        p, d[0] = d[0], i
        for j, b in enumerate(h, 1): p, d[j] = d[j], min(d[j]+1, d[j-1]+1, p+(a != b))
    return d[-1]
ref = norm(open(sys.argv[1], encoding='utf8').read())
for f in sys.argv[2:]:
    a = [errors(ref, norm(l)) for l in open(f, encoding='utf8').read().splitlines()[:2]]
    print(f'{f}: {len(ref)} words, errors: original {a[0]}, ours {a[1]}')
