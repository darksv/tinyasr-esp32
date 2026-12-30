#include "parts.h"
#include "speech.h"

enum { D = 512, AHEAD = 8 };
int decoder_steps, decoder_passes;

// A matrix with its weights in slow memory, from an earlier piece if they are still there (encoder_t kept).
static lin_t loaded(encoder_t *e, const char *name, int slot) {
    const entry_t *t = find(e, name);
    lin_t l = open_matrix(e, t, 2);
    if (!l.n) return l;
    size_t n = (size_t)l.n * l.k >> (l.kind == LIN4), room = (n + 32 + 63) & ~(size_t)63;
    if (e->kept[slot]) { l.w = e->kept[slot]; return l; }
    int keep = e->slow.at + e->keep + room + (128 << 10) <= e->slow.size;
    uint8_t *w = keep ? e->slow.p + ((e->slow.size - e->keep - room) & ~(size_t)63) : slow(e, n);
    if (!w) { l.n = 0; return l; }
    if (l.kind == LIN4) { if (!codes(e, t, w)) l.n = 0; }
    // in parts: the image is seen through a window
    else for (size_t i = 0; i < n; i += 1 << 18) memcpy(w + i, k_image(t->off + (uint32_t)i, 1 << 18 < n - i ? 1 << 18 : (uint32_t)(n - i)), 1 << 18 < n - i ? 1 << 18 : n - i);
    if (keep) { e->keep = e->slow.p + e->slow.size - w; e->kept[slot] = w; }
    l.w = w;
    return l;
}
typedef struct { encoder_t *e; int8_t *tile[2]; lin_t enc, dec, out, dur, hh, proj; float *conv, *lang, *bias, gate, *g, *g2, *h, *c, *y, *o; int8_t *q; int prev, last; } dec_t;
// y (t x ys) = l a
static void apply(dec_t *d, const lin_t *l, const int8_t *a, const float *sa, int t, float *y, int ys) {
    apply_t p = {.e = d->e, .l = l, .a = a, .sa = sa, .t = t, .tile = {d->tile[0], d->tile[1]}, .y = y, .ys = ys};
#ifdef ENCODER_TIMES
    timed(l == &d->hh ? "dec hh" : l == &d->out ? "dec out" : l == &d->dec ? "dec dec" : l == &d->proj ? "dec proj" : l == &d->dur ? "dec dur" : "dec enc", apply_job, &p);
#else
    k_both(apply_job, &p);
#endif
}
static const int8_t *embedding(encoder_t *e, int id, float *s) {
    const entry_t *t = find(e, "dec.emb");
    halves(t->s + id * 2, s, 1);
    return (const int8_t *)k_image(t->off + id * D, D);
}
// The token joins the history: o, the decoder's part of the joiner
static void step(dec_t *d, int id) {
    float s, s1, *y = d->y;
    const entry_t *in = find(d->e, "dec.in");  // the LSTM's input part, computed for every token when packing
    halves(in->s + id * 2, &s, 1);
    const int8_t *row = (const int8_t *)k_image(in->off + id * 4 * D, 4 * D);
    for (int j = 0; j < 4 * D; j++) d->g[j] = row[j] * s + d->bias[j];
    // two tokens of context: groups of 4 channels
    memset(y, 0, D * 4);
    d->prev = d->last; d->last = id;
    for (int k = 0; k < 2; k++) {
        const int8_t *q = embedding(d->e, k ? d->last : d->prev, &s1);
        for (int o = 0; o < D; o++) for (int i = 0; i < 4; i++) y[o] += d->conv[(o * 4 + i) * 2 + k] * s1 * q[(o & ~3) + i];
    }
    s = round8(d->h, d->q, D);
    apply(d, &d->hh, d->q, &s, 1, d->g2, 4 * D);
    for (int j = 0; j < D; j++) {
#define G(k) (d->g[k * D + j] + d->g2[k * D + j])
        d->c[j] = sigmoid_t(d->e, G(1)) * d->c[j] + sigmoid_t(d->e, G(0)) * tanh_t(d->e, G(2));
        d->h[j] = sigmoid_t(d->e, G(3)) * tanh_t(d->e, d->c[j]);
    }
    s = round8(d->h, d->q, D);
    apply(d, &d->proj, d->q, &s, 1, d->g, D);
    for (int j = 0; j < D; j++) y[j] = maxf(y[j], 0) + d->gate * d->g[j] + d->lang[j];
    s = round8(y, d->q, D);
    apply(d, &d->dec, d->q, &s, 1, d->o, D);
}
static int largest(const float *v, int from, int n) { int b = from; for (int i = from + 1; i < n; i++) if (v[i] > v[b]) b = i; return b; }

int decoder_run(encoder_t *e, const float *enc, int t, int16_t *ids, int16_t *frames, int max) {
    e->fast.at = e->slow.at = e->fast.top = 0;
    dec_t d = {.e = e};
    tiles(e, d.tile, D * 16);
    d.g = fast(e, 4 * D * 4); d.g2 = fast(e, 4 * D * 4); d.q = fast(e, D);
    d.h = fast(e, D * 4); d.c = fast(e, D * 4); d.y = fast(e, D * 4); d.o = fast(e, D * 4);
    const entry_t *vocabulary = find(e, "dec.emb");
    if (!d.o || !vocabulary) return -1;
    d.enc = loaded(e, "dec.enc", 0); d.dec = loaded(e, "dec.dec", 1); d.out = loaded(e, "dec.out", 2); d.dur = loaded(e, "dec.dur", 3);
    d.hh = loaded(e, "dec.hh", 4); d.proj = loaded(e, "dec.proj", 5);
    d.conv = floats(e, find(e, "dec.conv")); d.lang = floats(e, find(e, "dec.lang")); d.bias = floats(e, find(e, "dec.in.b"));
    const float *gate = floats(e, find(e, "dec.gate"));
    int nv = vocabulary->n, width = d.out.n;
    float *ep = slow(e, (size_t)t * D * 4), *logit = fast(e, (size_t)AHEAD * width * 4), dur[AHEAD * 16], sa[AHEAD];
    int8_t *a = fast(e, AHEAD * D);
    if (!d.enc.n || !d.dec.n || !d.out.n || !d.dur.n || !d.hh.n || !d.proj.n || !d.conv || !d.lang || !d.bias || !find(e, "dec.in") || !gate || !ep || !logit || !a) return -1;
    d.gate = *gate;
    for (int i = 0; i < t; i += AHEAD) {
        int n = t - i < AHEAD ? t - i : AHEAD;
        for (int j = 0; j < n; j++) sa[j] = round8(enc + (size_t)(i + j) * D, a + j * D, D);
        apply(&d, &d.enc, a, sa, n, ep + (size_t)i * D, D);
    }
    memset(d.h, 0, D * 4); memset(d.c, 0, D * 4);
    step(&d, 0);
    int n = 0, run = 0, from = 0, to = 0;  // frames from to to: joined with the current history
    for (int i = 0; i < t && n < max;) {
        if (i < from || i >= to) {
            // blanks change nothing in the history: several frames for one pass over the weights
            from = i; to = i + AHEAD < t ? i + AHEAD : t;
            for (int j = from; j < to; j++) {
                float *v = d.g;
                for (int k = 0; k < D; k++) v[k] = tanh_t(e, ep[(size_t)j * D + k] + d.o[k]);
                sa[j - from] = round8(v, a + (j - from) * D, D);
            }
            apply(&d, &d.out, a, sa, to - from, logit, width);
            apply(&d, &d.dur, a, sa, to - from, dur, 16);
            decoder_passes++;
        }
        int id = largest(logit + (size_t)(i - from) * width, 0, nv), wait;
        if (!id) { wait = largest(dur + (i - from) * 16, 1, 5); run = 0; }
        else {
            wait = largest(dur + (i - from) * 16, 0, 5);
            ids[n] = (int16_t)id; frames[n++] = (int16_t)i;
            step(&d, id); decoder_steps++;
            from = to = 0;
            run = wait ? 0 : run + 1;
            if (run >= 5) { wait = 1; run = 0; }
        }
        i += wait;
    }
    return n;
}

int decoder_text(encoder_t *e, const int16_t *ids, int n, char *out, int size) {
    const entry_t *t = find(e, "pieces");
    int at = 0;
    out[0] = 0;
    for (int i = 0; i < n; i++) {
        if (ids[i] == 12) continue;  // end of turn: not text
        const uint8_t *p = k_image(t->off, 65536);
        for (int k = 0; k < ids[i]; k++) p += 1 + *p;
        for (int k = 1; k <= *p && at < size - 4; k++) {
            if (p[k] == 0xe2 && k + 2 <= *p && p[k + 1] == 0x96 && p[k + 2] == 0x81) { out[at++] = ' '; k += 2; }  // the mark of a word's start
            else if (p[k] == 0xc2 && k + 1 <= *p && (p[k + 1] == 0xab || p[k + 1] == 0xbb)) { memcpy(out + at, p[k + 1] == 0xab ? "\xe2\x80\x9e" : "\xe2\x80\x9d", 3); at += 3; k++; }
            else out[at++] = (char)p[k];
        }
    }
    out[at] = 0;
    return at;
}
