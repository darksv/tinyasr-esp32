// What the encoder, the decoder and the VAD share: memory, matrices of the image, jobs over them.
#pragma once
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "encoder.h"
#include "kernels.h"
#ifdef __GNUC__
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#ifdef ENCODER_TIMES
void timed(const char *name, void (*f)(void *, int), void *arg);
#define k_both(f, ...) timed(#f, f, __VA_ARGS__)
#endif

#ifdef ENCODER_TIMES
#include "esp_cpu.h"
extern uint32_t k_cycles[2][8];
#define CYC(c, i, x) do { uint32_t t_ = esp_cpu_get_cycle_count(); x; k_cycles[c][i] += esp_cpu_get_cycle_count() - t_; } while (0)
#else
#define CYC(c, i, x) x
#endif
#define FOR2(i, n, c) for (int i = (c) * (n) / 2; i < ((c) + 1) * (n) / 2; i++)
#define ACC _Alignas(16) int32_t
enum { F, LIN4, RAW4, LIN8, ROW8, BYTES };
enum { FEATS, C0, C1, C2, PW };                                           // front-end scales
enum { FF1, FF2, FF3, NL, SA1, SA2, CV1, CV2 };                // scales of a layer
typedef struct { uint32_t hash, kind, n, k, off, off2, f, s, b; } entry_t;

static inline int fround(float x) {
#ifdef ESP_PLATFORM
    int r;
    __asm__("round.s %0, %1, 0" : "=a"(r) : "f"(x));
    return r;
#else
    return (int)lrintf(x);
#endif
}
static inline int clamp(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
static inline int8_t q8(float v) { return (int8_t)clamp(fround(v), -128, 127); }
static inline int16_t q16(float v) { return (int16_t)clamp(fround(v), -32768, 32767); }
static inline float maxf(float a, float b) { return a > b ? a : b; }

// ---- memory: two stacks, released to a mark
typedef struct { size_t f, s, top; } mark_t;
static mark_t mark(encoder_t *e) { mark_t m = {e->fast.at, e->slow.at, e->fast.top}; return m; }
static void release(encoder_t *e, mark_t m) { e->fast.at = m.f; e->slow.at = m.s; e->fast.top = m.top; }
static void *take(arena_t *a, size_t n) {
    n = (n + 32 + 63) & ~(size_t)63;  // the kernels read up to 32 bytes past the end
    if (a->at + a->top + n > a->peak) a->peak = a->at + a->top + n;
    if (a->at + a->top + n > a->size) return NULL;
    a->at += n;
    return a->p + a->at - n;
}
static void *slow(encoder_t *e, size_t n) {
    void *p = take(&e->slow, n);
    if (e->keep && e->slow.at + e->keep > e->slow.size) { e->keep = 0; memset(e->kept, 0, sizeof e->kept); }
    return p;
}
// Fast memory or none.
static void *only_fast(encoder_t *e, size_t n) { return e->fast.at + e->fast.top + n + 96 <= e->fast.size ? take(&e->fast, n) : NULL; }
static void *fast(encoder_t *e, size_t n) { void *p = take(&e->fast, n); return p ? p : slow(e, n); }

// ---- the image
static float f16(uint16_t h) {
    union { uint32_t u; float f; } v = {((uint32_t)(h & 0x7fff) << 13)};
    v.f *= 5.192296858534828e33f;  // 2^112
    v.u |= (uint32_t)(h & 0x8000) << 16;
    return v.f;
}
static const entry_t *find(encoder_t *e, const char *name) {
    uint32_t h = 2166136261u;
    for (const char *c = name; *c; c++) h = (h ^ (uint8_t)*c) * 16777619u;
    const entry_t *t = e->dir;
    for (int i = 0; i < e->entries; i++) if (e->hash[i] == h) return t + i;
    return NULL;
}
static const entry_t *layer_entry(encoder_t *e, const char *layer, const char *name) {
    char s[48];
    snprintf(s, sizeof s, "%s.%s", layer, name);
    return find(e, s);
}
static void halves(uint32_t off, float *out, int n) {
    if (!off) { memset(out, 0, n * 4); return; }  // reading at 0 would move the window away from open streams
    const uint16_t *h = (const uint16_t *)k_image(off, n * 2);
    for (int i = 0; i < n; i++) out[i] = f16(h[i]);
}
static float *floats(encoder_t *e, const entry_t *t) {
    float *out = t ? fast(e, t->n * 4) : NULL;
    if (!out) return NULL;
    if (t->k == 4) memcpy(out, k_image(t->off, t->n * 4), t->n * 4);
    else halves(t->off, out, t->n);
    return out;
}

// ---- matrices
// w: the codes or int8 weights; or, without w, the codes are decoded as the panels are needed, one stream for each core
typedef struct { const uint32_t *in[2]; k_huff_t s[2]; uint16_t *tab; } stream_t;
typedef struct { int kind, n, k; const uint8_t *w; const int8_t *f; const float *s, *b; stream_t *in; } lin_t;
typedef struct { stream_t *s; uint8_t *out[2]; int words[2]; } huff_t;

static void rewind_core(stream_t *s, int c) { const uint32_t *in = s->in[c]; s->s[c] = (k_huff_t){in + 2, in[0], in[1], 0}; }
static void huff_job(void *arg, int c) { huff_t *h = arg; if (h->words[c]) { rewind_core(h->s, c); k_huffman(&h->s->s[c], h->out[c], h->s->tab, h->words[c]); } }
static void fill_stream(const entry_t *t, stream_t *s) {
    uint16_t *tab = s->tab;
    const uint8_t *src = k_image(t->off, (t->f ? t->f : t->s) - t->off);
    int len[16], code = 0, first[16];
    for (int i = 0; i < 16; i++) len[i] = src[i / 2] >> (i & 1) * 4 & 15;
    for (int l = 1; l <= 6; l++, code <<= 1)
        for (int i = 0; i < 16; i++) if (len[i] == l) {
            int r = 0;
            for (int b = 0; b < l; b++) r |= (code >> b & 1) << (l - 1 - b);
            first[i] = r;
            code++;
        }
    for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++) {
        int l = len[i] + len[j];
        for (int v = first[i] | first[j] << len[i]; v < 4096; v += 1 << l) tab[v] = (uint16_t)(i | j << 4 | l << 8);
    }
    s->in[0] = (const uint32_t *)(src + 8);
    s->in[1] = (const uint32_t *)(t->off2 ? src + (t->off2 - t->off) : src + 8);
}
static int stream(encoder_t *e, const entry_t *t, stream_t *s) {
    s->tab = fast(e, 8192);
    if (!s->tab) return 0;
    fill_stream(t, s);
    return 1;
}
#define KIND(t) ((t)->kind & 255)
// All the codes, in the order of the image.
static uint8_t *codes(encoder_t *e, const entry_t *t, uint8_t *out) {
    size_t bytes = (size_t)t->n * t->k / 2, cut = (size_t)(t->kind >> 8) * 8 * t->k;
    if (!out) out = slow(e, bytes);
    mark_t m = mark(e);
    stream_t s;
    if (!out || !stream(e, t, &s)) return NULL;
    huff_t h = {&s, {out, out + cut}, {(int)(cut / 4), (int)((bytes - cut) / 4)}};
    k_both(huff_job, &h);
    release(e, m);
    return out;
}
// direct: the panels will be read once or in whole passes, each core its own ones in the order of the image. Good while
// the image's window stays (see near_).
// direct 2: w is set by the caller.
static lin_t take_matrix(encoder_t *e, const entry_t *t, int direct) {  // its memory
    lin_t l = {0};
    if (!t) return l;
    l.kind = KIND(t); l.n = t->n; l.k = t->k;
    l.s = fast(e, t->n * 4); l.b = fast(e, t->n * 4);
    if (l.kind == LIN4) l.f = fast(e, t->n * t->k / 64);
    if (!l.s || !l.b || (!l.f && l.kind == LIN4)) l.n = 0;
    if (l.f && direct == 1 && (!(l.in = fast(e, sizeof *l.in)) || !(l.in->tab = fast(e, 8192)))) l.n = 0;
    return l;
}
static void fill_matrix(const entry_t *t, lin_t *l) {  // its scales
    float *s = (float *)l->s;
    if (l->f) memcpy((int8_t *)l->f, k_image(t->f, t->n * t->k / 64), t->n * t->k / 64);
    halves(t->s, s, t->n);
    halves(t->b, (float *)l->b, t->n);
    for (int i = 0; i < l->n; i++) s[i] *= 1 / K_ONE;
    if (l->in) fill_stream(t, l->in);
}
static lin_t open_matrix(encoder_t *e, const entry_t *t, int direct) {
    lin_t l = take_matrix(e, t, direct);
    if (!l.n) return l;
    fill_matrix(t, &l);
    if (direct == 2) return l;
    if (!l.f) l.w = k_image(t->off, t->n * t->k);
    else if (!direct && !(l.w = codes(e, t, NULL))) l.n = 0;
    return l;
}
// Two int4 matrices that follow each other in the image (see near_), one on each core.
typedef struct { const entry_t *t[2]; lin_t *l[2]; } fill_t;
static void fill_job(void *arg, int c) { const fill_t *p = arg; if (p->l[c]->n) fill_matrix(p->t[c], p->l[c]); }
static void open_two(encoder_t *e, const entry_t *ta, const entry_t *tb, int direct, lin_t *a, lin_t *b) {
    *a = take_matrix(e, ta, direct); *b = take_matrix(e, tb, direct);
    if (!a->n || !b->n) { a->n = b->n = 0; return; }
    fill_t p = {{ta, tb}, {a, b}};
    k_both(fill_job, &p);
    if (direct) return;
    if (!(a->w = codes(e, ta, NULL))) a->n = 0;
    if (!(b->w = codes(e, tb, NULL))) b->n = 0;
}
static lin_t matrix(encoder_t *e, const entry_t *t) { return open_matrix(e, t, 0); }
static lin_t direct(encoder_t *e, const entry_t *t) { return open_matrix(e, t, 1); }
// The next megabyte of the image from t stays in reach of all that follows.
// A place for n bytes at the end of slow memory, or none.
static uint8_t *keep(encoder_t *e, int slot, size_t n) {
    size_t room = (n + 32 + 63) & ~(size_t)63;
    if (e->slow.at + e->keep + room + (128 << 10) > e->slow.size) return NULL;
    uint8_t *w = e->slow.p + ((e->slow.size - e->keep - room) & ~(size_t)63);
    e->keep = e->slow.p + e->slow.size - w;
    return e->kept[slot] = w;
}
static void near_(const entry_t *t) { if (t) k_image(t->off, 1 << 20); }
// Before a pass over the panels, on each core.
static void rewind_(const lin_t *l, int c) { if (l->in) rewind_core(l->in, c); }
// The int8 weights of a panel of 16 outputs, in SRAM.
static void panel(const lin_t *l, int p, int8_t *tile, int c) {
    const uint8_t *w = l->w + (size_t)p * l->k * 8;
    if (l->kind != LIN4) { memcpy(tile, l->w + (size_t)p * l->k * 16, l->k * 16); return; }
    // the codes go to the second half of the tile: unpacking never overtakes itself
    if (l->in) { uint8_t *q = (uint8_t *)tile + l->k * 8; k_huffman(&l->in->s[c], q, l->in->tab, l->k * 2); w = q; }
    k_unpack(w, tile, l->f + p * l->k / 4, l->k / 64);
}
// v = (16 outputs) * m + b
static inline void row16b(const lin_t *l, int p, const int8_t *tile, const int8_t *a, float sa, const float *b, float *v) {
    ACC o[16];
    const float *s = l->s + p * 16;
    k_panel(a, tile, o, (l->k + 31) / 32);
    for (int i = 0; i < 16; i++) v[i] = o[i] * s[i] * sa + b[i];
}
static inline void row16(const lin_t *l, int p, const int8_t *tile, const int8_t *a, float sa, float *v) { row16b(l, p, tile, a, sa, l->b + p * 16, v); }

// ---- functions of tables
static float swoosh_f(float v, int r) { return (v - (r ? 1.0f : 4.0f) > 20 ? v - (r ? 1.0f : 4.0f) : log1pf(expf(v - (r ? 1.0f : 4.0f)))) - 0.08f * v - (r ? 0.3132617f : 0.035f); }
// swoosh(v / 128) * 2048; a line outside of the table (-16 to 16)
static inline int32_t swoosh_128(const int16_t *tab, float v) {
    int i = fround(v);
    if ((unsigned)(i + 2048) < 4096) return tab[i + 2048];
    i = clamp(i, -65536, 65536);
    return i < 0 ? tab[0] - ((i + 2048) * 1311 >> 10) : tab[4095] + ((i - 2047) * 15073 >> 10);  // slopes -0.08 and 0.92
}
static inline int32_t swoosh_t(const int16_t *tab, float v) { return swoosh_128(tab, v * 128); }
// swoosh(v) / scale as int8; mul = 1 / 2048 / scale
static inline int8_t swoosh8(const int16_t *tab, float v, float mul) { return q8(swoosh_t(tab, v) * mul); }
static inline float swoosh_mul(float scale) { return 1 / (2048 * scale); }
static inline float sigmoid_t(const encoder_t *e, float v) { int i = fround(v * 64) + 512; return e->sigm[clamp(i, 0, 1024)]; }
static inline float tanh_t(const encoder_t *e, float v) { int i = fround(v * 128) + 512; return e->tanh_[clamp(i, 0, 1024)]; }

// ---- jobs over a matrix: every output for t rows of a (int8, stride k), scale sa[row] or sa1
typedef struct {
    encoder_t *e; const lin_t *l; const int8_t *a; const float *sa; float sa1; int t; int8_t *tile[2];
    int16_t *x;                            // x += out * unit (int16, add_job)
    int8_t *h; int hs; int r; float scale; // or h (stride hs) = swoosh(out) / scale
    float *y; int ys;                      // or y (stride ys) = out
    float top[2];                          // or only the largest |swoosh(out)|
    k_row_t *rows; const int8_t *mid; float unit, smax;  // in 16 bits: out in units of 1 / unit
} apply_t;
static void apply_job(void *arg, int c) {
    apply_t *p = arg;
    const lin_t *l = p->l;
    int8_t *tile = p->tile[c];
    float mul = p->h ? swoosh_mul(p->scale) : 0;
    const int16_t *tab = p->e->swoosh[p->r];
    float v[16], b[16], m = p->h ? 128 : 1;
    rewind_(l, c);
    FOR2(j, l->n / 16, c) {
        panel(l, j, tile, c);
        for (int i = 0; i < 16; i++) b[i] = l->b[j * 16 + i] * m;
        for (int t = 0; t < p->t; t++) {
            row16b(l, j, tile, p->a + (size_t)t * l->k, (p->sa ? p->sa[t] : p->sa1) * m, b, v);
            if (p->h) { int8_t *h = p->h + (size_t)t * p->hs + j * 16; for (int i = 0; i < 16; i++) h[i] = q8(swoosh_128(tab, v[i]) * mul); }
            else if (p->y) { float *y = p->y + (size_t)t * p->ys + j * 16; for (int i = 0; i < 16; i++) y[i] = v[i]; }
            else for (int i = 0; i < 16; i++) p->top[c] = maxf(p->top[c], fabsf(swoosh_f(v[i], p->r)));
        }
    }
}
// sums of 16 bits (>> 4) times st times mul (the row of l with the largest scale has 32767) are out * unit
static k_row_t row_scale(float r) {
    int sar = 0;
    float st = r;
    while (st < 16384 && sar < 30) { st *= 2; sar++; }
    int lim = sar < 15 ? 1 << sar : 32767;
    return (k_row_t){(int16_t)clamp(fround(st), 0, 32767), (int16_t)lim, (int16_t)-lim, (int16_t)sar};
}
static float largest_scale(const lin_t *l) { float m = 0; for (int i = 0; i < l->n; i++) m = maxf(m, l->s[i]); return m; }
static void out16(k_out_t *o, const lin_t *l, int p, float unit, float smax) {
    for (int i = 0; i < 16; i++) { o->mul[i] = (int16_t)clamp(fround(l->s[p * 16 + i] / smax * 32767), 0, 32767); o->b[i] = q16(l->b[p * 16 + i] * unit + 0.5f); }
    o->lo = -2048; o->hi = 2047;
}
static float row_unit(float smax, float unit) { return smax * K_ONE * 16 * unit * (32768.0f / 32767); }
static void add_job(void *arg, int c) {
    apply_t *p = arg;
    k_out_t o;
    rewind_(p->l, c);
    FOR2(j, p->l->n / 16, c) {
        CYC(c, 0, panel(p->l, j, p->tile[c], c));
        CYC(c, 1, out16(&o, p->l, j, p->unit, p->smax));
        CYC(c, 2, k_add_rows(p->a, p->tile[c], p->l->k / 32, &o, p->rows, 0, p->t, p->x + j * 16, p->l->n));
    }
}
static void map_job(void *arg, int c) {
    apply_t *p = arg;
    k_out_t o;
    rewind_(p->l, c);
    FOR2(j, p->l->n / 16, c) {
        CYC(c, 3, panel(p->l, j, p->tile[c], c));
        CYC(c, 4, out16(&o, p->l, j, p->unit, p->smax));
        CYC(c, 5, k_map_rows(p->a, p->tile[c], p->l->k / 32, &o, p->rows, 1, p->t, p->h + j * 16, p->hs, p->mid));
    }
}
static float scale_of(encoder_t *e, int i) { return maxf(e->calib[i], 1e-6f) / 127; }
static void raise_to(encoder_t *e, int i, float v) { if (v > e->calib[i]) e->calib[i] = v; }
// A buffer for each core. The second one is far from the first: cores that read the same bank of SRAM wait for each other.
static void tiles(encoder_t *e, int8_t **t, size_t n) {
    t[0] = fast(e, n); t[1] = fast(e, n);
    size_t took = (n + 32 + 63) & ~(size_t)63;
    if ((uint8_t *)t[1] != e->fast.p + e->fast.at - took) return;
    e->fast.at -= took; e->fast.top += took;
    t[1] = (int8_t *)e->fast.p + ((e->fast.size - e->fast.top) & ~(size_t)63);
}
// n values as int8; returns their scale
static float round8(const float *f, int8_t *q, int n) {
    float m = 1e-9f;
    // the largest without its sign: floats compare as integers
    const uint32_t *u = (const uint32_t *)f;
    uint32_t top = 0;
    for (int i = 0; i < n; i++) { uint32_t v = u[i] << 1; top = v > top ? v : top; }
    top >>= 1;
    m = maxf(m, *(const float *)&top);
    float r = 127 / m;
    for (int i = 0; i < n; i++) q[i] = (int8_t)fround(f[i] * r);
    return m / 127;
}
// v as hi * 128 + lo
static inline void split15(int v, int8_t *hi, int8_t *lo) { v = clamp(v, -16192, 16192); *hi = (int8_t)((v + 64) >> 7); *lo = (int8_t)(v - *hi * 128); }
