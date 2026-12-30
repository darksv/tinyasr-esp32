#include "encoder.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "kernels.h"

#ifdef ENCODER_TIMES
#include "esp_timer.h"
// where the time goes: every parallel job, and the rest
static struct { const char *name; int64_t us; int calls; } times[32];
static void timed(const char *name, void (*f)(void *, int), void *arg) {
    int i = 0;
    int64_t t = esp_timer_get_time();
    k_both(f, arg);
    while (times[i].name && times[i].name != name) i++;
    times[i].name = name; times[i].us += esp_timer_get_time() - t; times[i].calls++;
}
void encoder_times(void) {
    for (int i = 0; i < 32 && times[i].name; i++) { printf("  %-14s %6.0f ms  %d calls\n", times[i].name, times[i].us / 1e3, times[i].calls); times[i].us = times[i].calls = 0; }
}
#define k_both(f, arg) timed(#f, f, arg)
#endif

#define FOR2(i, n, c) for (int i = (c) * (n) / 2; i < ((c) + 1) * (n) / 2; i++)
#define ACC _Alignas(16) int32_t
enum { F, LIN4, RAW4, LIN8, ROW8, BYTES };
enum { FEATS, C0, C1, C2 };                                           // front-end scales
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
typedef struct { size_t f, s; } mark_t;
static mark_t mark(encoder_t *e) { mark_t m = {e->fast.at, e->slow.at}; return m; }
static void release(encoder_t *e, mark_t m) { e->fast.at = m.f; e->slow.at = m.s; }
static void *take(arena_t *a, size_t n) {
    n = (n + 32 + 63) & ~(size_t)63;  // the kernels read up to 32 bytes past the end
    if (a->at + n > a->peak) a->peak = a->at + n;
    if (a->at + n > a->size) return NULL;
    a->at += n;
    return a->p + a->at - n;
}
static void *slow(encoder_t *e, size_t n) { return take(&e->slow, n); }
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
    for (int i = 0; i < e->entries; i++) if (t[i].hash == h) return t + i;
    return NULL;
}
static const entry_t *layer_entry(encoder_t *e, const char *layer, const char *name) {
    char s[48];
    snprintf(s, sizeof s, "%s.%s", layer, name);
    return find(e, s);
}
static void halves(uint32_t off, float *out, int n) {
    const uint16_t *h = (const uint16_t *)k_image(off, n * 2);
    for (int i = 0; i < n; i++) out[i] = off ? f16(h[i]) : 0;
}
static float *floats(encoder_t *e, const entry_t *t) {
    float *out = t ? fast(e, t->n * 4) : NULL;
    if (!out) return NULL;
    if (t->k == 4) memcpy(out, k_image(t->off, t->n * 4), t->n * 4);
    else halves(t->off, out, t->n);
    return out;
}

// ---- matrices
typedef struct { int kind, n, k; const uint8_t *w; const int8_t *f; const float *s, *b; } lin_t;
typedef struct { const uint32_t *in[2]; uint8_t *out[2]; int words[2]; uint16_t *tab; } huff_t;

static void huff_job(void *arg, int c) { huff_t *h = arg; if (h->words[c]) k_huffman(h->in[c], h->out[c], h->tab, h->words[c]); }
static uint8_t *codes(encoder_t *e, const entry_t *t) {
    size_t bytes = (size_t)t->n * t->k / 2, cut = t->kind == LIN4 ? (size_t)(t->n / 16 / 2) * 8 * t->k : 0;
    uint8_t *out = slow(e, bytes);
    mark_t m = mark(e);
    uint16_t *tab = fast(e, 8192);
    if (!out || !tab) return NULL;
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
    huff_t h = {{(const uint32_t *)(src + 8), (const uint32_t *)(t->off2 ? src + (t->off2 - t->off) : src + 8)}, {out, out + cut}, {(int)(cut / 4), (int)((bytes - cut) / 4)}, tab};
    k_both(huff_job, &h);
    release(e, m);
    return out;
}
static lin_t matrix(encoder_t *e, const entry_t *t) {
    lin_t l = {0};
    if (!t) return l;
    l.kind = t->kind; l.n = t->n; l.k = t->k;
    float *s = fast(e, t->n * 4), *b = fast(e, t->n * 4);
    int8_t *f = t->kind == LIN4 ? fast(e, t->n * t->k / 64) : NULL;
    l.w = f ? codes(e, t) : k_image(t->off, t->n * t->k);
    if (!s || !b || !l.w || (!f && t->kind == LIN4)) { l.n = 0; return l; }
    if (f) memcpy(f, k_image(t->f, t->n * t->k / 64), t->n * t->k / 64);
    halves(t->s, s, t->n);
    halves(t->b, b, t->n);
    for (int i = 0; i < l.n; i++) s[i] /= K_ONE;
    l.f = f; l.s = s; l.b = b;
    return l;
}
// The int8 weights of a panel of 16 outputs, in SRAM.
static void panel(const lin_t *l, int p, int8_t *tile) {
    if (l->kind == LIN4) k_unpack(l->w + (size_t)p * l->k * 8, tile, l->f + p * l->k / 4, l->k / 64);
    else memcpy(tile, l->w + (size_t)p * l->k * 16, l->k * 16);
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
    FOR2(j, l->n / 16, c) {
        panel(l, j, tile);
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
    FOR2(j, p->l->n / 16, c) {
        panel(p->l, j, p->tile[c]);
        out16(&o, p->l, j, p->unit, p->smax);
        k_add_rows(p->a, p->tile[c], p->l->k / 32, &o, p->rows, 0, p->t, p->x + j * 16, p->l->n);
    }
}
static void map_job(void *arg, int c) {
    apply_t *p = arg;
    k_out_t o;
    FOR2(j, p->l->n / 16, c) {
        panel(p->l, j, p->tile[c]);
        out16(&o, p->l, j, p->unit, p->smax);
        k_map_rows(p->a, p->tile[c], p->l->k / 32, &o, p->rows, 1, p->t, p->h + j * 16, p->hs, p->mid);
    }
}
static float scale_of(encoder_t *e, int i) { return maxf(e->calib[i], 1e-6f) / 127; }
static void raise_to(encoder_t *e, int i, float v) { if (v > e->calib[i]) e->calib[i] = v; }
static void tiles(encoder_t *e, int8_t **t, size_t n) { for (int c = 0; c < 2; c++) t[c] = fast(e, n); }

// ---- one layer
typedef struct {
    encoder_t *e; char name[24]; int slot, t, tp, d, h, k; float sx;  // tp: t rounded up to 32
    int16_t *x; int8_t *a; float *sa;       // the residual state and its int8 rows
    int8_t *w; float *ws;                   // attention weights h x t x tp, scale of each row
    const int8_t *pe; int np;               // position encodings 2t - 1 x 64
    lin_t in, pos;
    int8_t *tile[2], *q, *key, *v, *g, *y; float *sq, *sk, *pq, *pt, *gs, *buf[2], scale, top[2];
    int part;
    int8_t *dw, *chunk; float *dws, *dwb, *chs, *chb, *edge;
    const int16_t *orig; const float *byp, *bias; float norm;
} layer_t;

static void rows8_job(void *arg, int c) {
    layer_t *L = arg;
    FOR2(i, L->t, c) {
        L->sa[i] = k_round8(L->x + (size_t)i * L->d, L->a + (size_t)i * L->d, L->d) * L->sx;
    }
}
static apply_t from_x(layer_t *L, const lin_t *l) { apply_t p = {.e = L->e, .l = l, .a = L->a, .sa = L->sa, .t = L->t, .tile = {L->tile[0], L->tile[1]}}; return p; }
// x += l a, the rows of a with one scale
static void add_out(layer_t *L, const lin_t *l, const int8_t *a, float sa, int t0, int t) {
    apply_t p = {.e = L->e, .l = l, .a = a, .sa1 = sa, .t = t, .tile = {L->tile[0], L->tile[1]}, .x = L->x + (size_t)t0 * L->d, .unit = 1 / L->sx, .smax = largest_scale(l)};
    k_row_t r = row_scale(row_unit(p.smax, p.unit) * sa);
    p.rows = &r;
    k_both(add_job, &p);
}

static int feed_forward(layer_t *L, const char *a, const char *b, int slot) {
    encoder_t *e = L->e;
    mark_t m = mark(e);
    lin_t in = matrix(e, layer_entry(e, L->name, a)), out = matrix(e, layer_entry(e, L->name, b));
    tiles(e, L->tile, (out.k > in.k ? out.k : in.k) * 16);
    // swoosh in the scale of h, for values in steps of 1 / unit
    float scale = scale_of(e, slot), smax = largest_scale(&in), unit = 128;
    while (unit > 1 && 2047 / unit * 0.92f < scale * 127 + 0.1f) unit /= 2;
    int8_t *tab = fast(e, 4096);
    k_row_t *rows = fast(e, L->t * sizeof *rows);
    if (!tab || !rows || !in.n) return 0;
    for (int i = 0; i < 4096; i++) tab[i] = swoosh8(e->swoosh[0], (i - 2048) / unit, swoosh_mul(scale));
    // as many rows at a time as fit in fast memory: the weights are unpacked again for every block
    int room = e->fast.at < e->fast.size ? (int)((e->fast.size - e->fast.at - 128) / out.k) : 0, rb = room < 64 ? 64 : room < L->t ? room : L->t;
    int8_t *h = fast(e, (size_t)rb * out.k);
    if (!in.n || !out.n || !L->tile[1] || !h) return 0;
    memset(h, 0, (size_t)rb * out.k);
    k_both(rows8_job, L);
    for (int i = 0; i < L->t; i++) rows[i] = row_scale(row_unit(smax, unit) * L->sa[i]);
    for (int pass = !e->calibrate; pass < 2; pass++)  // the scale is that of the whole segment
        for (int t = 0; t < L->t; t += rb) {
            apply_t p = from_x(L, &in);
            p.a += (size_t)t * L->d; p.sa += t; p.t = L->t - t < rb ? L->t - t : rb;
            if (!pass) { k_both(apply_job, &p); raise_to(e, slot, maxf(p.top[0], p.top[1])); continue; }
            p.h = h; p.hs = out.k; p.scale = scale_of(e, slot); p.rows = rows + t; p.mid = tab + 2048; p.unit = unit; p.smax = smax;
            k_both(map_job, &p);
            add_out(L, &out, h, p.scale, t, p.t);
        }
    release(e, m);
    return 1;
}

static void keys_job(void *arg, int c) {
    layer_t *L = arg;
    int8_t *t0 = L->tile[c], *t1 = t0 + L->d * 16;
    float v[32];
    FOR2(hh, L->h, c) for (int key = 0; key < 2; key++) {
        int p = (key * L->h + hh) * 2;
        panel(&L->in, p, t0); panel(&L->in, p + 1, t1);
        for (int i = 0; i < L->t; i++) {
            const int8_t *a = L->a + (size_t)i * L->d; float m = 1e-9f;
            row16(&L->in, p, t0, a, L->sa[i], v); row16(&L->in, p + 1, t1, a, L->sa[i], v + 16);
            for (int j = 0; j < 32; j++) m = maxf(m, fabsf(v[j]));
            float r = 127 / m;
            if (key) { int8_t *k = L->key + (hh * L->tp + (i & ~15)) * 32 + (i & 15); for (int j = 0; j < 32; j++) k[j * 16] = (int8_t)fround(v[j] * r); L->sk[hh * L->tp + i] = m / 127; }
            else { int8_t *q = L->q + (hh * L->t + i) * 32; for (int j = 0; j < 32; j++) q[j] = (int8_t)fround(v[j] * r); L->sq[hh * L->t + i] = m / 127 / K_ONE; }
        }
    }
    FOR2(p, L->h / 4, c) {
        panel(&L->in, L->h * 4 + p, t0);
        for (int i = 0; i < L->t; i++) row16(&L->in, L->h * 4 + p, t0, L->a + (size_t)i * L->d, L->sa[i], L->pq + i * L->h * 4 + p * 16);
        panel(&L->pos, p, t0);
        for (int n = 0; n < L->np; n++) { row16(&L->pos, p, t0, L->pe + n * 64, 1.0f / 127, v); for (int j = 0; j < 16; j++) L->pt[(size_t)(p * 16 + j) * L->np + n] = v[j]; }
    }
}
static void attention_job(void *arg, int c) {
    layer_t *L = arg;
    const encoder_t *e = L->e;
    ACC o[16];
    float *s = L->buf[c];
    int t = L->t, np = L->np;
    FOR2(hh, L->h, c) {
        const int8_t *key = L->key + hh * L->tp * 32; const float *k = L->sk + hh * L->tp, *pt = L->pt + (size_t)hh * 4 * np;
        for (int i = 0; i < t; i++) {
            const int8_t *q = L->q + (hh * t + i) * 32; const float *r = L->pq + (i * L->h + hh) * 4;
            const float *p0 = pt + t - 1 - i, *p1 = p0 + np, *p2 = p1 + np, *p3 = p2 + np;
            float a = L->sq[hh * t + i], mx = -1e9f, r0 = r[0], r1 = r[1], r2 = r[2], r3 = r[3];
            for (int j = 0; j < t; j += 16) {
                k_panel(q, key + j * 32, o, 1);
                int m = t - j < 16 ? t - j : 16;
                for (int l = 0; l < m; l++) { float v = o[l] * (a * k[j + l]) + r0 * p0[j + l] + r1 * p1[j + l] + r2 * p2[j + l] + r3 * p3[j + l]; s[j + l] = v; if (v > mx) mx = v; }
            }
            int8_t *w = L->w + (size_t)(hh * t + i) * L->tp; uint32_t sum = 0; float top = mx * 64;
            for (int j = 0; j < t; j++) { int d = fround(top - s[j] * 64); if (d > 640) d = 640; w[j] = (int8_t)e->e8[d]; sum += e->e16[d]; }
            for (int j = t; j < L->tp; j++) w[j] = 0;
            L->ws[hh * t + i] = 65535.0f / 127 / sum / K_ONE;
        }
    }
}
static int attention(layer_t *L) {
    encoder_t *e = L->e;
    int t = L->t, h = L->h;
    L->w = slow(e, (size_t)h * t * L->tp); L->ws = slow(e, h * t * 4);
    mark_t m = mark(e);
    L->in = matrix(e, layer_entry(e, L->name, "att")); L->pos = matrix(e, layer_entry(e, L->name, "pos"));
    L->q = fast(e, h * t * 32); L->key = fast(e, h * L->tp * 32); L->sq = fast(e, h * t * 4); L->sk = fast(e, h * L->tp * 4);
    L->pt = fast(e, (size_t)h * 4 * L->np * 4); L->pq = slow(e, h * t * 16);
    mark_t m2 = mark(e);
    tiles(e, L->tile, L->d * 32);
    if (!L->ws || !L->in.n || !L->pos.n || !L->pq || !L->pt || !L->tile[1]) return 0;
    memset(L->key, 0, h * L->tp * 32);
    k_both(rows8_job, L);
    k_both(keys_job, L);
    release(e, m2);
    for (int c = 0; c < 2; c++) L->buf[c] = fast(e, L->tp * 4);
    if (!L->buf[1]) return 0;
    k_both(attention_job, L);
    release(e, m);
    return 1;
}
// The columns of a t x 16 panel of values as int8, each with its own scale: a panel for k_panel.
static void columns8(const float *f, int8_t *v, int t, int tp, float *s) {
    float m[16];
    for (int j = 0; j < 16; j++) m[j] = 1e-9f;
    for (int i = 0; i < t; i++) for (int j = 0; j < 16; j++) m[j] = maxf(m[j], fabsf(f[i * 16 + j]));
    for (int j = 0; j < 16; j++) { s[j] = m[j] / 127; m[j] = 127 / m[j]; }
    for (int i = 0; i < t; i++) for (int j = 0; j < 16; j++) v[i * 16 + j] = (int8_t)fround(f[i * 16 + j] * m[j]);
    memset(v + t * 16, 0, (tp - t) * 16);
}
// y (t x tw, scale) = attention weights times values, one panel for each head
static void values_job(void *arg, int c) {
    layer_t *L = arg;
    ACC o[16];
    float s[16], *f = L->buf[c], inv = 1 / L->scale;
    int8_t *v = L->v + c * L->tp * 16;
    int t = L->t, tw = L->part;
    FOR2(hh, L->h, c) {
        panel(&L->in, hh, L->tile[c]);
        for (int i = 0; i < t; i++) row16(&L->in, hh, L->tile[c], L->a + (size_t)i * L->d, L->sa[i], f + i * 16);
        columns8(f, v, t, L->tp, s);
        for (int i = 0; i < t; i++) {
            k_panel(L->w + (size_t)(hh * t + i) * L->tp, v, o, L->tp / 32);
            float a = L->ws[hh * t + i];
            if (L->y) { int8_t *y = L->y + (size_t)i * tw + hh * 16; for (int j = 0; j < 16; j++) y[j] = q8(o[j] * a * s[j] * inv); }
            else for (int j = 0; j < 16; j++) L->top[c] = maxf(L->top[c], fabsf(o[j] * a * s[j]));
        }
    }
}
// y = head 0 times (v tanh(s)), times z; in = (s, v, z)
static void nonlin_job(void *arg, int c) {
    layer_t *L = arg;
    ACC o[16];
    float s[16], a[16], b[16], *f = L->buf[c], inv = 1 / L->scale;
    int8_t *v = L->v + c * L->tp * 16, *t0 = L->tile[c], *t1 = t0 + L->d * 16;
    int t = L->t, np = L->in.n / 48;
    FOR2(p, np, c) {
        panel(&L->in, p, t0); panel(&L->in, p + np, t1);
        for (int i = 0; i < t; i++) {
            const int8_t *x = L->a + (size_t)i * L->d;
            row16(&L->in, p, t0, x, L->sa[i], a); row16(&L->in, p + np, t1, x, L->sa[i], b);
            for (int j = 0; j < 16; j++) f[i * 16 + j] = b[j] * tanh_t(L->e, a[j]);
        }
        columns8(f, v, t, L->tp, s);
        panel(&L->in, p + 2 * np, t0);
        for (int i = 0; i < t; i++) {
            k_panel(L->w + (size_t)i * L->tp, v, o, L->tp / 32);
            row16(&L->in, p + 2 * np, t0, L->a + (size_t)i * L->d, L->sa[i], a);
            float w = L->ws[i];
            if (L->y) { int8_t *y = L->y + (size_t)i * L->part + p * 16; for (int j = 0; j < 16; j++) y[j] = q8(o[j] * w * s[j] * a[j] * inv); }
            else for (int j = 0; j < 16; j++) L->top[c] = maxf(L->top[c], fabsf(o[j] * w * s[j] * a[j]));
        }
    }
}
static int attend(layer_t *L, const char *a, const char *b, int slot, void (*job)(void *, int)) {
    encoder_t *e = L->e;
    mark_t m = mark(e);
    L->in = matrix(e, layer_entry(e, L->name, a));
    lin_t out = matrix(e, layer_entry(e, L->name, b));
    tiles(e, L->tile, (2 * L->d > out.k ? 2 * L->d : out.k) * 16);
    int8_t *y = fast(e, (size_t)L->t * out.k);
    mark_t m2 = mark(e);
    L->v = fast(e, 2 * L->tp * 16);
    for (int c = 0; c < 2; c++) L->buf[c] = fast(e, L->t * 64);
    if (!L->in.n || !out.n || !y || !L->buf[1]) return 0;
    memset(y, 0, (size_t)L->t * out.k);
    L->part = out.k;
    k_both(rows8_job, L);
    if (e->calibrate) { L->y = NULL; L->top[0] = L->top[1] = 0; k_both(job, L); raise_to(e, slot, maxf(L->top[0], L->top[1])); }
    L->y = y; L->scale = scale_of(e, slot);
    k_both(job, L);
    release(e, m2);
    add_out(L, &out, y, L->scale, 0, L->t);
    release(e, m);
    return 1;
}

// ---- convolution
// g = a sigmoid(b), each channel with its own scale (the depthwise weights have one for each channel anyway)
static void gate_job(void *arg, int c) {
    layer_t *L = arg;
    int d = L->d, np = d / 16;
    int8_t *t0 = L->tile[c], *t1 = t0 + d * 16;
    float b[16], *f = L->buf[c];
    FOR2(p, np, c) {
        float m[16];
        for (int j = 0; j < 16; j++) m[j] = 1e-9f;
        panel(&L->in, p, t0); panel(&L->in, p + np, t1);
        for (int i = 0; i < L->t; i++) {
            const int8_t *x = L->a + (size_t)i * d;
            float *a = f + i * 16;
            row16(&L->in, p, t0, x, L->sa[i], a); row16(&L->in, p + np, t1, x, L->sa[i], b);
            for (int j = 0; j < 16; j++) { a[j] *= sigmoid_t(L->e, b[j]); m[j] = maxf(m[j], fabsf(a[j])); }
        }
        for (int j = 0; j < 16; j++) { L->gs[p * 16 + j] = m[j] / 127; m[j] = 127 / m[j]; }
        for (int i = 0; i < L->t; i++) { int8_t *g = L->g + (size_t)(i + L->k / 2) * d + p * 16; for (int j = 0; j < 16; j++) g[j] = (int8_t)fround(f[i * 16 + j] * m[j]); }
    }
}
// Both kernels of the module as one (the causal one ends at the centre of the other); at the ends of the segment the
// second one is scaled, so there it is computed once more on its own.
static void depthwise_job(void *arg, int c) {
    layer_t *L = arg;
    ACC o[16], o2[16];
    int d = L->d, k = L->k, t = L->t;
    float mul = L->y ? swoosh_mul(L->scale) : 0;
    float v[16];
    FOR2(p, d / 16, c) {
        const int8_t *w = L->dw + p * k * 16, *w2 = L->chunk + p * k * 16;
        const float *s = L->dws + p * 16, *b = L->dwb + p * 16, *s2 = L->chs + p * 16, *b2 = L->chb + p * 16;
        for (int i = 0; i < t; i++) {
            const int8_t *g = L->g + (size_t)i * d + p * 16;
            k_depthwise(g, w, o, k, d);
            for (int j = 0; j < 16; j++) v[j] = o[j] * s[j] + b[j];
            int l = i < k ? i : -1, r = t < k ? k - t + i : i >= t - k ? i - (t - k) : -1;
            if (l >= 0 || r >= 0) {
                k_depthwise(g, w2, o2, k, d);
                for (int j = 0; j < 16; j++) {
                    const float *ed = L->edge + (size_t)(p * 16 + j) * k;
                    v[j] += (o2[j] * s2[j] + b2[j]) * ((l >= 0 ? ed[l] : 0) + (r >= 0 ? ed[(size_t)d * k + r] : 0));
                }
            }
            if (L->y) { int8_t *y = L->y + (size_t)i * d + p * 16; for (int j = 0; j < 16; j++) y[j] = swoosh8(L->e->swoosh[1], v[j], mul); }
            else for (int j = 0; j < 16; j++) L->top[c] = maxf(L->top[c], fabsf(swoosh_f(v[j], 1)));
        }
    }
}
// Row r of a RAW4 tensor as floats.
static void row4(const entry_t *t, const uint8_t *q, int r, int n, float *out) {
    const uint16_t *s = (const uint16_t *)k_image(t->s, t->n * t->k / 32) + (size_t)r * (t->k / 64);
    size_t at = (size_t)r * t->k;
    for (int i = 0; i < n; i++, at++) out[i] = ((at & 1 ? q[at / 2] >> 4 : q[at / 2] & 15) - 8) * f16(s[i / 64]);
}
static void kernel8(const float *w, int k, int8_t *q, float *s, float sg) {  // one channel into its lane
    float m = 1e-9f;
    for (int u = 0; u < k; u++) m = maxf(m, fabsf(w[u]));
    for (int u = 0; u < k; u++) q[u * 16] = (int8_t)fround(w[u] * 127 / m);
    *s = m / 127 * sg / K_ONE;
}
static int convolution(layer_t *L, int n) {
    encoder_t *e = L->e;
    mark_t m = mark(e);
    char s[24];
    int d = L->d, k = L->k, half = k / 2 + 1, slot = L->slot + (n == 1 ? CV1 : CV2);
#define NAME(x) (snprintf(s, sizeof s, "cv%d%s", n, x), layer_entry(e, L->name, s))
    L->g = fast(e, (size_t)(L->t + k) * d);
    L->gs = fast(e, d * 4);
    if (!L->gs || !L->g) return 0;
    memset(L->g, 0, (size_t)(L->t + k) * d);
    mark_t m2 = mark(e);
    L->in = matrix(e, NAME("a"));
    tiles(e, L->tile, d * 32);
    for (int c = 0; c < 2; c++) L->buf[c] = fast(e, L->t * 64);
    if (!L->in.n || !L->tile[1] || !L->buf[1]) return 0;
    k_both(rows8_job, L);
    k_both(gate_job, L);
    release(e, m2);

    int8_t *y = fast(e, (size_t)L->t * d);
    m2 = mark(e);
    const entry_t *ec = NAME(".causal"), *eh = NAME(".chunk"), *ee = NAME(".edge"), *bc = NAME(".causal.b"), *bh = NAME(".chunk.b");
    L->dw = fast(e, d * k); L->chunk = fast(e, d * k); L->dws = fast(e, d * 4); L->chs = fast(e, d * 4);
    L->edge = slow(e, (size_t)2 * d * k * 4);
    if (!L->edge || !y || !ec || !eh || !ee || !bc || !bh) return 0;
    L->dwb = floats(e, bc); L->chb = floats(e, bh);
    const uint8_t *qc = codes(e, ec), *qh = codes(e, eh), *qe = codes(e, ee);
    if (!qe) return 0;
    for (int r = 0; r < 2; r++) row4(ee, qe, r, d * k, L->edge + (size_t)r * d * k);
    for (int c = 0; c < d; c++) {
        float w[64], w2[64];
        size_t at = (size_t)(c / 16) * k * 16 + c % 16;
        row4(eh, qh, c, k, w); row4(ec, qc, c, half, w2);
        kernel8(w, k, L->chunk + at, L->chs + c, L->gs[c]);
        for (int u = 0; u < half; u++) w[u] += w2[u];
        kernel8(w, k, L->dw + at, L->dws + c, L->gs[c]);
        L->dwb[c] += L->chb[c];
    }
    if (e->calibrate) { L->y = NULL; L->top[0] = L->top[1] = 0; k_both(depthwise_job, L); raise_to(e, slot, maxf(L->top[0], L->top[1])); }
    L->y = y; L->scale = scale_of(e, slot);
    k_both(depthwise_job, L);
    release(e, m2);
    lin_t out = matrix(e, NAME("b"));
    tiles(e, L->tile, d * 16);
    if (!out.n || !L->tile[1]) return 0;
    add_out(L, &out, y, L->scale, 0, L->t);
    release(e, m);
    return 1;
#undef NAME
}

// ---- x = orig + (x - orig) scale, after BiasNorm if there is a bias
static void bypass_job(void *arg, int c) {
    layer_t *L = arg;
    int d = L->d;
    FOR2(i, L->t, c) {
        int16_t *x = L->x + (size_t)i * d; const int16_t *o = L->orig + (size_t)i * d; float s = 1;
        if (L->bias) {
            float ms = 0;
            for (int j = 0; j < d; j++) { float v = x[j] * L->sx - L->bias[j]; ms += v * v; }
            s = L->norm / sqrtf(ms / d);
        }
        for (int j = 0; j < d; j++) x[j] = q16(o[j] + (x[j] * s - o[j]) * L->byp[j]);
    }
}
static void record(layer_t *L) {
    int m = 0;
    if (L->e->calibrate) for (size_t i = 0; i < (size_t)L->t * L->d; i++) { int v = L->x[i] < 0 ? -L->x[i] : L->x[i]; m = v > m ? v : m; }
    raise_to(L->e, 0, m * L->sx);
}
#ifndef ESP_PLATFORM
void (*encoder_trace)(int16_t *x, int n, float sx);  // the state after the front end and after every module
#define TRACE(x, n, sx) (encoder_trace ? encoder_trace(x, (int)(n), sx) : (void)0, 1)
#else
#define TRACE(x, n, sx) 1
#endif
#ifndef ESP_PLATFORM
// an image inside the front end: rows x row values, each row with a scale (or all with s1)
void (*encoder_front)(int stage, int8_t *y, int8_t *lo, int rows, int row, const float *s, float s1);
#define FRONT(...) (encoder_front ? encoder_front(__VA_ARGS__) : (void)0)
#else
#define FRONT(...) (void)0
#endif
static int layer(layer_t *L) {
    encoder_t *e = L->e;
    mark_t m = mark(e);
    size_t n = (size_t)L->t * L->d;
    int16_t *orig = slow(e, n * 2);
    L->a = slow(e, n); L->sa = fast(e, L->t * 4);
    if (!L->a || !L->sa || !orig) return 0;
    memcpy(orig, L->x, n * 2);
    L->orig = orig;
    if (!attention(L)) return 0;
#define THEN(f) if (!(f) || !TRACE(L->x, n, L->sx)) return 0
    THEN(feed_forward(L, "ff1a", "ff1b", L->slot + FF1));
    THEN(attend(L, "nla", "nlb", L->slot + NL, nonlin_job));
    THEN(attend(L, "sa1a", "sa1b", L->slot + SA1, values_job));
    THEN(convolution(L, 1));
    THEN(feed_forward(L, "ff2a", "ff2b", L->slot + FF2));
    record(L);
    mark_t m2 = mark(e);
    L->byp = floats(e, layer_entry(e, L->name, "mid")); L->bias = NULL;
    if (!L->byp) return 0;
    k_both(bypass_job, L);
    release(e, m2);
    THEN(1);
    THEN(attend(L, "sa2a", "sa2b", L->slot + SA2, values_job));
    THEN(convolution(L, 2));
    THEN(feed_forward(L, "ff3a", "ff3b", L->slot + FF3));
    record(L);
    L->byp = floats(e, layer_entry(e, L->name, "byp")); L->bias = floats(e, layer_entry(e, L->name, "norm"));
    const float *sc = floats(e, layer_entry(e, L->name, "scale"));
    if (!L->byp || !L->bias || !sc) return 0;
    L->norm = *sc;
    k_both(bypass_job, L);
    THEN(1);
    release(e, m);
    return 1;
}

// ---- front end: 3 convolutions, ConvNeXt, projection. The images have 15 bits (x * 128 + lo): with 8, the weak
// channels of the first convolution are lost and the encoder's input is only 13 dB above the error.
static inline void split15(int v, int8_t *hi, int8_t *lo) { v = clamp(v, -16192, 16192); *hi = (int8_t)((v + 64) >> 7); *lo = (int8_t)(v - *hi * 128); }
typedef struct { encoder_t *e; const lin_t *l; const int8_t *x, *lo; float sx; int f, cin, st, sf, pf, to, fo; int8_t *y, *ylo; int ys, y0; float scale, top[2]; int8_t *tile[2]; } conv_t;
static void conv_job(void *arg, int c) {  // y[i * ys + y0 + j * n] = swoosh_r(3 x 3 convolution)
    conv_t *p = arg;
    _Alignas(16) int8_t col[2][320] = {0};  // the low and the high parts
    ACC low[16];
    int cin = p->cin;
    const int16_t *tab = p->e->swoosh[1];
    float mul = p->y ? 128 / (2048 * p->scale) : 0;
    float v[16];
    for (int q = 0; q < p->l->n / 16; q++) panel(p->l, q, p->tile[c] + q * p->l->k * 16);
    FOR2(i, p->to, c) for (int j = 0; j < p->fo; j++) {
        // 3 taps of a row are 3 * cin neighbours
        int f0 = j * p->sf - p->pf, from = f0 < 0 ? 0 : f0, to = f0 + 3 > p->f ? p->f : f0 + 3;
        for (int s = 0; s < 2; s++) for (int a = 0; a < 3; a++) {
            const int8_t *x = (s ? p->x : p->lo) + ((size_t)(i * p->st + a) * p->f + from) * cin;
            int8_t *o = col[s] + a * 3 * cin;
            if (to - from == 3) memcpy(o, x, 3 * cin);
            else { memset(o, 0, 3 * cin); memcpy(o + (from - f0) * cin, x, (to - from) * cin); }
        }
        for (int q = 0; q < p->l->n / 16; q++) {
            const int8_t *w = p->tile[c] + q * p->l->k * 16;
            k_panel(col[0], w, low, (p->l->k + 31) / 32);
            row16(p->l, q, w, col[1], p->sx, v);
            for (int k = 0; k < 16; k++) v[k] += low[k] * (p->sx / 128 * p->l->s[q * 16 + k]);
            int n = p->l->n == 16 ? 8 : 16;  // the first one has 8 channels
            if (p->y) { size_t at = (size_t)i * p->ys + p->y0 + j * (p->l->n == 16 ? 8 : p->l->n) + q * 16; for (int k = 0; k < n; k++) split15(fround(swoosh_t(tab, v[k]) * mul), p->y + at + k, p->ylo + at + k); }
            else for (int k = 0; k < n; k++) p->top[c] = maxf(p->top[c], fabsf(swoosh_f(v[k], 1)));
        }
    }
}
static int conv(encoder_t *e, conv_t p, const char *name, int slot, int8_t *y, int8_t *ylo) {
    mark_t m = mark(e);
    lin_t l = matrix(e, find(e, name));
    tiles(e, p.tile, l.n * l.k);
    if (!l.n || !p.tile[1] || !y) return 0;
    p.e = e; p.l = &l;
    if (e->calibrate) { k_both(conv_job, &p); raise_to(e, slot, maxf(p.top[0], p.top[1])); }
    p.y = y; p.ylo = ylo; p.scale = scale_of(e, slot);
    k_both(conv_job, &p);
    release(e, m);
    return 1;
}
enum { FW = 19, C = 128, FP = FW + 6 };
typedef struct { encoder_t *e; const int8_t *x, *lo; float sx; int t; const lin_t *dw, *a, *b; int8_t *wd, *wa, *wb, *z; float *sz; int8_t *tmp[2]; } next_t;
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
static void next_job(void *arg, int c) {  // ConvNeXt of a time row, as int8 with one scale
    next_t *p = arg;
    encoder_t *e = p->e;
    ACC o[16];
    _Alignas(16) int8_t y[C + 32];
    int8_t *h = p->tmp[c];
    const int16_t *tab = e->swoosh[0];
    float v[384], *f = (float *)(h + 512);
    FOR2(i, p->t, c) {
        for (int j = 0; j < FW; j++) {
            for (int q = 0; q < C / 16; q++) {
                k_patch7(p->x + ((size_t)i * FP + j) * C + q * 16, p->wd + q * 49 * 16, o, C, FP * C);
                for (int k = 0; k < 16; k++) v[q * 16 + k] = o[k] * (p->sx * p->dw->s[q * 16 + k]) + p->dw->b[q * 16 + k];
            }
            float s = round8(v, y, C);
            for (int q = 0; q < p->a->n / 16; q++) {
                row16(p->a, q, p->wa + q * C * 16, y, s, v + q * 16);
                for (int k = q * 16; k < q * 16 + 16; k++) v[k] = swoosh_t(tab, v[k]) / 2048.0f;
            }
            s = round8(v, h, p->a->n);
            size_t at = ((size_t)(i + 3) * FP + j + 3) * C;
            const int8_t *r = p->x + at, *lo = p->lo + at;
            for (int q = 0; q < C / 16; q++) { row16(p->b, q, p->wb + q * p->b->k * 16, h, s, v); for (int k = 0; k < 16; k++) f[j * C + q * 16 + k] = v[k] + (r[q * 16 + k] * 128 + lo[q * 16 + k]) * (p->sx / 128); }
        }
        p->sz[i] = round8(f, p->z + (size_t)i * FW * C, FW * C);
    }
}
static int8_t *weights8(encoder_t *e, const lin_t *l) {
    size_t n = (size_t)l->n * l->k;
    int8_t *w = l->n ? fast(e, n) : NULL;
    return w ? memcpy(w, l->w, n) : NULL;
}
// Rows r0 to r1 of the front end's n (row r comes from features 2r to 2r + 6, and the ConvNeXt sees 3 rows around).
static int front_block(encoder_t *e, const float *feats, int n0, int r0, int r1, int16_t *x, int d0, float sx) {
    mark_t m = mark(e);
    int a0 = r0 > 3 ? r0 - 3 : 0, a1 = r1 + 3 < n0 ? r1 + 3 : n0, before = 3 - (r0 - a0);  // rows of zeros before the first
    int n = a1 - a0, t = 2 * n + 7, t0 = t - 2, t1 = n + 2, rows = r1 - r0;
    feats += (size_t)2 * a0 * 80;
    if (e->calibrate) for (int i = 0; i < t * 80; i++) raise_to(e, 1 + FEATS, fabsf(feats[i]));
    // the image the ConvNeXt reads: 3 rows and columns of zeros around
    size_t big = (size_t)(rows + 6) * FP * C;
    int8_t *x2 = slow(e, big), *l2 = slow(e, big);
    mark_t m2 = mark(e);
    int8_t *in = slow(e, t * 80), *lo = slow(e, t * 80), *x0 = slow(e, (size_t)t0 * 80 * 8), *l0 = slow(e, (size_t)t0 * 80 * 8), *x1 = slow(e, (size_t)t1 * 39 * 32), *l1 = slow(e, (size_t)t1 * 39 * 32);
    if (!x2 || !l2 || !in || !lo || !x0 || !l0 || !x1 || !l1) return 0;
    // room for twice what calibration met
    float s = 2 * scale_of(e, 1 + FEATS);
    for (int i = 0; i < t * 80; i++) split15(fround(feats[i] * 128 / s), in + i, lo + i);
    memset(x2, 0, big);
    memset(l2, 0, big);
    if (!conv(e, (conv_t){.x = in, .lo = lo, .sx = s, .f = 80, .cin = 1, .st = 1, .sf = 1, .pf = 1, .to = t0, .fo = 80, .ys = 640}, "c0", 1 + C0, x0, l0)) return 0;
    FRONT(0, x0, l0, t0, 640, NULL, scale_of(e, 1 + C0));
    if (!conv(e, (conv_t){.x = x0, .lo = l0, .sx = scale_of(e, 1 + C0), .f = 80, .cin = 8, .st = 2, .sf = 2, .to = t1, .fo = 39, .ys = 39 * 32}, "c1", 1 + C1, x1, l1)) return 0;
    FRONT(1, x1, l1, t1, 39 * 32, NULL, scale_of(e, 1 + C1));
    if (!conv(e, (conv_t){.x = x1, .lo = l1, .sx = scale_of(e, 1 + C1), .f = 39, .cin = 32, .st = 1, .sf = 2, .to = n, .fo = FW, .ys = FP * C, .y0 = (before * FP + 3) * C}, "c2", 1 + C2, x2, l2)) return 0;
    FRONT(2, x2, l2, rows + 6, FP * C, NULL, scale_of(e, 1 + C2));
    release(e, m2);
    n = rows;
    int8_t *z = slow(e, (size_t)n * FW * C);
    float *sz = fast(e, n * 4);
    m2 = mark(e);
    lin_t dw = matrix(e, find(e, "dw")), a = matrix(e, find(e, "pw1")), b = matrix(e, find(e, "pw2"));
    if (!z || !dw.n || !a.n || !b.n) return 0;
    // the 49 taps, padded to 64 in the image
    int8_t *wd = fast(e, 49 * C);
    next_t p = {.e = e, .x = x2, .lo = l2, .sx = scale_of(e, 1 + C2), .t = n, .dw = &dw, .a = &a, .b = &b, .z = z, .sz = sz, .wd = wd, .wa = weights8(e, &a), .wb = weights8(e, &b)};
    for (int c = 0; c < 2; c++) p.tmp[c] = fast(e, 512 + FW * C * 4);
    if (!wd || !p.wa || !p.wb || !p.tmp[1]) return 0;
    for (int q = 0; q < C / 16; q++) memcpy(wd + q * 49 * 16, dw.w + (size_t)q * dw.k * 16, 49 * 16);
    k_both(next_job, &p);
    release(e, m2);
    FRONT(3, z, NULL, n, FW * C, sz, 0);
    lin_t out = matrix(e, find(e, "emb"));
    apply_t q = {.e = e, .l = &out, .a = z, .sa = sz, .t = n, .ys = d0};
    tiles(e, q.tile, out.k * 16);
    float *y = q.y = slow(e, (size_t)n * d0 * 4), *nb = floats(e, find(e, "emb.norm")), *ns = floats(e, find(e, "emb.scale")), *lang = floats(e, find(e, "lang"));
    if (!out.n || !y || !nb || !ns || !lang || !q.tile[1]) return 0;
    k_both(apply_job, &q);
    for (int i = 0; i < n; i++, y += d0, x += d0) {
        float ms = 0;
        for (int j = 0; j < d0; j++) ms += (y[j] - nb[j]) * (y[j] - nb[j]);
        ms = *ns / sqrtf(ms / d0);
        for (int j = 0; j < d0; j++) x[j] = q16((y[j] * ms + lang[j]) / sx);
    }
    release(e, m);
    return 1;
}
// features to x (n x d0)
static int front_end(encoder_t *e, const float *feats, int n, int16_t *x, int d0, float sx) {
    for (int r = 0; r < n; r += e->block)
        if (!front_block(e, feats, n, r, r + e->block < n ? r + e->block : n, x + (size_t)r * d0, d0, sx)) return 0;
    return 1;
}

// ---- the whole encoder
static void encode_positions(int8_t *pe, int t) {  // CompactRelPositionalEncoding, 48 values
    float cl = sqrtf(48), ls = 48 / (2 * 3.14159265f);
    for (int n = 0; n < 2 * t - 1; n++, pe += 64) {
        float v = (float)(n - (t - 1)), xc = cl * (v < 0 ? -1.0f : 1.0f) * (logf(fabsf(v) + cl) - logf(cl)), a = atanf(xc / ls);
        for (int f = 0; f < 24; f++) { pe[2 * f] = q8(127 * cosf(a * (f + 1))); pe[2 * f + 1] = q8(127 * sinf(a * (f + 1))); }
        pe[47] = 127;
        memset(pe + 48, 0, 16);
    }
}
int encoder_run(encoder_t *e, const float *feats, int t, float *out) {
    const entry_t *ce = find(e, "config");
    float cfg[32];
    if (!ce || ce->n > 32 || t < 9) return 0;
    memcpy(cfg, k_image(ce->off, ce->n * 4), ce->n * 4);
    int ns = (int)cfg[0], n = ((t - 2 - 3) / 2 + 1) - 2, dim = 0, first = 0, total = 0;
    e->fast.at = e->slow.at = 0;
    float sx = (e->calibrate ? 256.0f : 2 * e->calib[0]) / 32767;  // the residual state: twice what calibration met
    for (int s = 0; s < ns; s++) total = (int)cfg[1 + s * 5] > total ? (int)cfg[1 + s * 5] : total;
    int16_t *full = slow(e, (size_t)n * total * 2), *x = slow(e, (size_t)n * total * 2);
    if (!full || !x) return 0;
    if (!front_end(e, feats, n, x, (int)cfg[1], sx)) return 0;
    dim = (int)cfg[1];
    (void)TRACE(x, n * dim, sx);
    for (int s = 0; s < ns; s++) {
        int d = (int)cfg[1 + s * 5], nl = (int)cfg[2 + s * 5], ds = (int)cfg[3 + s * 5], h = (int)cfg[4 + s * 5], k = (int)cfg[5 + s * 5], st = (n + ds - 1) / ds;
        mark_t m = mark(e);
        if (d > dim) for (int i = n - 1; i >= 0; i--) { memmove(x + (size_t)i * d, x + (size_t)i * dim, dim * 2); memset(x + (size_t)i * d + dim, 0, (d - dim) * 2); }
        else if (d < dim) for (int i = 0; i < n; i++) memmove(x + (size_t)i * d, x + (size_t)i * dim, d * 2);
        dim = d;
        int16_t *y = x;
        char name[8];
        if (ds > 1) {
            y = slow(e, (size_t)st * d * 2);
            snprintf(name, sizeof name, "%d.down", s);
            const float *w = floats(e, find(e, name));
            if (!y || !w) return 0;
            for (int i = 0; i < st; i++) for (int j = 0; j < d; j++) {
                float v = 0;
                for (int q = 0; q < ds; q++) v += w[q] * x[(size_t)(i * ds + q < n ? i * ds + q : n - 1) * d + j];
                y[(size_t)i * d + j] = q16(v);
            }
        }
        layer_t L = {.e = e, .t = st, .tp = (st + 31) & ~31, .d = d, .h = h, .k = k, .sx = sx, .x = y, .np = 2 * st - 1};
        int8_t *pe = slow(e, (size_t)L.np * 64);
        if (!pe) return 0;
        encode_positions(pe, st);
        L.pe = pe;
        for (int l = 0; l < nl; l++, first++) {
            snprintf(L.name, sizeof L.name, "%d.%d", s, l);
            L.slot = 1 + ENC_FRONT + first * ENC_SLOTS;
            if (!layer(&L)) return 0;
        }
        if (ds > 1) {
            snprintf(name, sizeof name, "%d.comb", s);
            const float *w = floats(e, find(e, name));
            if (!w) return 0;
            for (int i = 0; i < n; i++) for (int j = 0; j < d; j++) { int o = x[(size_t)i * d + j]; x[(size_t)i * d + j] = q16(o + (y[(size_t)(i / ds) * d + j] - o) * w[j]); }
        }
        // the output: this stack's channels, over those of the earlier ones
        for (int i = 0; i < n; i++) memcpy(full + (size_t)i * total, x + (size_t)i * d, d * 2);
        release(e, m);
    }
    const float *w = floats(e, find(e, "down"));
    if (!w) return 0;
    for (int i = 0; i < (n + 1) / 2; i++) for (int j = 0; j < total; j++) {
        const int16_t *a = full + (size_t)2 * i * total + j, *b = 2 * i + 1 < n ? a + total : a;
        *out++ = (w[0] * *a + w[1] * *b) * sx;
    }
    return (n + 1) / 2;
}

const char *encoder_init(encoder_t *e, void *pf, size_t nf, void *ps, size_t ns) {
    memset(e, 0, sizeof *e);
    const uint8_t *head = k_image(0, 16);
    if (memcmp(head, "TZE1", 4)) return "not a packed model";
    e->entries = ((const int *)head)[1];
    size_t nd = (e->entries * sizeof(entry_t) + 63) & ~(size_t)63;
    if (nd > ns) return "too little memory";
    e->dir = memcpy(ps, k_image(16, (uint32_t)nd), e->entries * sizeof(entry_t));
    ps = (uint8_t *)ps + nd; ns -= nd;
    e->block = 128;
    e->fast.p = pf; e->fast.size = nf; e->slow.p = ps; e->slow.size = ns;
    const entry_t *c = find(e, "calib");
    if (c && c->n == ENC_CALIB) memcpy(e->calib, k_image(c->off, sizeof e->calib), sizeof e->calib);
    else if (c) return "calibration of another version";
    for (int i = 0; i <= 1024; i++) { e->tanh_[i] = tanhf((i - 512) / 128.0f); e->sigm[i] = 1 / (1 + expf(-(i - 512) / 64.0f)); }
    for (int r = 0; r < 2; r++) for (int i = 0; i < 4096; i++) e->swoosh[r][i] = q16(2048 * swoosh_f((i - 2048) / 128.0f, r));
    for (int i = 0; i <= 640; i++) { e->e8[i] = (uint8_t)lrintf(127 * expf(-i / 64.0f)); e->e16[i] = (uint16_t)lrintf(65535 * expf(-i / 64.0f)); }
    return NULL;
}
int encoder_crc(encoder_t *e, int i, uint32_t *hash, uint32_t *crc) {
    const entry_t *t = (const entry_t *)e->dir + i;
    if (i >= e->entries) return 0;
    *hash = 0;
    if (t->kind != LIN4) return 1;
    e->slow.at = e->fast.at = 0;
    const uint8_t *q = codes(e, t);
    uint32_t c = ~0u;
    if (!q) return 0;
    for (size_t n = (size_t)t->n * t->k / 2; n--; q++) { c ^= *q; for (int b = 0; b < 8; b++) c = c >> 1 ^ (0xedb88320u & (0u - (c & 1))); }
    *hash = t->hash; *crc = ~c;
    return 1;
}
