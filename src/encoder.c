#include "parts.h"

#ifdef ENCODER_TIMES
#include "esp_timer.h"
// where the time goes: every parallel job, and what one core does before it
static struct { const char *name; int64_t us, before; int calls; } times[40];
static int64_t last_end;
uint32_t k_cycles[2][8];
void timed(const char *name, void (*f)(void *, int), void *arg) {
    int i = 0;
    int64_t t = esp_timer_get_time();
    (k_both)(f, arg);
    while (times[i].name && times[i].name != name) i++;
    int64_t end = esp_timer_get_time();
    times[i].name = name; times[i].us += end - t; times[i].calls++;
    if (last_end) times[i].before += t - last_end;
    last_end = end;
}
void encoder_times(void) {
    for (int i = 0; i < 40 && times[i].name; i++) { printf("  %-14s %6.0f ms %4d calls, %5.0f ms before\n", times[i].name, times[i].us / 1e3, times[i].calls, times[i].before / 1e3); times[i].us = times[i].before = times[i].calls = 0; }
    last_end = 0;
    for (int c = 0; c < 2; c++) { printf("  core %d, ms: add: weights %.0f, scales %.0f, rows %.0f; map: %.0f, %.0f, %.0f\n", c, k_cycles[c][0] / 24e4, k_cycles[c][1] / 24e4, k_cycles[c][2] / 24e4, k_cycles[c][3] / 24e4, k_cycles[c][4] / 24e4, k_cycles[c][5] / 24e4); }
    memset(k_cycles, 0, sizeof k_cycles);
}
#endif

// ---- one layer
typedef struct {
    encoder_t *e; char name[24]; int slot, t, tp, d, h, k; float sx;  // tp: t rounded up to 32
    int16_t *x; int8_t *a, *far; float *sa; // the residual state and its int8 rows (far: their place in slow memory)
    int8_t *w; float *ws;                   // attention weights h x t x tp, scale of each row
    const int8_t *pe; int np;               // position encodings 2t - 1 x 64
    lin_t in, pos;
    int8_t *tile[2], *q, *key, *v, *g, *y; float *sq, *sk, *pq, *pt, *gs, *buf[2], scale, top[2];
    int part;
    int8_t *sig; k_row_t *rows; float unit, smax;  // of the gates
    int8_t *dw, *chunk; float *dws, *dwb, *chs, *chb, *edges; const uint8_t *edge;  // edge: int4 codes, a scale for 64
    const int16_t *orig; const float *byp, *bias; float norm;
} layer_t;

static void rows8_job(void *arg, int c) {
    layer_t *L = arg;
    FOR2(i, L->t, c) {
        L->sa[i] = k_round8(L->x + (size_t)i * L->d, L->a + (size_t)i * L->d, L->d) * L->sx;
    }
}
// x as int8. Every panel of weights reads all of it, and the weights push it out of the cache: into fast memory if it fits.
static void rows8(layer_t *L) {
    int8_t *a = only_fast(L->e, (size_t)L->t * L->d);
    L->a = a ? a : L->far;
    k_both(rows8_job, L);
}
static apply_t from_x(layer_t *L, const lin_t *l) { apply_t p = {.e = L->e, .l = l, .a = L->a, .sa = L->sa, .t = L->t, .tile = {L->tile[0], L->tile[1]}}; return p; }
// x += l a, the rows of a with one scale
static void add_out(layer_t *L, const lin_t *l, const int8_t *a, float sa, int t0, int t) {
    apply_t p = {.e = L->e, .l = l, .a = a, .sa1 = sa, .t = t, .tile = {L->tile[0], L->tile[1]}, .x = L->x + (size_t)t0 * L->d, .unit = 1 / L->sx, .smax = largest_scale(l)};
    k_row_t r = row_scale(row_unit(p.smax, p.unit) * sa);
    p.rows = &r;
    k_both(add_job, &p);
}

// swoosh in the scale of the result, for values in steps of 1 / unit
typedef struct { const int16_t *swoosh; int8_t *tab; float unit, mul; } table_t;
static void table_job(void *arg, int c) { const table_t *p = arg; FOR2(i, 4096, c) p->tab[i] = swoosh8(p->swoosh, (i - 2048) / p->unit, p->mul); }
static void swoosh_table(encoder_t *e, int8_t *tab, float unit, float scale) { table_t p = {e->swoosh[0], tab, unit, swoosh_mul(scale)}; k_both(table_job, &p); }

static int feed_forward(layer_t *L, const char *a, const char *b, int slot) {
    encoder_t *e = L->e;
    mark_t m = mark(e);
    const entry_t *ea = layer_entry(e, L->name, a), *eb = layer_entry(e, L->name, b);
    if (!ea || !eb) return 0;
    near_(ea);
    // all rows at once if the hidden values fit in fast memory; else the codes are kept in slow memory, for every block
    size_t rest = 2 * 8192 + 4 * 4 * 512 + 4096 + (size_t)L->t * 8 + ((size_t)ea->n + eb->n) * 8 + ((size_t)ea->n * ea->k + (size_t)eb->n * eb->k) / 64 + 2 * 16 * (eb->k > ea->k ? eb->k : ea->k) + 1024;
    int once = e->fast.at + e->fast.top + rest + (size_t)L->t * eb->k <= e->fast.size;
    lin_t in, out;
    open_two(e, ea, eb, once, &in, &out);
    tiles(e, L->tile, (out.k > in.k ? out.k : in.k) * 16);
    // swoosh in the scale of h, for values in steps of 1 / unit
    float smax = largest_scale(&in), unit = 128;
    int8_t *tab = fast(e, 4096);
    k_row_t *rows = fast(e, L->t * sizeof *rows);
    if (!tab || !rows || !in.n) return 0;
    // as many rows at a time as fit in fast memory: the weights are unpacked again for every block
    int room = e->fast.at + e->fast.top + 128 < e->fast.size ? (int)((e->fast.size - e->fast.top - e->fast.at - 128) / out.k) : 0, rb = room < 64 ? 64 : room < L->t ? room : L->t;
    int8_t *near = NULL;  // the block's inputs
    if (rb < L->t && (rb = room * out.k / (out.k + L->d)) >= 32) near = only_fast(e, (size_t)rb * L->d);
    else if (rb < 64) rb = 64;
    int8_t *h = fast(e, (size_t)rb * out.k);
    if (!in.n || !out.n || !L->tile[1] || !h) return 0;
    if (in.n != out.k) memset(h, 0, (size_t)rb * out.k);
    rows8(L);
    for (int pass = !e->calibrate; pass < 2; pass++) {  // the scale is that of the whole segment
        if (pass) {
            float scale = scale_of(e, slot);
            while (unit > 1 && 2047 / unit * 0.92f < scale * 127 + 0.1f) unit /= 2;
            swoosh_table(e, tab, unit, scale);
            for (int i = 0; i < L->t; i++) rows[i] = row_scale(row_unit(smax, unit) * L->sa[i]);
        }
        for (int t = 0; t < L->t; t += rb) {
            apply_t p = from_x(L, &in);
            p.a += (size_t)t * L->d; p.sa += t; p.t = L->t - t < rb ? L->t - t : rb;
            if (near) p.a = memcpy(near, p.a, (size_t)p.t * L->d);
            if (!pass) { k_both(apply_job, &p); raise_to(e, slot, maxf(p.top[0], p.top[1])); continue; }
            p.h = h; p.hs = out.k; p.scale = scale_of(e, slot); p.rows = rows + t; p.mid = tab + 2048; p.unit = unit; p.smax = smax;
            k_both(map_job, &p);
            add_out(L, &out, h, p.scale, t, p.t);
        }
    }
    release(e, m);
    return 1;
}

static void keys_job(void *arg, int c) {
    layer_t *L = arg;
    int8_t *t0 = L->tile[c], *t1 = t0 + L->d * 16;
    float v[32];
    rewind_(&L->in, c); rewind_(&L->pos, c);
    FOR2(hh, L->h, c) for (int key = 0; key < 2; key++) {
        int p = (key * L->h + hh) * 2;
        panel(&L->in, p, t0, c); panel(&L->in, p + 1, t1, c);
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
        panel(&L->in, L->h * 4 + p, t0, c);
        for (int i = 0; i < L->t; i++) row16(&L->in, L->h * 4 + p, t0, L->a + (size_t)i * L->d, L->sa[i], L->pq + i * L->h * 4 + p * 16);
        panel(&L->pos, p, t0, c);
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
    near_(layer_entry(e, L->name, "att"));
    open_two(e, layer_entry(e, L->name, "att"), layer_entry(e, L->name, "pos"), 1, &L->in, &L->pos);
    L->q = fast(e, h * t * 32); L->key = fast(e, h * L->tp * 32); L->sq = fast(e, h * t * 4); L->sk = fast(e, h * L->tp * 4);
    L->pt = fast(e, (size_t)h * 4 * L->np * 4); L->pq = slow(e, h * t * 16);
    mark_t m2 = mark(e);
    tiles(e, L->tile, L->d * 32);
    if (!L->ws || !L->in.n || !L->pos.n || !L->pq || !L->pt || !L->tile[1]) return 0;
    memset(L->key, 0, h * L->tp * 32);
    rows8(L);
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
    rewind_(&L->in, c);
    FOR2(hh, L->h, c) {
        panel(&L->in, hh, L->tile[c], c);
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
    rewind_(&L->in, c);
    FOR2(p, np, c) {
        panel(&L->in, p, t0, c); panel(&L->in, p + np, t1, c);
        for (int i = 0; i < t; i++) {
            const int8_t *x = L->a + (size_t)i * L->d;
            row16(&L->in, p, t0, x, L->sa[i], a); row16(&L->in, p + np, t1, x, L->sa[i], b);
            for (int j = 0; j < 16; j++) f[i * 16 + j] = b[j] * tanh_t(L->e, a[j]);
        }
        columns8(f, v, t, L->tp, s);
        panel(&L->in, p + 2 * np, t0, c);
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
    near_(layer_entry(e, L->name, a));
    lin_t out;
    open_two(e, layer_entry(e, L->name, a), layer_entry(e, L->name, b), 1, &L->in, &out);
    tiles(e, L->tile, (2 * L->d > out.k ? 2 * L->d : out.k) * 16);
    int8_t *y = fast(e, (size_t)L->t * out.k);
    mark_t m2 = mark(e);
    L->v = fast(e, 2 * L->tp * 16);
    for (int c = 0; c < 2; c++) L->buf[c] = fast(e, L->t * 64);
    if (!L->in.n || !out.n || !y || !L->buf[1]) return 0;
    memset(y, 0, (size_t)L->t * out.k);
    L->part = out.k;
    rows8(L);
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
    int d = L->d, np = d / 16, t = L->t;
    int8_t *t0 = L->tile[c], *t1 = t0 + d * 16;
    int16_t *a = (int16_t *)L->buf[c];
    int8_t *g = (int8_t *)(a + t * 16);
    _Alignas(16) int16_t lo[16], hi[16], mul[16];
    k_out_t o;
    rewind_(&L->in, c);
    FOR2(p, np, c) {
        panel(&L->in, p, t0, c); panel(&L->in, p + np, t1, c);
        memset(a, 0, t * 32);
        out16(&o, &L->in, p, L->unit, L->smax);
        k_add_rows(L->a, t0, d / 32, &o, L->rows, 1, t, a, 16);
        out16(&o, &L->in, p + np, 128, L->smax);
        k_map_rows(L->a, t1, d / 32, &o, L->rows + t, 1, t, g, 16, L->sig + 2048);
        k_gate(a, g, t, lo, hi);
        int m[16], top = 1, least = 32767, sar = 0;
        for (int j = 0; j < 16; j++) { m[j] = -lo[j] > hi[j] ? -lo[j] : hi[j]; top = m[j] > top ? m[j] : top; }
        for (int j = 0; j < 16; j++) { if (m[j] < top / 2048 + 1) m[j] = top / 2048 + 1; least = m[j] < least ? m[j] : least; }
        while ((32512 << (sar + 1)) / least <= 32767) sar++;
        for (int j = 0; j < 16; j++) { mul[j] = (int16_t)((32512 << sar) / m[j]); L->gs[p * 16 + j] = 256.0f * (1 << sar) / mul[j] * (128 / 127.0f) / L->unit; }
        k_columns8(a, mul, sar, t, L->g + (size_t)(L->k / 2) * d + p * 16, d);
    }
}
// Both kernels of the module as one (the causal one ends at the centre of the other); at the ends of the segment the
// second one is scaled, so there it is computed once more on its own.
static float edge(const layer_t *L, size_t at) { return ((L->edge[at / 2] >> (at & 1) * 4 & 15) - 8) * L->edges[at / 64]; }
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
                    size_t ed = (size_t)(p * 16 + j) * k;
                    v[j] += (o2[j] * s2[j] + b2[j]) * ((l >= 0 ? edge(L, ed + l) : 0) + (r >= 0 ? edge(L, (size_t)d * k + ed + r) : 0));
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
static void kernel8(const float *w, int k, int8_t *q, float *s) {  // one channel into its lane
    float m = 1e-9f;
    for (int u = 0; u < k; u++) m = maxf(m, fabsf(w[u]));
    for (int u = 0; u < k; u++) q[u * 16] = (int8_t)fround(w[u] * 127 / m);
    *s = m / 127 / K_ONE;
}
typedef struct { layer_t *L; const entry_t *ec, *eh; const uint8_t *qc, *qh; } prepare_t;
static void prepare_job(void *arg, int core) {
    const prepare_t *p = arg;
    layer_t *L = p->L;
    int d = L->d, k = L->k, half = k / 2 + 1;
    FOR2(c, d, core) {
        float w[64], w2[64];
        size_t at = (size_t)(c / 16) * k * 16 + c % 16;
        row4(p->eh, p->qh, c, k, w); row4(p->ec, p->qc, c, half, w2);
        kernel8(w, k, L->chunk + at, L->chs + c);
        for (int u = 0; u < half; u++) w[u] += w2[u];
        kernel8(w, k, L->dw + at, L->dws + c);
        L->dwb[c] += L->chb[c];
    }
}
static int convolution(layer_t *L, int n) {
    encoder_t *e = L->e;
    mark_t m = mark(e);
    char s[24];
    int d = L->d, k = L->k, slot = L->slot + (n == 1 ? CV1 : CV2);
#define NAME(x) (snprintf(s, sizeof s, "cv%d%s", n, x), layer_entry(e, L->name, s))
    L->g = fast(e, (size_t)(L->t + k) * d);
    L->gs = fast(e, d * 4);
    if (!L->gs || !L->g) return 0;
    memset(L->g, 0, (size_t)(L->t + k) * d);
    mark_t m2 = mark(e);
    near_(NAME("a"));
    L->in = direct(e, NAME("a"));
    tiles(e, L->tile, d * 32);
    for (int c = 0; c < 2; c++) L->buf[c] = fast(e, L->t * 64);
    if (!L->in.n || !L->tile[1] || !L->buf[1]) return 0;
    L->sig = e->sig; L->rows = fast(e, 2 * L->t * sizeof(k_row_t));
    if (!L->rows) return 0;
    rows8(L);
    float top = 1e-9f;
    for (int i = 0; i < L->t; i++) top = maxf(top, L->sa[i]);
    // 16 bits hold any sum; the bias, too
    L->smax = largest_scale(&L->in); L->unit = 1 / row_unit(L->smax, top);
    for (int i = 0; i < L->t; i++) { L->rows[i] = row_scale(row_unit(L->smax, L->unit) * L->sa[i]); L->rows[L->t + i] = row_scale(row_unit(L->smax, 128) * L->sa[i]); }
    k_both(gate_job, L);
    release(e, m2);

    int8_t *y = fast(e, (size_t)L->t * d);
    m2 = mark(e);
    const entry_t *ec = NAME(".causal"), *eh = NAME(".chunk"), *ee = NAME(".edge"), *bc = NAME(".causal.b"), *bh = NAME(".chunk.b");
    if (!y || !ec || !eh || !ee || !bc || !bh) return 0;
    // both kernels, their scales and biases in one block, and the codes of the edges
    size_t dk = (size_t)d * k, block = 2 * dk + 4 * d * 4;
    int kept = ENC_KEPT + (L->slot - 1 - ENC_FRONT) / ENC_SLOTS * 2 + n - 1;
    L->dw = fast(e, block); L->edges = fast(e, dk / 32 * 4);
    if (!L->dw || !L->edges) return 0;
    L->chunk = L->dw + dk; L->dws = (float *)(L->chunk + dk); L->chs = L->dws + d; L->dwb = L->chs + d; L->chb = L->dwb + d;
    L->edge = e->kept[kept];
    if (L->edge) memcpy(L->dw, L->edge + dk, block);
    else {
        const uint8_t *qc = codes(e, ec, NULL), *qh = codes(e, eh, NULL), *qe = codes(e, ee, NULL);
        float *b1 = floats(e, bc), *b2 = floats(e, bh);
        if (!qe || !b1 || !b2) return 0;
        memcpy(L->dwb, b1, d * 4); memcpy(L->chb, b2, d * 4);
        // the image's window must not move under both cores
        near_(ec);
        prepare_t pr = {L, ec, eh, qc, qh};
        k_both(prepare_job, &pr);
        uint8_t *to = keep(e, kept, dk + block);
        if (to) { memcpy(to, qe, dk); memcpy(to + dk, L->dw, block); }
        L->edge = qe;
    }
    halves(ee->s, L->edges, (int)(dk / 32));
    for (int c = 0; c < d; c++) { L->dws[c] *= L->gs[c]; L->chs[c] *= L->gs[c]; }
    if (e->calibrate) { L->y = NULL; L->top[0] = L->top[1] = 0; k_both(depthwise_job, L); raise_to(e, slot, maxf(L->top[0], L->top[1])); }
    L->y = y; L->scale = scale_of(e, slot);
    k_both(depthwise_job, L);
    release(e, m2);
    near_(NAME("b"));
    lin_t out = direct(e, NAME("b"));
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
// an image inside the front end: rows x row values, each row with a scale (or all with s1)
void (*encoder_front)(int stage, int8_t *y, int8_t *lo, int rows, int row, const float *s, float s1);
#define TRACE(x, n, sx) (state16(x, (int)(n), sx), encoder_trace ? encoder_trace(x, (int)(n), sx) : (void)0, 1)
#define FRONT(...) (state8(__VA_ARGS__), encoder_front ? encoder_front(__VA_ARGS__) : (void)0)
#else
#define TRACE(x, n, sx) (state16(x, (int)(n), sx), 1)
#define FRONT(...) state8(__VA_ARGS__)
#endif
// To compare the board with the PC (tools/states.py): the energy of a state and its sums with 16 patterns of random signs
int encoder_states;
typedef struct { uint32_t r; double e, p[16]; int n; } state_t;
static void state_add(state_t *s, float v) {
    s->r ^= s->r << 13; s->r ^= s->r >> 17; s->r ^= s->r << 5;
    s->e += (double)v * v; s->n++;
    for (int i = 0; i < 16; i++) s->p[i] += s->r >> (i + 8) & 1 ? v : -v;
}
static void state_print(const state_t *s, const char *what) {
    static int k;
    printf("state %d %s %d %.7g", k++, what, s->n, s->e);
    for (int i = 0; i < 16; i++) printf(" %.7g", s->p[i]);
    printf("\n");
}
static void state16(const int16_t *x, int n, float sx) {
    if (!encoder_states) return;
    state_t s = {.r = 1};
    for (int i = 0; i < n; i++) state_add(&s, x[i] * sx);
    state_print(&s, "layers");
}
static void state8(int stage, const int8_t *y, const int8_t *lo, int rows, int row, const float *sr, float s1) {
    if (!encoder_states) return;
    state_t s = {.r = 1};
    for (int i = 0; i < rows; i++) for (int j = 0; j < row; j++) state_add(&s, (y[(size_t)i * row + j] + (lo ? lo[(size_t)i * row + j] / 128.0f : 0)) * (sr ? sr[i] : s1));
    state_print(&s, stage == 3 ? "convnext" : "conv");
}
void state_floats(const char *what, const float *x, int n) {
    if (!encoder_states) return;
    state_t s = {.r = 1};
    for (int i = 0; i < n; i++) state_add(&s, x[i]);
    state_print(&s, what);
}
static int layer(layer_t *L) {
    encoder_t *e = L->e;
    mark_t m = mark(e);
    size_t n = (size_t)L->t * L->d;
    int16_t *orig = slow(e, n * 2);
    L->far = slow(e, n); L->sa = fast(e, L->t * 4);
    if (!L->far || !L->sa || !orig) return 0;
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
typedef struct { encoder_t *e; const lin_t *l; const int8_t *x, *lo; float sx; int f, cin, st, sf, pf, to, fo; int8_t *y, *ylo; int ys, y0; float scale, top[2]; int8_t *tile[2], *col[2]; k_out_t *o[2]; k_row_t rows[2]; int8_t *hi8, *lo8; float unit, smax; } conv_t;
static void conv_job(void *arg, int c) {  // y[i * ys + y0 + j * n] = swoosh_r(3 x 3 convolution)
    conv_t *p = arg;
    int cin = p->cin, np = p->l->n / 16, n = p->l->n == 16 ? 8 : 16, k = p->l->k;  // the first one has 8 channels
    k_out_t *o = p->o[c];
    // the 3 taps of all places of a row, the low and the high parts, and a panel's sums
    int8_t *col[2] = {p->col[c], p->col[c] + (size_t)p->fo * k + 32};
    int16_t *v = (int16_t *)(col[1] + (size_t)p->fo * k + 32);
    memset(col[0], 0, 2 * ((size_t)p->fo * k + 32));
    if (p->y) for (int q = 0; q < np; q++) { out16(o + q, p->l, q, p->unit, p->smax); o[np + q] = o[q]; memset(o[np + q].b, 0, 32); }
    for (int q = 0; q < np; q++) panel(p->l, q, p->tile[c] + q * k * 16, c);
    FOR2(i, p->to, c) {
        for (int s = 0; s < 2; s++) for (int a = 0; a < 3; a++) {
            const int8_t *x = (s ? p->x : p->lo) + (size_t)(i * p->st + a) * p->f * cin;
            int8_t *to8 = col[s] + a * 3 * cin;
            for (int j = 0; j < p->fo; j++, to8 += k) {
                // 3 taps of a row are 3 * cin neighbours
                int f0 = j * p->sf - p->pf, from = f0 < 0 ? 0 : f0, to = f0 + 3 > p->f ? p->f : f0 + 3;
                if (to - from != 3) { memset(to8, 0, 3 * cin); memcpy(to8 + (from - f0) * cin, x + from * cin, (to - from) * cin); }
                else if (cin == 1) { to8[0] = x[f0]; to8[1] = x[f0 + 1]; to8[2] = x[f0 + 2]; }
                else memcpy(to8, x + f0 * cin, 3 * cin);
            }
        }
        for (int q = 0; q < np; q++) {
            const int8_t *w = p->tile[c] + q * k * 16;
            if (p->y) {
                size_t at = (size_t)i * p->ys + p->y0 + q * 16;
                memset(v, 0, (size_t)p->fo * 32);
                k_add_rows(col[0], w, k / 32, o + np + q, p->rows + 1, 0, p->fo, v, 16);
                k_add_rows(col[1], w, k / 32, o + q, p->rows, 0, p->fo, v, 16);
                const int16_t *u = v;
                for (int j = 0; j < p->fo; j++, u += 16, at += np == 1 ? 8 : p->l->n) {
                    int8_t *y = p->y + at, *lo = p->ylo + at;
                    for (int m = 0; m < n; m++) { int z = u[m] < -2048 ? -2048 : u[m] > 2047 ? 2047 : u[m]; y[m] = p->hi8[2048 + z]; lo[m] = p->lo8[2048 + z]; }
                }
            } else for (int j = 0; j < p->fo; j++) {
                float f[16];
                row16(p->l, q, w, col[1] + (size_t)j * k, p->sx, f);
                for (int m = 0; m < n; m++) p->top[c] = maxf(p->top[c], fabsf(swoosh_f(f[m], 1)));
            }
        }
    }
}
static int conv(encoder_t *e, conv_t p, const char *name, int slot, int8_t *y, int8_t *ylo) {
    mark_t m = mark(e);
    lin_t l = matrix(e, find(e, name));
    tiles(e, p.tile, l.n * l.k); tiles(e, p.col, 2 * ((size_t)p.fo * l.k + 32) + p.fo * 32);
    if (!l.n || !p.tile[1] || !y) return 0;
    p.e = e; p.l = &l;
    if (e->calibrate) { k_both(conv_job, &p); raise_to(e, slot, maxf(p.top[0], p.top[1])); }
    p.y = y; p.ylo = ylo; p.scale = scale_of(e, slot);
    // swoosh by tables of its two parts, for values in steps of 1 / unit
    p.unit = 64; p.smax = largest_scale(&l);
    p.hi8 = fast(e, 4096); p.lo8 = fast(e, 4096);
    for (int c = 0; c < 2; c++) p.o[c] = fast(e, 2 * (l.n / 16) * sizeof(k_out_t));
    if (!p.o[1] || !p.lo8) return 0;
    for (int i = 0; i < 4096; i++) split15(fround(swoosh_t(e->swoosh[1], (i - 2048) / p.unit) * (128 / (2048 * p.scale))), p.hi8 + i, p.lo8 + i);
    p.rows[0] = row_scale(row_unit(p.smax, p.unit) * p.sx); p.rows[1] = row_scale(row_unit(p.smax, p.unit) * p.sx / 128);
    k_both(conv_job, &p);
    release(e, m);
    return 1;
}
enum { FW = 19, C = 128, FP = FW + 6 };
typedef struct { encoder_t *e; const int8_t *x, *lo; float sx; int t; const lin_t *dw, *a, *b; int8_t *wd, *wa, *wb, *z; float *sz; int8_t *tmp[2]; int8_t *tab; float smax, unit, scale, top[2]; k_row_t rb; k_out_t *oa, *ob; } next_t;
static void next_job(void *arg, int c) {  // ConvNeXt of a time row, as int8 with one scale
    next_t *p = arg;
    encoder_t *e = p->e;
    ACC o[16];
    int na = p->a->n, ka = p->a->k, kb = p->b->k;
    int8_t *y = p->tmp[c], *h = y + FW * ka + 64;
    int16_t *f = (int16_t *)(h + FW * kb + 64);
    float v[384];
    k_row_t rows[FW];
    memset(y, 0, FW * ka);
    k_out_t o1;
    FOR2(i, p->t, c) {
        for (int j = 0; j < FW; j++) {
            for (int q = 0; q < C / 16; q++) {
                k_patch7(p->x + ((size_t)i * FP + j) * C + q * 16, p->wd + q * 49 * 16, o, C, FP * C);
                for (int k = 0; k < 16; k++) v[q * 16 + k] = o[k] * (p->sx * p->dw->s[q * 16 + k]) + p->dw->b[q * 16 + k];
            }
            float s = round8(v, y + j * ka, C);
            if (e->calibrate) for (int q = 0; q < na / 16; q++) { row16(p->a, q, p->wa + q * ka * 16, y + j * ka, s, v); for (int k = 0; k < 16; k++) p->top[c] = maxf(p->top[c], fabsf(swoosh_f(v[k], 0))); }
            rows[j] = row_scale(row_unit(p->smax, p->unit) * s);
        }
        if (e->calibrate == 2) continue;
        for (int q = 0; q < na / 16; q++) { o1 = p->oa[q]; k_map_rows(y, p->wa + q * ka * 16, ka / 32, &o1, rows, 1, FW, h + q * 16, kb, p->tab + 2048); }
        // the residual in 16 bits, as steps of sx / 128
        for (int j = 0; j < FW; j++) {
            size_t at = ((size_t)(i + 3) * FP + j + 3) * C;
            const int8_t *r = p->x + at, *lo = p->lo + at;
            for (int k = 0; k < C; k++) f[j * C + k] = (int16_t)(r[k] * 128 + lo[k]);
        }
        for (int q = 0; q < C / 16; q++) { o1 = p->ob[q]; k_add_rows(h, p->wb + q * kb * 16, kb / 32, &o1, &p->rb, 0, FW, f + q * 16, C); }
        p->sz[i] = k_round8(f, p->z + (size_t)i * FW * C, FW * C) * (p->sx / 128);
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
    for (int c = 0; c < 2; c++) p.tmp[c] = fast(e, (size_t)FW * (a.k + b.k) + 128 + FW * C * 2);
    p.tab = fast(e, 4096); p.oa = fast(e, a.n / 16 * sizeof(k_out_t)); p.ob = fast(e, b.n / 16 * sizeof(k_out_t));
    if (!wd || !p.wa || !p.wb || !p.tmp[1] || !p.tab || !p.oa || !p.ob || b.k != a.n) return 0;
    for (int q = 0; q < C / 16; q++) memcpy(wd + q * 49 * 16, dw.w + (size_t)q * dw.k * 16, 49 * 16);
    p.smax = largest_scale(&a); p.unit = 128;
    if (e->calibrate) { e->calibrate = 2; k_both(next_job, &p); e->calibrate = 1; raise_to(e, 1 + PW, maxf(p.top[0], p.top[1])); }
    p.scale = scale_of(e, 1 + PW);
    while (p.unit > 1 && 2047 / p.unit * 0.92f < p.scale * 127 + 0.1f) p.unit /= 2;
    swoosh_table(e, p.tab, p.unit, p.scale);
    for (int q = 0; q < a.n / 16; q++) out16(p.oa + q, &a, q, p.unit, p.smax);
    float sb = largest_scale(&b);
    for (int q = 0; q < b.n / 16; q++) out16(p.ob + q, &b, q, 128 / p.sx, sb);
    p.rb = row_scale(row_unit(sb, 128 / p.sx) * p.scale);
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
        float c = cosf(a), s = sinf(a), re = c, im = s;
        for (int f = 0; f < 24; f++) { pe[2 * f] = q8(127 * re); pe[2 * f + 1] = q8(127 * im); float r = re * c - im * s; im = re * s + im * c; re = r; }
        pe[47] = 127;
        memset(pe + 48, 0, 16);
    }
}
typedef struct { int16_t *x, *y; const float *w; int n, st, d, ds; } scale_t;
static void down_job(void *arg, int c) {
    const scale_t *p = arg;
    int d = p->d;
    FOR2(i, p->st, c) {
        float v[512];
        for (int q = 0; q < p->ds; q++) {
            const int16_t *x = p->x + (size_t)(i * p->ds + q < p->n ? i * p->ds + q : p->n - 1) * d; float w = p->w[q];
            if (q) for (int j = 0; j < d; j++) v[j] += w * x[j]; else for (int j = 0; j < d; j++) v[j] = w * x[j];
        }
        for (int j = 0; j < d; j++) p->y[(size_t)i * d + j] = q16(v[j]);
    }
}
static void keep_job(void *arg, int c) {
    const scale_t *p = arg;
    FOR2(i, p->n, c) memcpy(p->y + (size_t)i * p->ds, p->x + (size_t)i * p->d, p->d * 2);
}
static void comb_job(void *arg, int c) {
    const scale_t *p = arg;
    FOR2(i, p->n, c) {
        int16_t *x = p->x + (size_t)i * p->d; const int16_t *y = p->y + (size_t)(i / p->ds) * p->d;
        for (int j = 0; j < p->d; j++) x[j] = q16(x[j] + (y[j] - x[j]) * p->w[j]);
    }
}
typedef struct { const int16_t *full; const float *w; float *out, sx; int n, total; } last_t;
static void last_job(void *arg, int c) {
    const last_t *p = arg;
    FOR2(i, (p->n + 1) / 2, c) for (int j = 0; j < p->total; j++) {
        const int16_t *a = p->full + (size_t)2 * i * p->total + j, *b = 2 * i + 1 < p->n ? a + p->total : a;
        p->out[(size_t)i * p->total + j] = (p->w[0] * *a + p->w[1] * *b) * p->sx;
    }
}
int encoder_run(encoder_t *e, const float *feats, int t, float *out) {
    const entry_t *ce = find(e, "config");
    float cfg[32];
    if (!ce || ce->n > 32 || t < 9) return 0;
    memcpy(cfg, k_image(ce->off, ce->n * 4), ce->n * 4);
    int ns = (int)cfg[0], n = ((t - 2 - 3) / 2 + 1) - 2, dim = 0, first = 0, total = 0;
    e->fast.at = e->slow.at = e->fast.top = 0;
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
        if (d == dim) { }
        else if (d > dim) for (int i = n - 1; i >= 0; i--) { memmove(x + (size_t)i * d, x + (size_t)i * dim, dim * 2); memset(x + (size_t)i * d + dim, 0, (d - dim) * 2); }
        else if (d < dim) for (int i = 0; i < n; i++) memmove(x + (size_t)i * d, x + (size_t)i * dim, d * 2);
        dim = d;
        int16_t *y = x;
        char name[8];
        if (ds > 1) {
            y = slow(e, (size_t)st * d * 2);
            snprintf(name, sizeof name, "%d.down", s);
            const float *w = floats(e, find(e, name));
            if (!y || !w) return 0;
            k_both(down_job, &(scale_t){x, y, w, n, st, d, ds});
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
            k_both(comb_job, &(scale_t){x, y, w, n, st, d, ds});
        }
        // the output: this stack's channels, over those of the earlier ones
        scale_t kp = {x, full, NULL, n, 0, d, total};
        k_both(keep_job, &kp);
        release(e, m);
    }
    const float *w = floats(e, find(e, "down"));
    if (!w) return 0;
    last_t last = {full, w, out, sx, n, total};
    k_both(last_job, &last);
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
    if (e->entries > ENC_ENTRIES) return "too many entries";
    for (int i = 0; i < e->entries; i++) e->hash[i] = ((const entry_t *)e->dir)[i].hash;
    ps = (uint8_t *)ps + nd; ns -= nd;
    e->block = 128;
    e->fast.p = pf; e->fast.size = nf & ~(size_t)63; e->slow.p = ps; e->slow.size = ns;
    const entry_t *c = find(e, "calib");
    if (c && c->n == ENC_CALIB) memcpy(e->calib, k_image(c->off, sizeof e->calib), sizeof e->calib);
    else if (c) return "calibration of another version";
    for (int i = 0; i <= 1024; i++) { e->tanh_[i] = tanhf((i - 512) / 128.0f); e->sigm[i] = 1 / (1 + expf(-(i - 512) / 64.0f)); }
    for (int i = 0; i < 4096; i++) e->sig[i] = (int8_t)fround(127 * sigmoid_t(e, (i - 2048) / 128.0f));
    for (int r = 0; r < 2; r++) for (int i = 0; i < 4096; i++) e->swoosh[r][i] = q16(2048 * swoosh_f((i - 2048) / 128.0f, r));
    for (int i = 0; i <= 640; i++) { e->e8[i] = (uint8_t)lrintf(127 * expf(-i / 64.0f)); e->e16[i] = (uint16_t)lrintf(65535 * expf(-i / 64.0f)); }
    return NULL;
}
int encoder_crc(encoder_t *e, int i, uint32_t *hash, uint32_t *crc) {
    const entry_t *t = (const entry_t *)e->dir + i;
    if (i >= e->entries) return 0;
    *hash = 0;
    if (KIND(t) != LIN4) return 1;
    e->slow.at = e->fast.at = e->fast.top = 0;
    const uint8_t *q = codes(e, t, NULL);
    uint32_t c = ~0u;
    if (!q) return 0;
    for (size_t n = (size_t)t->n * t->k / 2; n--; q++) { c ^= *q; for (int b = 0; b < 8; b++) c = c >> 1 ^ (0xedb88320u & (0u - (c & 1))); }
    *hash = t->hash; *crc = ~c;
    return 1;
}
