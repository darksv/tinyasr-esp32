#include "kernels.h"
#include <immintrin.h>
#include <string.h>

uint64_t k_sums, k_saturated;  // panels of 16 sums, and those where at least one sum left 20 bits

int k_wide;                    // for experiments: 32-bit sums
#define TOP 524287
// PIE loads and stores ignore the low 4 bits of an address
#include <stdio.h>
#include <stdlib.h>
static void aligned(const char *f, uintptr_t bits) { if (bits & 15) { fprintf(stderr, "%s: pointer not aligned\n", f); abort(); } }
#define A1(p) aligned(__func__, (uintptr_t)(p))

static void sat(const int8_t *a, const int8_t *w, int32_t *o, int n, int astride) {
    for (int l = 0; l < 16; l++) o[l] = 0;
    for (int p = 0; p < n; p++)
        for (int l = 0; l < 16; l++) {
            int32_t v = o[l] + (astride ? a[p * astride + l] : a[p]) * w[p * 16 + l];
            o[l] = v > TOP ? TOP : v < -TOP - 1 ? -TOP - 1 : v;
        }
}
static void sums(const int8_t *a, const int8_t *w, int32_t *o, int n, int astride) {
    __m256i s0 = _mm256_setzero_si256(), s1 = s0, lo = s0, hi = s0;
    for (int p = 0; p < n; p++) {
        __m256i x = astride ? _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a + p * astride))) : _mm256_set1_epi16(a[p]);
        __m256i m = _mm256_mullo_epi16(x, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + p * 16))));
        s0 = _mm256_add_epi32(s0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(m)));
        s1 = _mm256_add_epi32(s1, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(m, 1)));
        lo = _mm256_min_epi32(lo, _mm256_min_epi32(s0, s1));
        hi = _mm256_max_epi32(hi, _mm256_max_epi32(s0, s1));
    }
    _mm256_storeu_si256((__m256i *)o, s0);
    _mm256_storeu_si256((__m256i *)(o + 8), s1);
    k_sums++;
    __m256i out = _mm256_or_si256(_mm256_cmpgt_epi32(hi, _mm256_set1_epi32(TOP)), _mm256_cmpgt_epi32(_mm256_set1_epi32(-TOP - 1), lo));
    if (!_mm256_testz_si256(out, out)) { k_saturated++; if (!k_wide) sat(a, w, o, n, astride); }
}
void k_panel(const int8_t *a, const int8_t *w, int32_t *out, int k32) { A1(a); A1(w); sums(a, w, out, k32 * 32, 0); }
static int lim16(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
static void out16(const int8_t *a, const int8_t *w, int k32, const k_out_t *o, const k_row_t *r, int *v) {
    int32_t s[16];
    sums(a, w, s, k32 * 32, 0);
    for (int i = 0; i < 16; i++) v[i] = lim16((int16_t)(lim16(((s[i] + 20) >> 4) * r->st >> 15, r->nlim, r->lim) * o->mul[i] >> r->sar) + o->b[i], -32768, 32767);
}
void k_add_rows(const int8_t *a, const int8_t *w, int k32, k_out_t *o, const k_row_t *r, int rstep, int t, int16_t *x, int xs) { A1(a); A1(w); A1(x); A1(xs * 2); A1(o);
    int v[16];
    for (; t--; a += k32 * 32, r += rstep, x += xs) { out16(a, w, k32, o, r, v); for (int i = 0; i < 16; i++) x[i] = (int16_t)lim16(x[i] + v[i], -32768, 32767); }
}
void k_map_rows(const int8_t *a, const int8_t *w, int k32, k_out_t *o, const k_row_t *r, int rstep, int t, int8_t *h, int hs, const int8_t *mid) { A1(a); A1(w); A1(o);
    int v[16];
    for (; t--; a += k32 * 32, r += rstep, h += hs) { out16(a, w, k32, o, r, v); for (int i = 0; i < 16; i++) h[i] = mid[lim16(v[i], o->lo, o->hi)]; }
}
void k_gate(int16_t *a, const int8_t *g, int t, int16_t *lo, int16_t *hi) { A1(a); A1(g); A1(lo); A1(hi);
    for (int l = 0; l < 16; l++) lo[l] = hi[l] = 0;
    for (int i = 0; i < t * 16; i++) {
        int v = a[i] = (int16_t)(a[i] * g[i] >> 7), l = i & 15;
        if (v < lo[l]) lo[l] = (int16_t)v;
        if (v > hi[l]) hi[l] = (int16_t)v;
    }
}
void k_columns8(const int16_t *a, const int16_t *mul, int sar, int t, int8_t *q, int step) { A1(a); A1(mul); A1(q); A1(step);
    for (int i = 0; i < t; i++) for (int l = 0; l < 16; l++) q[i * step + l] = (int8_t)(((a[i * 16 + l] * mul[l] >> sar) + 128) >> 8);
}
void k_depthwise(const int8_t *x, const int8_t *w, int32_t *out, int taps, int stride) { A1(x); A1(w); A1(stride); sums(x, w, out, taps, stride); }
void k_patch7(const int8_t *x, const int8_t *w, int32_t *out, int stride, int row) { A1(x); A1(w); A1(stride); A1(row);
    int8_t col[49 * 16];
    for (int a = 0; a < 7; a++) for (int b = 0; b < 7; b++) memcpy(col + (a * 7 + b) * 16, x + a * row + b * stride, 16);
    sums(col, w, out, 49, 16);
}
float k_round8(const int16_t *x, int8_t *q, int n) { A1(x); A1(q);
    int m = 1, sar = 0;
    for (int i = 0; i < n; i++) { int v = x[i] < 0 ? -x[i] : x[i]; m = v > m ? v : m; }
    while (((int64_t)32512 << (sar + 1)) / m <= 32767) sar++;
    int mul = (int)(((int64_t)32512 << sar) / m);
    for (int i = 0; i < n; i++) q[i] = (int8_t)((((x[i] * mul) >> sar) + 128) >> 8);
    return 256.0f * (1 << sar) / mul;
}
void k_unpack(const uint8_t *src, int8_t *dst, const int8_t *f, int groups) { A1(src); A1(dst); A1(f);
    for (int i = 0; i < groups * 1024; i++) {
        int c = ((i & 1 ? src[i / 2] >> 4 : src[i / 2] & 15) - 8) * 16;
        dst[i] = (int8_t)((c * f[i / 1024 * 16 + (i & 15)]) >> 7);
    }
}
void k_huffman(k_huff_t *s, uint8_t *out, const uint16_t *tab, int words) {
    uint64_t acc = s->lo | (uint64_t)s->hi << 32;
    int n = (int)s->used;
    for (int i = 0; i < words * 4; i++) {
        uint16_t e = tab[(acc >> n) & 4095];
        *out++ = (uint8_t)e;
        n += e >> 8;
        if (n >= 32) { acc = acc >> 32 | (uint64_t)*s->in++ << 32; n -= 32; }
    }
    s->lo = (uint32_t)acc; s->hi = (uint32_t)(acc >> 32); s->used = (uint32_t)n;
}
const uint8_t *k_image_base;
// The same moving window as on the board (kernels_esp.c): what was read through the old place is gone after a move.
uint32_t k_image_size;
int k_remaps;
const uint8_t *k_image(uint32_t off, uint32_t len) {
    enum { WINDOW = 2 << 20 };
    static uint8_t *base;
    static uint32_t from, to;
    if (!k_image_size || getenv("NO_WINDOW")) return k_image_base + off;
    if (base && off >= from && off + len <= to) return base + (off - from);
    if (!base) base = _aligned_malloc(WINDOW, 65536);
    from = off & ~0xffffu;
    to = from + WINDOW > k_image_size ? k_image_size : from + WINDOW;
    if (off + len > to) { fprintf(stderr, "k_image: %u bytes at %u do not fit the window\n", len, off); if (off + len > k_image_size && len != 1 << 20) abort(); }
    memset(base, 0xAA, WINDOW);
    memcpy(base, k_image_base + from, to - from);
    k_remaps++;
    return base + (off - from);
}
void k_both(void (*f)(void *, int), void *arg) { f(arg, 0); f(arg, 1); }
