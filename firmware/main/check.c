// Every vector kernel of the board against the C of kernels_host.c, on random data (CMake option CHECK).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "kernels.h"

static uint32_t next(void) { static uint32_t x = 2463534242u; x ^= x << 13; x ^= x >> 17; return x ^= x << 5; }
static int lim(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
static int saturated;
static void sums(const int8_t *a, const int8_t *w, int32_t *o, int n, int stride) {
    for (int l = 0; l < 16; l++) {
        int v = 0;
        for (int p = 0; p < n; p++) v = lim(v + (stride ? a[p * stride + l] : a[p]) * w[p * 16 + l], -524288, 524287);
        o[l] = v; saturated += v > 520000 || v < -520000;
    }
}
static void rnd(void *p, int n, int bits) {  // int8 of so many bits
    for (int i = 0; i < n; i++) ((int8_t *)p)[i] = (int8_t)((int8_t)(next() >> 24) >> (8 - bits));
}
static int R(int lo, int hi) { return lo + (int)((next() >> 4) % (uint32_t)(hi - lo + 1)); }
static struct { const char *name; int bad, all, most; } res[12];
static void cmp(int k, const char *name, int got, int want) {
    res[k].name = name; res[k].all++;
    int d = abs(got - want);
    if (d) { res[k].bad++; if (d > res[k].most) res[k].most = d; }
}
void kernels_check(void) {
    enum { K = 4, T = 5 };  // k32, rows
    int8_t *a = heap_caps_aligned_alloc(16, 8192, MALLOC_CAP_INTERNAL), *w = heap_caps_aligned_alloc(16, 8192, MALLOC_CAP_INTERNAL), *q = heap_caps_aligned_alloc(16, 2048, MALLOC_CAP_INTERNAL), *tab = heap_caps_malloc(4096, MALLOC_CAP_INTERNAL);
    int16_t *x = heap_caps_aligned_alloc(16, 4096, MALLOC_CAP_INTERNAL), *y = heap_caps_aligned_alloc(16, 4096, MALLOC_CAP_INTERNAL);
    int32_t s[16], u[16];
    static k_out_t o;
    k_row_t r[T];
    for (int n = 0; n < 200; n++) {
        int bits = R(4, 8);
        rnd(a, 8192, bits); rnd(w, 8192, R(4, 8)); rnd(tab, 4096, 8);
        // half of the runs: sums beyond 20 bits
if (n & 1) for (int i = 0; i < 8192; i++) { a[i] = (int8_t)(i % 9 ? 64 | R(0, 63) : R(-128, 127)); w[i] = (int8_t)(i % 7 == 0 ? R(-128, 127) : i & 1 ? 64 | R(0, 63) : -(64 | R(0, 63))); }
        k_panel(a, w, s, K); sums(a, w, u, K * 32, 0);
        for (int l = 0; l < 16; l++) cmp(0, "panel", s[l] >> 12, u[l]);
        k_depthwise(a, w, s, 31, 48); sums(a, w, u, 31, 48);
        for (int l = 0; l < 16; l++) cmp(1, "depthwise", s[l] >> 12, u[l]);
        k_patch7(a, w, s, 16, 160);
        for (int l = 0; l < 16; l++) {
            int v = 0;
            for (int i = 0; i < 49; i++) v = lim(v + a[i / 7 * 160 + i % 7 * 16 + l] * w[i * 16 + l], -524288, 524287);
            cmp(2, "patch7", s[l] >> 12, v);
        }
        for (int i = 0; i < T; i++) r[i] = (k_row_t){(int16_t)R(1, 32767), (int16_t)R(100, 32767), (int16_t)-R(100, 32767), (int16_t)R(0, 15)};
        for (int l = 0; l < 16; l++) { o.mul[l] = (int16_t)R(1, 32767); o.b[l] = (int16_t)R(-3000, 3000); }
        o.lo = -2048; o.hi = 2047;
        for (int i = 0; i < T * 16; i++) x[i] = y[i] = (int16_t)R(-32768, 32767);
        k_add_rows(a, w, K, &o, r, 1, T, x, 16);
        k_map_rows(a, w, K, &o, r, 1, T, q, 16, tab + 2048);
        for (int i = 0; i < T; i++) {
            sums(a + i * K * 32, w, u, K * 32, 0);
            for (int l = 0; l < 16; l++) {
                int v = lim((int16_t)(lim((int16_t)(((lim(u[l] + 20, -524288, 524287)) >> 4) * r[i].st >> 15), r[i].nlim, r[i].lim) * o.mul[l] >> r[i].sar) + o.b[l], -32768, 32767);
                cmp(3, "add_rows", x[i * 16 + l], lim(y[i * 16 + l] + v, -32768, 32767));
                cmp(4, "map_rows", q[i * 16 + l], tab[2048 + lim(v, -2048, 2047)]);
            }
        }
        for (int i = 0; i < 512; i++) x[i] = y[i] = (int16_t)(R(-32767, 32767) >> (n % 12));
        float f = k_round8(x, q, 512);
        int m = 1, sar = 0;
        for (int i = 0; i < 512; i++) m = abs(x[i]) > m ? abs(x[i]) : m;
        while ((32512LL << (sar + 1)) / m <= 32767) sar++;
        int mul = (int)((32512LL << sar) / m);
        for (int i = 0; i < 512; i++) cmp(5, "round8", q[i], (int8_t)(((x[i] * mul >> sar) + 128) >> 8));
        cmp(6, "round8 step", (int)(f * 1e4f), (int)(256.0f * (1 << sar) / mul * 1e4f));
        int8_t *g = a; for (int i = 0; i < 512; i++) g[i] = (int8_t)R(0, 127);
        _Alignas(16) int16_t lo[16], hi[16], mm[16];
        k_gate(x, g, 32, lo, hi);
        for (int l = 0; l < 16; l++) {
            int a0 = 0, a1 = 0;
            for (int i = 0; i < 32; i++) { int v = y[i * 16 + l] * g[i * 16 + l] >> 7; cmp(7, "gate", x[i * 16 + l], v); a0 = v < a0 ? v : a0; a1 = v > a1 ? v : a1; }
            cmp(8, "gate range", lo[l], a0); cmp(8, "gate range", hi[l], a1);
            mm[l] = (int16_t)R(1, 32767);
        }
        int sh = R(15, 15);
        k_columns8(y, mm, sh, 32, q, 32);
        for (int i = 0; i < 512; i++) cmp(9, "columns8", q[i / 16 * 32 + i % 16], (int8_t)(((y[i] * mm[i & 15] >> sh) + 128) >> 8));
        k_unpack((uint8_t *)w, q, a, 1);
        for (int i = 0; i < 1024; i++) { int c = ((i & 1 ? (uint8_t)w[i / 2] >> 4 : w[i / 2] & 15) - 8) * 16; cmp(10, "unpack", q[i], (int8_t)(c * a[i & 15] >> 7)); }
    }
    for (int k = 0; k < 12 && res[k].name; k++) printf("check %-12s %d of %d differ, by at most %d\n", res[k].name, res[k].bad, res[k].all, res[k].most);
    printf("check: %d sums at the limit\n", saturated);
    free(a); free(w); free(q); free(tab); free(x); free(y);
}
