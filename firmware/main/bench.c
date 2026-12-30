// Speed of reading flash and PSRAM through the cache with its automatic prefetch (CMake option BENCH).
#include <stdio.h>
#include <string.h>
#include "esp_attr.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp32s3/rom/cache.h"
#include "kernels.h"

enum { N = 1 << 20, B = 4096 };
typedef struct { const uint8_t *p; int spin; uint32_t sum[2]; int8_t *out[2]; } read_t;
static IRAM_ATTR void read_job(void *arg, int c) {
    read_t *r = arg;
    uint32_t s = 0;
    const uint8_t *p = r->p + c * (N / 2);
    for (int at = 0; at < N / 2; at += B) {
        if (r->spin) for (int i = 0; i < B; i += 64) {  // work between the lines, as when decoding
            const uint32_t *w = (const uint32_t *)(p + at + i);
            for (int k = 0; k < 16; k++) s += w[k];
            for (int k = 0; k < r->spin; k++) __asm__ volatile("nop");
        } else { memcpy(r->out[c], p + at, B); const uint32_t *w = (const uint32_t *)r->out[c]; for (int k = 0; k < B / 4; k += 64) s += w[k]; }
    }
    r->sum[c] = s;
}
static float run(read_t *r) {
    // something else through the cache first
    static uint8_t *other;
    if (!other) other = heap_caps_aligned_alloc(64, 128 << 10, MALLOC_CAP_SPIRAM);
    for (int i = 0; i < 128 << 10; i += 64) other[i]++;
    int64_t t = esp_timer_get_time();
    k_both(read_job, r);
    return (float)N / (esp_timer_get_time() - t);
}
// the weights of one large matrix: reading and decoding alone
#include "../../src/parts.h"
#undef k_both
void huff_decode(k_huff_t *s, uint8_t *out, const uint16_t *tab, int words);
void huff_decode2(k_huff_t *s, uint8_t *out, const uint16_t *tab, int words);
typedef struct { stream_t *s; int mode, panels, k; int8_t *tile[2]; uint32_t sum[2]; const lin_t *l; } dec_t;
static void dec_job(void *arg, int c) {
    dec_t *d = arg;
    uint8_t *q = (uint8_t *)d->tile[c] + d->k * 8;
    if (d->mode < 0) { uint32_t s = 0; const uint32_t *w = d->s->in[c]; for (int i = 0; i < d->panels * d->k * 2 * 7 / 8; i += 16) s += w[i]; d->sum[c] = s; return; }
    rewind_core(d->s, c);
    d->sum[c] = 0;
    for (int p = 0; p < d->panels; p++) {
        (d->mode & 1 ? huff_decode2 : huff_decode)(&d->s->s[c], q, d->s->tab, d->k * 2);
        if (d->mode < 2) for (int i = 0; i < d->k * 8; i += 4) d->sum[c] = d->sum[c] * 31 + *(uint32_t *)(q + i);
        if (d->mode & 2) k_unpack(q, d->tile[c], d->l->f + p * d->k / 4, d->k / 64);
    }
}
void huff_bench(void *enc) {
    encoder_t *e = enc;
    mark_t m = mark(e);
    const entry_t *t = find(e, "3.0.ff3b");
    near_(t);
    lin_t l = direct(e, t);
    dec_t d = {.s = l.in, .panels = l.n / 32, .k = l.k, .l = &l};
    tiles(e, d.tile, l.k * 16);
    for (int mode = -1; mode < 4; mode++) {
        for (volatile const uint8_t *p = k_image(t->off, 1 << 20) + (1 << 20) - (128 << 10), *end = p + (128 << 10); p < end; p += 64) (void)*p;
        d.mode = mode;
        int64_t t0 = esp_timer_get_time();
        k_both(dec_job, &d);
        int64_t us = esp_timer_get_time() - t0;
        printf("bench weights %s%s: %d us, %.1f MB/s of int4, sums %08x %08x\n", mode < 0 ? "read only" : mode & 1 ? "new code" : "old code", mode > 1 ? " + unpack" : "", (int)us, (float)l.n * l.k / 2 / us, (unsigned)d.sum[0], (unsigned)d.sum[1]);
    }
    release(e, m);
}
void cache_bench(void) {
    uint8_t *ram = heap_caps_aligned_alloc(64, N, MALLOC_CAP_SPIRAM);
    read_t r = {0};
    for (int c = 0; c < 2; c++) r.out[c] = heap_caps_aligned_alloc(16, B, MALLOC_CAP_INTERNAL);
    memcpy(ram, k_image(8 << 20, N), N);
    uint32_t want[2][2] = {{0}};
    for (int trig = -1; trig < 3; trig++) for (int step = 1; step <= 4; step++) {
        if (trig < 0 && step > 1) continue;
        Cache_Disable_DCache_Autoload();
        if (trig >= 0) {
            struct autoload_config a = {.ena = 1, .order = CACHE_AUTOLOAD_POSITIVE, .trigger = trig, .size = CACHE_AUTOLOAD_STEP(step)};
            struct autoload_region_config g = {.region = CACHE_AUTOLOAD_REGION0, .ena = 1, .addr = 0x3c000000, .size = 0x2000000 - 64};
            Cache_Config_DCache_Autoload(&a);
            int e = Cache_Config_DCache_Region_Autoload(&g);
            if (e) printf("region: %d\n", e);
            Cache_Enable_DCache_Autoload();
        }
        float v[4]; int ok = 1;
        for (int k = 0; k < 4; k++) {
            r.p = k & 1 ? ram : k_image(8 << 20, N); r.spin = k & 2 ? 60 : 0;
            v[k] = run(&r);
            int m = k >> 1;
            if (!want[m][0]) memcpy(want[m], r.sum, 8);
            ok &= !memcmp(want[m], r.sum, 8);
        }
        printf("bench trigger %2d, %d lines: flash %.1f, PSRAM %.1f MB/s; with work between: %.1f, %.1f %s\n", trig, step, v[0], v[1], v[2], v[3], ok ? "" : "WRONG DATA");
    }
    Cache_Disable_DCache_Autoload();
    heap_caps_free(ram); heap_caps_free(r.out[0]); heap_caps_free(r.out[1]);
}
