// Can the ESP32-S3 run tinyasr's Zipformer? Measures the PIE kernels, memory and one real-sized feed-forward block.
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "esp_cpu.h"
#include "esp_flash.h"
#include "esp_heap_caps.h"
#include "esp_psram.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

void pie_dot_rows(const int8_t *a, const int8_t *w, int32_t *out, int rows, int k32);
void pie_unpack4(const uint8_t *src, int8_t *dst, const int8_t *f, int groups, const int8_t *consts);
static const int8_t CONSTS[4] = {8, 0x0f, (int8_t)0xf0, (int8_t)0x80};

static void *mem(size_t n, uint32_t caps) {
    void *p = heap_caps_aligned_alloc(64, n + 64, caps);
    if (!p) { printf("out of memory: %u\n", (unsigned)n); vTaskDelay(portMAX_DELAY); }
    return p;
}
#define SRAM (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)
#define PSRAM MALLOC_CAP_SPIRAM

// ---- both cores: run2(f, arg) calls f(arg, 0) here (core 0) and f(arg, 1) on core 1
typedef void (*job_t)(void *arg, int core);
static job_t job; static void *job_arg; static SemaphoreHandle_t go, done;
static void worker(void *x) {
    for (;;) { xSemaphoreTake(go, portMAX_DELAY); job(job_arg, 1); xSemaphoreGive(done); }
}
static void run2(job_t f, void *arg) {
    job = f; job_arg = arg; xSemaphoreGive(go); f(arg, 0); xSemaphoreTake(done, portMAX_DELAY);
}

// ---- 1: int8 products entirely in internal memory
#define K 512
#define J 32
#define T 32
static int8_t *A8; static int8_t *W8[2]; static int32_t *O32[2];
static void dot_job(void *arg, int c) {
    int reps = *(int *)arg;
    for (int r = 0; r < reps; r++) for (int t = 0; t < T; t++) pie_dot_rows(A8 + t * K, W8[c], O32[c], J, K / 32);
}

// ---- 2: a linear layer: int4 weights in PSRAM, float activations in PSRAM
typedef struct { int n, k; uint8_t *w; int8_t *f; float *s, *b; } linear_t;
#define TILE 16384
static int8_t *tile[2], *acts; static float act_scale[64];
typedef struct { const linear_t *l; const float *x; float *y; int t; } apply_t;
static void quant_job(void *arg, int c) {
    apply_t *p = arg; int k = p->l->k;
    for (int t = c * p->t / 2; t < (c + 1) * p->t / 2; t++) {
        const float *x = p->x + t * k; float mx = 1e-20f;
        for (int i = 0; i < k; i++) { float v = fabsf(x[i]); if (v > mx) mx = v; }
        act_scale[t] = mx / 127; float inv = 127 / mx; int8_t *q = acts + t * k;
        for (int i = 0; i < k; i++) q[i] = (int8_t)__builtin_lrintf(x[i] * inv);
    }
}
static void mul_job(void *arg, int c) {
    apply_t *p = arg; const linear_t *l = p->l; int k = l->k, g = k / 64, step = TILE / k;
    int32_t o[TILE / 64];
    for (int j = c * l->n / 2, end = (c + 1) * l->n / 2; j < end; j += step) {
        int m = end - j < step ? end - j : step;
        pie_unpack4(l->w + (size_t)j * k / 2, tile[c], l->f + j * g, m * g, CONSTS);
        for (int t = 0; t < p->t; t++) {
            pie_dot_rows(acts + t * k, tile[c], o, m, k / 32);
            float sa = act_scale[t], *y = p->y + t * l->n + j;
            for (int i = 0; i < m; i++) y[i] = o[i] * (sa * l->s[j + i]) + l->b[j + i];
        }
    }
}
static void apply(const linear_t *l, const float *x, float *y, int t) {
    apply_t p = {l, x, y, t}; run2(quant_job, &p); run2(mul_job, &p);
}
static float LUT[1026];
static void swoosh_job(void *arg, int c) {
    apply_t *p = arg; int n = p->t * p->l->n;
    for (int i = c * n / 2; i < (c + 1) * n / 2; i++) {
        float v = p->y[i], u = v < -15.9f ? -15.9f : v > 15.9f ? 15.9f : v; u = (u + 16) * 32;
        int d = (int)u; float fr = u - d; p->y[i] = LUT[d] + fr * (LUT[d + 1] - LUT[d]);
    }
}
static linear_t random_linear(int n, int k) {
    linear_t l = {n, k, mem((size_t)n * k / 2, PSRAM), mem(n * k / 64, SRAM), mem(n * 4, SRAM), mem(n * 4, SRAM)};
    esp_fill_random(l.w, (size_t)n * k / 2);
    for (int i = 0; i < n * k / 64; i++) l.f[i] = 64 + esp_random() % 64;
    for (int i = 0; i < n; i++) { l.s[i] = 1e-3f; l.b[i] = 0.1f; }
    return l;
}
static int code(const linear_t *l, int j, int p) { size_t i = (size_t)j * l->k + p; int b = l->w[i / 2]; return ((i & 1) ? b >> 4 : b & 15) - 8; }

static void bench(void) {
    printf("\n=== piebench: PSRAM %u KB, free internal %u KB ===\n", (unsigned)(esp_psram_get_size() / 1024), (unsigned)(heap_caps_get_free_size(SRAM) / 1024));
    // correctness and speed of the product
    esp_fill_random(A8, T * K); for (int c = 0; c < 2; c++) esp_fill_random(W8[c], J * K);
    int bad = 0;
    for (int t = 0; t < T; t++) {
        pie_dot_rows(A8 + t * K, W8[0], O32[0], J, K / 32);
        for (int j = 0; j < J; j++) { int32_t s = 0; for (int p = 0; p < K; p++) s += A8[t * K + p] * W8[0][j * K + p]; bad += s != O32[0][j]; }
    }
    printf("product: %d of %d sums wrong\n", bad, T * J);
    int reps = 200; double macs = (double)reps * T * J * K;
    int64_t t0 = esp_timer_get_time(); uint32_t c0 = esp_cpu_get_cycle_count(); dot_job(&reps, 0);
    uint32_t cy = esp_cpu_get_cycle_count() - c0; int64_t t1 = esp_timer_get_time(); run2(dot_job, &reps); int64_t t2 = esp_timer_get_time();
    printf("product in SRAM: 1 core %.2f GMAC/s (%.2f MAC/cycle), 2 cores %.2f GMAC/s\n", macs / (t1 - t0) / 1e3, macs / cy, 2 * macs / (t2 - t1) / 1e3);
    // memory
    size_t big = 1 << 20; uint8_t *ps = mem(big, PSRAM); memset(ps, 1, big);
    t0 = esp_timer_get_time(); for (size_t i = 0; i < big; i += TILE) memcpy(tile[0], ps + i, TILE); t1 = esp_timer_get_time();
    printf("PSRAM to SRAM: %.0f MB/s\n", (double)big / (t1 - t0));
    t0 = esp_timer_get_time(); for (size_t i = 0; i < big; i += TILE) esp_flash_read(NULL, tile[0], i, TILE); t1 = esp_timer_get_time();
    printf("flash read: %.0f MB/s\n", (double)big / (t1 - t0));
    heap_caps_free(ps);
    // the feed-forward block of the biggest stack: 512 -> 1536 -> 512, 64 rows (10 s of audio at 1/8 rate)
    int t = 64; linear_t in = random_linear(1536, 512), out = random_linear(512, 1536);
    bad = 0; pie_unpack4(in.w, tile[0], in.f, 512 / 64 * 8, CONSTS);
    for (int j = 0; j < 8; j++) for (int p = 0; p < 512; p++) bad += tile[0][j * 512 + p] != (int8_t)((code(&in, j, p) * 16 * in.f[j * 8 + p / 64]) >> 7);
    printf("int4 unpacking: %d of 4096 wrong\n", bad);
    float *x = mem(t * 512 * 4, PSRAM), *h = mem(t * 1536 * 4, PSRAM), *y = mem(t * 512 * 4, PSRAM);
    for (int i = 0; i < t * 512; i++) x[i] = (int)(esp_random() % 2000) / 1000.0f - 1;
    int64_t q[6]; apply_t p = {&in, x, h, t};
    q[0] = esp_timer_get_time(); run2(quant_job, &p); q[1] = esp_timer_get_time(); run2(mul_job, &p); q[2] = esp_timer_get_time();
    run2(swoosh_job, &p); q[3] = esp_timer_get_time(); apply(&out, h, y, t); q[4] = esp_timer_get_time();
    double m = 2.0 * t * 512 * 1536, us = q[4] - q[0];
    printf("feed-forward block: %.1f ms for %.1f M MAC = %.2f GMAC/s (quantize %.1f, multiply %.1f, swoosh %.1f, second layer %.1f ms)\n", us / 1e3, m / 1e6, m / us / 1e3,
           (q[1] - q[0]) / 1e3, (q[2] - q[1]) / 1e3, (q[3] - q[2]) / 1e3, (q[4] - q[3]) / 1e3);
    printf("encoder at that rate (925 M MAC per s of audio): %.2f s per s of audio, without reading the weights\n", 0.925 / (m / us / 1e3));
    heap_caps_free(x); heap_caps_free(h); heap_caps_free(y);
    for (int i = 0; i < 2; i++) { linear_t *l = i ? &out : &in; heap_caps_free(l->w); heap_caps_free(l->f); heap_caps_free(l->s); heap_caps_free(l->b); }
}

void app_main(void) {
    go = xSemaphoreCreateBinary(); done = xSemaphoreCreateBinary();
    xTaskCreatePinnedToCore(worker, "core1", 8192, NULL, 5, NULL, 1);
    acts = mem(64 * 1536, SRAM); A8 = acts;
    for (int c = 0; c < 2; c++) { tile[c] = mem(TILE, SRAM); W8[c] = tile[c]; O32[c] = mem(J * 4, SRAM); }
    for (int i = 0; i < 1026; i++) { float v = i / 32.0f - 16; LUT[i] = log1pf(expf(v - 4)) - 0.08f * v - 0.035f; }
    for (;;) { bench(); vTaskDelay(pdMS_TO_TICKS(5000)); }
}
