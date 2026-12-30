// Faster version of the feed-forward block of tinyasr's encoder on the ESP32-S3, and ways to read the weights.
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "esp_cpu.h"
#include "esp_flash.h"
#include "esp_heap_caps.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "spi_flash_mmap.h"

void pie_panel(const int8_t *a, const int8_t *w, void *acc, int k32);
void pie_unpack_panel(const uint8_t *src, int8_t *dst, const int8_t *f, int groups, const int8_t *consts);
static const int8_t CONSTS[4] = {8, 0x0f, (int8_t)0xf0, (int8_t)0x80};
#define SRAM (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)
#define PSRAM MALLOC_CAP_SPIRAM
#define US() esp_timer_get_time()

static void *mem(size_t n, uint32_t caps) {
    void *p = heap_caps_aligned_alloc(64, n + 64, caps);
    if (!p) { printf("out of memory: %u\n", (unsigned)n); vTaskDelay(portMAX_DELAY); }
    return p;
}
typedef void (*job_t)(void *arg, int core);
static job_t job; static void *job_arg; static SemaphoreHandle_t go, done;
static void worker(void *x) { for (;;) { xSemaphoreTake(go, portMAX_DELAY); job(job_arg, 1); xSemaphoreGive(done); } }
static void run2(job_t f, void *arg) { job = f; job_arg = arg; xSemaphoreGive(go); f(arg, 0); xSemaphoreTake(done, portMAX_DELAY); }

// The 16 lanes of a stored QACC, times 4096 (the 20 bits at the top of a word).
static inline __attribute__((always_inline)) void lanes(const uint32_t *w, int32_t *o) {
    for (int h = 0; h < 2; h++, w += 8, o += 8) {
        uint32_t a = w[0], b = w[1], c = w[2], d = w[3], e = w[4];
        o[0] = a << 12; o[1] = (b << 24) | ((a >> 20) << 12); o[2] = (b << 4) & ~4095u; o[3] = (c << 16) | ((b >> 28) << 12);
        o[4] = (d << 28) | ((c >> 16) << 12); o[5] = (d << 8) & ~4095u; o[6] = (e << 20) | ((d >> 24) << 12); o[7] = e & ~4095u;
    }
}
static inline int fround(float x) { int r; __asm__("round.s %0, %1, 0" : "=a"(r) : "f"(x)); return r; }

static int8_t *A8, *H8, *tile[2]; static float act_scale[64];
// Weights: panels of 16 outputs, step-major, int4. s: float per output (already / 4096).
typedef struct { int n, k; uint8_t *w; int8_t *f; float *s, *b; } linear_t;
typedef struct { const linear_t *l; const float *x; const int8_t *a; const float *sa; float *y; int8_t *h; int t, seg; } apply_t;
static int8_t LUT8[4096]; // v in [-16, 16) by 1/128 -> swoosh(v) / H_SCALE
#define H_SCALE (12.0f / 127)

static void quant_job(void *arg, int c) {
    apply_t *p = arg; int k = p->l->k;
    for (int t = c * p->t / 2; t < (c + 1) * p->t / 2; t++) {
        const float *x = p->x + t * k; const uint32_t *u = (const uint32_t *)x; uint32_t m = 1;
        for (int i = 0; i < k; i++) { uint32_t v = u[i] << 1; m = v > m ? v : m; }
        union { uint32_t u; float f; } mx = {m >> 1};
        act_scale[t] = mx.f / 127; float inv = 127 / mx.f; int8_t *q = A8 + t * k;
        for (int i = 0; i < k; i += 4) { q[i] = fround(x[i] * inv); q[i + 1] = fround(x[i + 1] * inv); q[i + 2] = fround(x[i + 2] * inv); q[i + 3] = fround(x[i + 3] * inv); }
    }
}
static int64_t unpack_us[2];
static void mul_job(void *arg, int c) {
    apply_t *p = arg; const linear_t *l = p->l; int k = l->k, g = k / 64, np = l->n / 16; unpack_us[c] = 0;
    uint32_t acc[16] __attribute__((aligned(16))); int32_t o[16], o2[16];
    for (int jp = c * np / 2; jp < (c + 1) * np / 2; jp++) {
        int64_t t0 = US(); pie_unpack_panel(l->w + (size_t)jp * k * 8, tile[c], l->f + jp * g * 16, g, CONSTS); unpack_us[c] += US() - t0;
        const float *s = l->s + jp * 16, *b = l->b + jp * 16;
        for (int t = 0; t < p->t; t++) {
            const int8_t *a = p->a + t * k; float sa = p->sa ? p->sa[t] : H_SCALE; float v[16];
            if (k <= p->seg) { pie_panel(a, tile[c], acc, k / 32); lanes(acc, o); for (int i = 0; i < 16; i++) v[i] = o[i] * (sa * s[i]) + b[i]; }
            else {
                for (int i = 0; i < 16; i++) o[i] = 0;
                for (int q = 0; q < k; q += p->seg) { pie_panel(a + q, tile[c] + q * 16, acc, p->seg / 32); lanes(acc, o2); for (int i = 0; i < 16; i++) o[i] += o2[i] >> 12; }
                float s4 = sa * 4096; for (int i = 0; i < 16; i++) v[i] = o[i] * (s4 * s[i]) + b[i];
            }
            if (p->h) { int8_t *h = p->h + t * l->n + jp * 16; for (int i = 0; i < 16; i++) { int d = fround(v[i] * 128) + 2048; h[i] = LUT8[d < 0 ? 0 : d > 4095 ? 4095 : d]; } }
            else { float *y = p->y + t * l->n + jp * 16; for (int i = 0; i < 16; i++) y[i] = v[i]; }
        }
    }
}
static linear_t random_linear(int n, int k) {
    linear_t l = {n, k, mem((size_t)n * k / 2, PSRAM), mem(n * k / 64, PSRAM), mem(n * 4, SRAM), mem(n * 4, SRAM)};
    esp_fill_random(l.w, (size_t)n * k / 2);
    for (int i = 0; i < n * k / 64; i++) l.f[i] = 64 + esp_random() % 64;
    for (int i = 0; i < n; i++) { l.s[i] = 1e-3f / 4096; l.b[i] = 0.1f; }
    return l;
}
#define K 512
static void spin_job(void *arg, int c) { uint32_t acc[16] __attribute__((aligned(16))); for (int i = 0; i < *(int *)arg; i++) pie_panel(A8 + (i & 31) * K, tile[c], acc, K / 32); }
static void spin2_job(void *arg, int c) { uint32_t acc[16] __attribute__((aligned(16))); const int8_t *a = c ? A8 : H8; for (int i = 0; i < *(int *)arg; i++) pie_panel(a + (i & 31) * K, tile[c], acc, K / 32); }
static uint32_t sum32(const uint8_t *p, size_t n) { uint32_t s = 0; for (size_t i = 0; i < n; i += 4) s = s * 31 + *(const uint32_t *)(p + i); return s; }

static void flash_bench(uint32_t at) {
    const size_t big = 1 << 20, step = 16384; const void *map; spi_flash_mmap_handle_t h; uint32_t s1 = 0, s2 = 0;
    int64_t t0 = US(); for (size_t i = 0; i < big; i += step) { esp_flash_read(NULL, tile[0], at + i, step); } int64_t t1 = US();
    printf("flash at %2u MB: esp_flash_read %.1f MB/s", (unsigned)(at >> 20), (double)big / (t1 - t0));
    esp_err_t e = spi_flash_mmap(at, big, SPI_FLASH_MMAP_DATA, &map, &h);
    if (e) { printf(", mmap: %s\n", esp_err_to_name(e)); return; }
    t0 = US(); for (size_t i = 0; i < big; i += step) memcpy(tile[0], (const uint8_t *)map + i, step); t1 = US();
    for (size_t i = 0; i < big; i += step) { memcpy(tile[0], (const uint8_t *)map + i, step); s1 += sum32((uint8_t *)tile[0], step); esp_flash_read(NULL, tile[0], at + i, step); s2 += sum32((uint8_t *)tile[0], step); }
    printf(", through the cache %.1f MB/s, contents %s\n", (double)big / (t1 - t0), s1 == s2 ? "equal" : "DIFFERENT");
    spi_flash_munmap(h);
}
static void bench(void) {
    printf("\n=== piebench2: free internal %u KB ===\n", (unsigned)(heap_caps_get_free_size(SRAM) / 1024));
    uint32_t acc[16] __attribute__((aligned(16))); int32_t o[16]; int bad = 0;
    esp_fill_random(A8, 32 * K); esp_fill_random(tile[0], 16 * K);
    for (int i = 0; i < 32 * K; i++) A8[i] /= 4;
    for (int t = 0; t < 32; t++) {
        pie_panel(A8 + t * K, tile[0], acc, K / 32); lanes(acc, o);
        for (int j = 0; j < 16; j++) { int32_t s = 0; for (int p = 0; p < K; p++) s += A8[t * K + p] * tile[0][p * 16 + j]; bad += s != o[j] >> 12; }
    }
    printf("tiles %p %p, activations %p, hidden %p\n", tile[0], tile[1], A8, H8);
    printf("panel: %d of 512 sums wrong\n", bad);
    int n = 20000; double macs = (double)n * K * 16; int64_t t0 = US(); uint32_t c0 = esp_cpu_get_cycle_count(); spin_job(&n, 0);
    uint32_t cy = esp_cpu_get_cycle_count() - c0; int64_t t1 = US(); run2(spin_job, &n); int64_t t2 = US();
    printf("panel in SRAM: 1 core %.2f GMAC/s (%.2f MAC/cycle), 2 cores %.2f GMAC/s\n", macs / (t1 - t0) / 1e3, macs / cy, 2 * macs / (t2 - t1) / 1e3);
    t1 = US(); run2(spin2_job, &n); t2 = US(); printf("own activations per core: 2 cores %.2f GMAC/s\n", 2 * macs / (t2 - t1) / 1e3);
    memset(H8, 127, 64); memset(tile[0], 127, 64 * 16 + 32); pie_panel(H8, tile[0], acc, 2); lanes(acc, o);
    printf("64 x 127 x 127 = 1032256 gives %d (saturates at 524287, or wraps)\n", (int)(o[3] >> 12));
    flash_bench(2 << 20); flash_bench(20 << 20);
    int t = 64; linear_t in = random_linear(1536, 512), out = random_linear(512, 1536); bad = 0;
    pie_unpack_panel(in.w, tile[0], in.f, 8, CONSTS);
    for (int p = 0; p < 512; p++) for (int j = 0; j < 16; j++) { int b = in.w[p * 8 + j / 2], cd = ((j & 1) ? b >> 4 : b & 15) - 8; bad += tile[0][p * 16 + j] != (int8_t)((cd * 16 * in.f[p / 64 * 16 + j]) >> 7); }
    printf("int4 unpacking: %d of 8192 wrong\n", bad);
    float *x = mem(t * 512 * 4, PSRAM), *y = mem(t * 512 * 4, PSRAM);
    for (int i = 0; i < t * 512; i++) x[i] = (int)(esp_random() % 2000) / 1000.0f - 1;
    for (int seg = 256; seg <= 2048; seg *= 8) {
        apply_t p1 = {&in, x, A8, act_scale, NULL, H8, t, seg}, p2 = {&out, NULL, H8, NULL, y, NULL, t, seg}; int64_t q[4], u;
        q[0] = US(); run2(quant_job, &p1); q[1] = US(); run2(mul_job, &p1); u = unpack_us[0]; q[2] = US(); run2(mul_job, &p2); u += unpack_us[0]; q[3] = US();
        double m = 2.0 * t * 512 * 1536, us = q[3] - q[0];
        printf("feed-forward block, sums over %4d: %.1f ms = %.2f GMAC/s (quantize %.1f, layer 1 %.1f, layer 2 %.1f; unpacking %.1f of it)\n", seg, us / 1e3, m / us / 1e3, (q[1] - q[0]) / 1e3, (q[2] - q[1]) / 1e3, (q[3] - q[2]) / 1e3, u / 1e3);
    }
    heap_caps_free(x); heap_caps_free(y);
    for (int i = 0; i < 2; i++) { linear_t *l = i ? &out : &in; heap_caps_free(l->w); heap_caps_free(l->f); heap_caps_free(l->s); heap_caps_free(l->b); }
}
void app_main(void) {
    go = xSemaphoreCreateBinary(); done = xSemaphoreCreateBinary();
    xTaskCreatePinnedToCore(worker, "core1", 8192, NULL, 5, NULL, 1);
    tile[0] = mem(1536 * 16, SRAM); H8 = mem(64 * 1536, SRAM); tile[1] = mem(1536 * 16, SRAM); A8 = mem(64 * 512, SRAM);
    for (int i = 0; i < 4096; i++) { float v = (i - 2048) / 128.0f, s = (log1pf(expf(v - 4)) - 0.08f * v - 0.035f) / H_SCALE; LUT8[i] = s > 127 ? 127 : s < -127 ? -127 : lrintf(s); }
    for (;;) { bench(); vTaskDelay(pdMS_TO_TICKS(3000)); }
}
