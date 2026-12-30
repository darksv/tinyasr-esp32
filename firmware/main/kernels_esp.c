// kernels.h on the ESP32-S3: PIE assembly (pie.S), a worker on the second core, the model partition through a window.
#include "kernels.h"
#include "esp32s3/rom/cache.h"
#include "esp_partition.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

void pie_panel(const int8_t *a, const int8_t *w, void *acc, int k32);
void pie_depthwise(const int8_t *x, const int8_t *w, void *acc, int taps, int stride);
void pie_unpack_panel(const uint8_t *src, int8_t *dst, const int8_t *f, int groups, const int8_t *consts);
void huff_decode(k_huff_t *s, uint8_t *out, const uint16_t *tab, int words);

// The 16 lanes of a stored QACC (20 bits each), times 4096.
static inline __attribute__((always_inline)) void lanes(const uint32_t *w, int32_t *o) {
    for (int h = 0; h < 2; h++, w += 8, o += 8) {
        uint32_t a = w[0], b = w[1], c = w[2], d = w[3], e = w[4];
        o[0] = a << 12; o[1] = (b << 24) | ((a >> 20) << 12); o[2] = (b << 4) & ~4095u; o[3] = (c << 16) | ((b >> 28) << 12);
        o[4] = (d << 28) | ((c >> 16) << 12); o[5] = (d << 8) & ~4095u; o[6] = (e << 20) | ((d >> 24) << 12); o[7] = e & ~4095u;
    }
}
IRAM_ATTR void k_panel(const int8_t *a, const int8_t *w, int32_t *out, int k32) {
    uint32_t acc[16] __attribute__((aligned(16)));
    pie_panel(a, w, acc, k32);
    lanes(acc, out);
}
IRAM_ATTR void k_depthwise(const int8_t *x, const int8_t *w, int32_t *out, int taps, int stride) {
    uint32_t acc[16] __attribute__((aligned(16)));
    pie_depthwise(x, w, acc, taps, stride);
    lanes(acc, out);
}
void pie_add_row(const int8_t *a, const int8_t *w, int k32, k_out_t *o, const k_row_t *r, int16_t *x);
void pie_map_row(const int8_t *a, const int8_t *w, int k32, k_out_t *o, const k_row_t *r, int8_t *h, const int8_t *mid);
IRAM_ATTR void k_add_rows(const int8_t *a, const int8_t *w, int k32, k_out_t *o, const k_row_t *r, int rstep, int t, int16_t *x, int xs) {
    for (; t--; a += k32 * 32, r += rstep, x += xs) pie_add_row(a, w, k32, o, r, x);
}
IRAM_ATTR void k_map_rows(const int8_t *a, const int8_t *w, int k32, k_out_t *o, const k_row_t *r, int rstep, int t, int8_t *h, int hs, const int8_t *mid) {
    for (; t--; a += k32 * 32, r += rstep, h += hs) pie_map_row(a, w, k32, o, r, h, mid);
}
void pie_gate(int16_t *a, const int8_t *g, int t, int16_t *lo, int16_t *hi);
void pie_columns8(const int16_t *a, const int16_t *mul, int sar, int t, int8_t *q, int step);
void k_gate(int16_t *a, const int8_t *g, int t, int16_t *lo, int16_t *hi) { pie_gate(a, g, t, lo, hi); }
void k_columns8(const int16_t *a, const int16_t *mul, int sar, int t, int8_t *q, int step) { pie_columns8(a, mul, sar, t, q, step); }
void pie_patch7(const int8_t *x, const int8_t *w, void *acc, int stride, int skip);
IRAM_ATTR void k_patch7(const int8_t *x, const int8_t *w, int32_t *out, int stride, int row) {
    uint32_t acc[16] __attribute__((aligned(16)));
    pie_patch7(x, w, acc, stride, row - 7 * stride);
    lanes(acc, out);
}
void pie_minmax16(const int16_t *x, int16_t *out, int n8);
void pie_round8(const int16_t *x, int8_t *q, const int16_t *consts, int n16, int sar);
IRAM_ATTR float k_round8(const int16_t *x, int8_t *q, int n) {
    int16_t e[16] __attribute__((aligned(16)));
    int m = 1;
    pie_minmax16(x, e, n / 8);
    for (int i = 0; i < 8; i++) { if (e[i] > m) m = e[i]; if (-e[i + 8] > m) m = -e[i + 8]; }
    // the largest shift with a multiplier of 15 bits
    int sar = 31 - __builtin_clz(m);
    if (((32512u << sar) / m) > 32767) sar--;
    int16_t c[2] = {(int16_t)((32512u << sar) / m), 128};
    pie_round8(x, q, c, n / 16, sar);
    return 256.0f * (1 << sar) / c[0];
}
void k_unpack(const uint8_t *src, int8_t *dst, const int8_t *f, int groups) {
    static const int8_t consts[4] = {8, 0x0f, (int8_t)0xf0, (int8_t)0x80};
    pie_unpack_panel(src, dst, f, groups, consts);
}
void k_huffman(k_huff_t *s, uint8_t *out, const uint16_t *tab, int words) { huff_decode(s, out, tab, words); }

// The data cache fetches the next lines by itself while the cores work on the last ones (functions of the chip's ROM).
void k_prefetch(int lines) {
    Cache_Disable_DCache_Autoload();
    if (!lines) return;
    const struct autoload_config a = {.ena = 1, .order = CACHE_AUTOLOAD_POSITIVE, .trigger = CACHE_AUTOLOAD_MISS_TRIGGER, .size = CACHE_AUTOLOAD_STEP(lines)};
    const struct autoload_region_config r = {.region = CACHE_AUTOLOAD_REGION0, .ena = 1, .addr = 0x3c000000, .size = 0x2000000 - 64};
    Cache_Config_DCache_Autoload(&a);
    Cache_Config_DCache_Region_Autoload(&r);
    Cache_Enable_DCache_Autoload();
}
int k_remaps, k_remap_us;
const uint8_t *k_image(uint32_t off, uint32_t len) {
    enum { WINDOW = 2 << 20 };
    static const esp_partition_t *part;
    static esp_partition_mmap_handle_t handle;
    static const uint8_t *base;
    static uint32_t from, to;
    if (base && off >= from && off + len <= to) return base + (off - from);
    if (!part) part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "model");
    int64_t t0 = esp_timer_get_time();
    if (base) esp_partition_munmap(handle);
    from = off & ~0xffffu;
    to = from + WINDOW > part->size ? part->size : from + WINDOW;
    ESP_ERROR_CHECK(esp_partition_mmap(part, from, to - from, ESP_PARTITION_MMAP_DATA, (const void **)&base, &handle));
    k_remaps++; k_remap_us += (int)(esp_timer_get_time() - t0);
    return base + (off - from);
}

static struct { void (*f)(void *, int); void *arg; SemaphoreHandle_t go, done; } job;
static void worker(void *x) {
    for (;;) { xSemaphoreTake(job.go, portMAX_DELAY); job.f(job.arg, 1); xSemaphoreGive(job.done); }
}
void k_both(void (*f)(void *, int), void *arg) {
    if (!job.go) {
        job.go = xSemaphoreCreateBinary(); job.done = xSemaphoreCreateBinary();
        xTaskCreatePinnedToCore(worker, "core1", 9216, NULL, 5, NULL, 1);
    }
    job.f = f; job.arg = arg;
    xSemaphoreGive(job.go);
    f(arg, 0);
    xSemaphoreTake(job.done, portMAX_DELAY);
}
