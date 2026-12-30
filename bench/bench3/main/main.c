// The parts of tinyasr's encoder not measured yet, at the real sizes for 10 s of audio: unpacking, attention,
// convolution, front end, residual sums.
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

void pie_panel(const int8_t *a, const int8_t *w, void *acc, int k32);
void pie_depthwise(const int8_t *x, const int8_t *w, void *acc, int taps, int stride);
void huff_decode(const uint32_t *in, uint8_t *out, const uint16_t *tab, int words);
extern const uint8_t HUFF[] asm("_binary_huff_bin_start"), RAW[] asm("_binary_raw_bin_start");
#define SRAM (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)
#define PSRAM MALLOC_CAP_SPIRAM
#define US() esp_timer_get_time()
#define ACC uint32_t acc[16] __attribute__((aligned(16)))
#define SPLIT(i, n, c) for (int i = (c) * (n) / 2; i < ((c) + 1) * (n) / 2; i++)

static void *mem(size_t n, uint32_t caps) {
    void *p = heap_caps_aligned_alloc(64, n + 64, caps);
    if (!p) { printf("out of memory: %u of %u\n", (unsigned)n, (unsigned)heap_caps_get_largest_free_block(caps)); vTaskDelay(portMAX_DELAY); }
    return p;
}
typedef void (*job_t)(void *arg, int core);
static job_t job; static void *job_arg; static SemaphoreHandle_t go, done;
static void worker(void *x) { for (;;) { xSemaphoreTake(go, portMAX_DELAY); job(job_arg, 1); xSemaphoreGive(done); } }
static double run2(job_t f, void *arg) { int64_t t = US(); job = f; job_arg = arg; xSemaphoreGive(go); f(arg, 0); xSemaphoreTake(done, portMAX_DELAY); return (US() - t) / 1e3; }
static inline __attribute__((always_inline)) void lanes(const uint32_t *w, int32_t *o) {
    for (int h = 0; h < 2; h++, w += 8, o += 8) {
        uint32_t a = w[0], b = w[1], c = w[2], d = w[3], e = w[4];
        o[0] = a << 12; o[1] = (b << 24) | ((a >> 20) << 12); o[2] = (b << 4) & ~4095u; o[3] = (c << 16) | ((b >> 28) << 12);
        o[4] = (d << 28) | ((c >> 16) << 12); o[5] = (d << 8) & ~4095u; o[6] = (e << 20) | ((d >> 24) << 12); o[7] = e & ~4095u;
    }
}
static inline int fround(float x) { int r; __asm__("round.s %0, %1, 0" : "=a"(r) : "f"(x)); return r; }
static int8_t LUT8[4096], E8[641]; static uint16_t E16[641]; static uint8_t SIG[4096];
static inline int8_t lut(float v) { int d = fround(v * 128) + 2048; return LUT8[d < 0 ? 0 : d > 4095 ? 4095 : d]; }

typedef struct { int layers, t, tp, h, hid, d, k; } stack_t_;
static const stack_t_ ST[4] = {{2, 500, 512, 4, 144, 192, 31}, {4, 250, 256, 4, 192, 256, 31}, {6, 125, 128, 4, 288, 384, 15}, {3, 63, 64, 8, 384, 512, 15}};
static const stack_t_ *S;
static int8_t *Q, *KP, *V, *W, *G, *Y, *DW; static float *sq, *sk, *pq, *pt, *wscale, *out; static int16_t *Z;

// ---- attention weights: softmax of q . k / scale + position scores, as int8 rows (127 = the largest) with a scale
static void att_job(void *arg, int c) {
    ACC; int32_t o[16]; static float sc[2][512]; float *s = sc[c]; int t = S->t, np = 2 * t - 1;
    SPLIT(h, S->h, c) {
        const int8_t *kp = KP + h * S->tp * 32; const float *k = sk + h * S->tp, *p = pt + c * 4 * 1024;
        for (int i = 0; i < t; i++) {
            const int8_t *q = Q + (h * t + i) * 32; float a = sq[h * t + i], mx = -1e9f; const float *r = pq + (h * t + i) * 4;
            const float *p0 = p + t - 1 - i, *p1 = p0 + np, *p2 = p1 + np, *p3 = p2 + np; float r0 = r[0], r1 = r[1], r2 = r[2], r3 = r[3];
            for (int j = 0; j < t; j += 16) {
                pie_panel(q, kp + j * 32, acc, 1); lanes(acc, o); int m = t - j < 16 ? t - j : 16;
                for (int l = 0; l < m; l++) { float v = o[l] * (a * k[j + l]) + r0 * p0[j + l] + r1 * p1[j + l] + r2 * p2[j + l] + r3 * p3[j + l]; s[j + l] = v; if (v > mx) mx = v; }
            }
            int8_t *w = W + (size_t)(h * t + i) * S->tp; uint32_t sum = 0; float top = mx * 64;
            for (int j = 0; j < t; j++) { int d = fround(top - s[j] * 64); if (d > 640) d = 640; w[j] = E8[d]; sum += E16[d]; }
            for (int j = t; j < S->tp; j++) w[j] = 0;
            wscale[h * t + i] = 65535.0f / 127 / sum;
        }
    }
}
// ---- weights times values: 12 values of each head
static void val_job(void *arg, int c) {
    ACC; int32_t o[16]; int t = S->t;
    SPLIT(h, S->h, c) for (int i = 0; i < t; i++) {
        pie_panel(W + (size_t)(h * t + i) * S->tp, V + h * S->tp * 16, acc, S->tp / 32); lanes(acc, o);
        float a = wscale[h * t + i] / 4096, *y = out + i * S->h * 12 + h * 12; for (int l = 0; l < 12; l++) y[l] = o[l] * a;
    }
}
// ---- the non-linear attention: head 0 times all hidden channels
static void nl_job(void *arg, int c) {
    ACC; int32_t o[16]; int np = S->hid / 16;
    SPLIT(i, S->t, c) for (int p = 0; p < np; p++) {
        pie_panel(W + (size_t)i * S->tp, V + p * S->tp * 16, acc, S->tp / 32); lanes(acc, o);
        float a = wscale[i] / 4096, *y = out + i * S->hid + p * 16; for (int l = 0; l < 16; l++) y[l] = o[l] * a;
    }
}
// ---- convolution: gate (int16 in PSRAM), 1 pass inside, 2 near the ends, swoosh
static void gate_job(void *arg, int c) {
    int d = S->d;
    SPLIT(i, S->t, c) { const int16_t *x = Z + i * 2 * d, *y = x + d; int8_t *g = G + (i + 15) * d; for (int j = 0; j < d; j++) g[j] = (x[j] * SIG[(y[j] >> 4) + 2048]) >> 16; }
}
static void conv_job(void *arg, int c) {
    ACC; int32_t o[16], o2[16]; int d = S->d, k = S->k;
    SPLIT(i, S->t, c) for (int p = 0; p < d; p += 16) {
        const int8_t *x = G + (i + 15 - k / 2) * d + p, *w = DW + p * k; int8_t *y = Y + i * d + p;
        pie_depthwise(x, w, acc, k, d); lanes(acc, o);
        if (i < k || i >= S->t - k) { pie_depthwise(x, w, acc, k / 2 + 1, d); lanes(acc, o2); for (int l = 0; l < 16; l++) y[l] = lut((o[l] + o2[l]) * 1e-9f + 0.01f); }
        else for (int l = 0; l < 16; l++) y[l] = lut(o[l] * 1e-9f + 0.01f);
    }
}
// ---- residual: x += y; both float in PSRAM, one pass over the rows of a layer
static void add_job(void *arg, int c) { int n = S->t * S->d; float *x = arg, *y = x + n; SPLIT(i, n, c) x[i] += y[i]; }
// the same with int16 in PSRAM, y coming from blocks of 16 rows in SRAM
void pie_add16(int16_t *x, const int16_t *y, int n8);
static int16_t *yb[2];
static void add16_job(void *arg, int c) { int d = S->d, b = (S->t + 15) / 16; int16_t *x = arg; SPLIT(i, b, c) { int n = S->t - i * 16 < 16 ? S->t - i * 16 : 16; pie_add16(x + i * 16 * d, yb[c], n * d / 8); } }
// ---- front end for 1 s: calls with the real sizes on dummy data
typedef struct { int k32, panels, pos; } fe_t;
static void fe_job(void *arg, int c) {
    const fe_t *f = arg; ACC; int32_t o[16]; int8_t *im = c ? Y : G + 40000, *w = c ? V : G; int n = 2432 / (f->k32 * 32);
    SPLIT(p, f->panels, c) for (int i = 0; i < f->pos; i++) {
        int8_t *a = im + (i % n) * f->k32 * 32; if (p == c * f->panels / 2) memcpy(a, w + (i & 63) * 16, f->k32 * 32);
        pie_panel(a, w, acc, f->k32); lanes(acc, o); int8_t *y = im + 2600 + (i & 63) * 16; for (int l = 0; l < 16; l++) y[l] = lut(o[l] * 1e-9f + 0.01f);
    }
}
static void fedw_job(void *arg, int c) { ACC; int32_t o[16]; int8_t *im = c ? Y : G + 40000; SPLIT(i, 50 * 19 * 8, c) { pie_depthwise(im, im + 1600, acc, 49, 16); lanes(acc, o); int8_t *y = im + 3200 + (i & 63) * 16; for (int l = 0; l < 16; l++) y[l] = lut(o[l] * 1e-9f); } }

// ---- Huffman: 4 chunks per core, from flash
static uint8_t *hbuf[2]; static uint16_t *TAB; static int hbad;
static void huff_job(void *arg, int c) {
    const uint32_t *at = (const uint32_t *)(HUFF + 8192);
    for (int r = 0; r < 8; r++) for (int i = c; i < 8; i += 2) huff_decode((const uint32_t *)(HUFF + 8192 + 36 + at[i]), hbuf[c], TAB, 2048);
}
static void rnd(void *p, size_t n) { esp_fill_random(p, n); }
static float frnd(void) { return (int)(esp_random() % 2001) / 1000.0f - 1; }

static void bench(void) {
    printf("\n=== piebench3: free internal %u KB ===\n", (unsigned)(heap_caps_get_free_size(SRAM) / 1024));
    TAB = mem(8192, SRAM); memcpy(TAB, HUFF, 8192); for (int c = 0; c < 2; c++) hbuf[c] = mem(8192, SRAM);
    hbad = 0; const uint32_t *at = (const uint32_t *)(HUFF + 8192);
    for (int i = 0; i < 8; i++) { huff_decode((const uint32_t *)(HUFF + 8192 + 36 + at[i]), hbuf[0], TAB, 2048); hbad += memcmp(hbuf[0], RAW + i * 8192, 8192) != 0; }
    double hu = run2(huff_job, NULL), rate = 8 * 65536 / hu / 1e3;
    printf("Huffman: %d of 8 chunks wrong, %.1f MB/s of int4 on 2 cores, reading flash included: %.0f ms for the 28.75 MB of the model\n", hbad, rate, 28.75e3 / rate);
    heap_caps_free(TAB); heap_caps_free(hbuf[0]); heap_caps_free(hbuf[1]);
    double tot[6] = {0}, r16 = 0;
    for (int n = 0; n < 4; n++) {
        S = &ST[n]; int t = S->t, h = S->h; double ms[6];
        // attention weights
        Q = mem(h * t * 32, SRAM); KP = mem(h * S->tp * 32, SRAM); pt = mem(8 * 1024 * 4, SRAM); sq = mem(h * t * 4, SRAM); sk = mem(h * S->tp * 4, SRAM);
        pq = mem(h * t * 16, PSRAM); W = mem((size_t)h * t * S->tp, PSRAM); wscale = mem(h * t * 4, SRAM);
        rnd(Q, h * t * 32); rnd(KP, h * S->tp * 32);
        for (int i = 0; i < h * t; i++) sq[i] = 2e-3f / 4096;
        for (int i = 0; i < h * S->tp; i++) sk[i] = 5e-3f;
        for (int i = 0; i < h * t * 4; i++) pq[i] = frnd();
        for (int i = 0; i < 8 * 1024; i++) pt[i] = frnd();
        memcpy(pt + 4096, pt, 4 * 4096); // the same position table for both cores: only the first head of each is checked
        ms[0] = run2(att_job, NULL);
        float err = 0;
        for (int i = 0; i < t; i += 37) {
            static double s[512]; double mx = -1e9, sum = 0;
            for (int j = 0; j < t; j++) {
                int32_t v = 0; for (int p = 0; p < 32; p++) v += Q[i * 32 + p] * KP[(j & ~15) * 32 + p * 16 + (j & 15)];
                s[j] = v * 1e-5; for (int c = 0; c < 4; c++) s[j] += pq[i * 4 + c] * pt[c * (2 * t - 1) + t - 1 - i + j]; if (s[j] > mx) mx = s[j];
            }
            for (int j = 0; j < t; j++) sum += exp(s[j] - mx);
            for (int j = 0; j < t; j++) { float e = fabs(W[(size_t)i * S->tp + j] * wscale[i] - exp(s[j] - mx) / sum) * sum; if (e > err) err = e; }
        }
        heap_caps_free(Q); heap_caps_free(KP); heap_caps_free(pt); heap_caps_free(sq); heap_caps_free(sk); heap_caps_free(pq);
        // values
        V = mem(S->tp * (S->hid > h * 16 ? S->hid : h * 16) + 64, SRAM); rnd(V, S->tp * S->hid); out = mem(t * S->hid * 4, PSRAM);
        ms[1] = 2 * run2(val_job, NULL); ms[2] = run2(nl_job, NULL);
        heap_caps_free(V); heap_caps_free(W); heap_caps_free(wscale); heap_caps_free(out);
        // convolution
        size_t gs = (t + 32) * S->d; G = mem(gs, SRAM); Y = mem(t * S->d, SRAM); DW = mem(S->d * S->k + 32, SRAM); Z = mem(t * S->d * 4, PSRAM);
        memset(G, 0, gs); rnd(DW, S->d * S->k); rnd(Z, t * S->d * 4);
        ms[3] = 2 * run2(gate_job, NULL); ms[4] = 2 * run2(conv_job, NULL); int bad = 0;
        for (int i = S->k; i < t - S->k; i += 7) for (int j = 0; j < S->d; j += 5) {
            int v = 0; for (int u = 0; u < S->k; u++) v += G[(i + 15 - S->k / 2 + u) * S->d + j] * DW[(j & ~15) * S->k + u * 16 + (j & 15)];
            bad += abs(Y[i * S->d + j] - lut(v * 4096 * 1e-9f + 0.01f)) > 0;
        }
        heap_caps_free(G); heap_caps_free(Y); heap_caps_free(DW); heap_caps_free(Z);
        float *x = mem(t * S->d * 8, PSRAM); memset(x, 0, t * S->d * 8); ms[5] = 14 * run2(add_job, x); heap_caps_free(x);
        int16_t *z = mem(t * S->d * 2, PSRAM); memset(z, 0, t * S->d * 2); for (int c = 0; c < 2; c++) { yb[c] = mem(16 * S->d * 2, SRAM); for (int i = 0; i < 16 * S->d; i++) yb[c][i] = i - 900; }
        double m16 = 0; for (int i = 0; i < 14; i++) m16 += run2(add16_job, z); int wrong = 0;
        for (int i = 0; i < t * S->d; i++) wrong += z[i] != 14 * (i % (16 * S->d) - 900) && abs(z[i]) < 32767;
        heap_caps_free(z); heap_caps_free(yb[0]); heap_caps_free(yb[1]); r16 += S->layers * m16;
        printf("14 int16 sums: %.1f ms, %d wrong\n", m16, wrong);
        printf("stack t=%3d d=%3d, one layer: attention weights %.1f ms (largest error %.4f of the peak), values %.1f, nonlinear %.1f, gates %.1f, convolutions %.1f (%d wrong), residuals %.1f ms\n", t, S->d, ms[0], err, ms[1], ms[2], ms[3], ms[4], bad, ms[5]);
        for (int i = 0; i < 6; i++) tot[i] += S->layers * ms[i];
        vTaskDelay(1);
    }
    double all = 0; for (int i = 0; i < 6; i++) all += tot[i];
    printf("all 15 layers, 10 s of audio: weights %.0f, values %.0f, nonlinear %.0f, gates %.0f, convolutions %.0f, residuals %.0f = %.0f ms\n", tot[0], tot[1], tot[2], tot[3], tot[4], tot[5], all);
    printf("all int16 residuals: %.0f ms\n", r16);
    G = mem(90000, SRAM); Y = mem(8192, SRAM); V = mem(40000, SRAM); rnd(G, 90000); rnd(V, 40000);
    static const fe_t FE[] = {{1, 1, 100 * 80}, {3, 2, 50 * 39}, {9, 8, 50 * 19}, {4, 24, 50 * 19}, {12, 8, 50 * 19}, {76, 12, 50}};
    double fe = 0; printf("front end, 1 s of audio:"); for (int i = 0; i < 6; i++) { double m = run2(fe_job, (void *)&FE[i]); fe += m; printf(" %.1f", m); }
    double m = run2(fedw_job, NULL); printf(" + depthwise %.1f = %.1f ms\n", m, fe + m);
    heap_caps_free(G); heap_caps_free(Y); heap_caps_free(V);
}
void app_main(void) {
    go = xSemaphoreCreateBinary(); done = xSemaphoreCreateBinary(); xTaskCreatePinnedToCore(worker, "core1", 8192, NULL, 5, NULL, 1);
    for (int i = 0; i < 4096; i++) { float v = (i - 2048) / 128.0f, s = (log1pf(expf(v - 1)) - 0.08f * v - 0.313f) / (12.0f / 127); LUT8[i] = s > 127 ? 127 : s < -127 ? -127 : lrintf(s); SIG[i] = lrintf(255 / (1 + expf(-v))); }
    for (int i = 0; i <= 640; i++) { E8[i] = lrintf(127 * expf(-i / 64.0f)); E16[i] = lrintf(65535 * expf(-i / 64.0f)); }
    for (;;) { bench(); vTaskDelay(pdMS_TO_TICKS(3000)); }
}
