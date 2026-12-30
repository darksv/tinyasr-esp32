// Runs the encoder on the features in test.bin (host dump) and compares it with the PC.
#include <math.h>
#include <stdio.h>
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "encoder.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

extern const uint8_t TEST[] asm("_binary_test_bin_start");
static encoder_t enc;

void app_main(void) {
    size_t nf = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) - 16384, ns = 7 << 20;
    void *pf = heap_caps_aligned_alloc(64, nf, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT), *ps = heap_caps_aligned_alloc(64, ns, MALLOC_CAP_SPIRAM);
    const char *err = encoder_init(&enc, pf, nf, ps, ns);
    const int *h = (const int *)TEST;
    int t = h[0], n = h[1];
    const float *feats = (const float *)(h + 2), *want = feats + t * 80;
    float *out = heap_caps_malloc((n + 1) * 512 * 4, MALLOC_CAP_SPIRAM);
    for (;; vTaskDelay(300)) {
        printf("\n=== encoder: %s, internal %u KB, PSRAM %u KB\n", err ? err : "ok", (unsigned)(nf >> 10), (unsigned)(ns >> 10));
        if (err || !out) continue;
        enc.fast.peak = enc.slow.peak = 0;
        int64_t t0 = esp_timer_get_time();
        int got = encoder_run(&enc, feats, t, out);
        double s = (esp_timer_get_time() - t0) / 1e6, sig = 0, dif = 0;
        for (int i = 0; i < got * 512; i++) { sig += want[i] * want[i]; dif += (want[i] - out[i]) * (want[i] - out[i]); }
        printf("%d of %d frames, %.2f s for %.2f s of audio (%.2f), difference from the PC: %.1f dB below the signal\n", got, n, s, t / 100.0, s * 100 / t, 10 * log10(sig / (dif + 1e-9)));
        void encoder_times(void);
        encoder_times();
        printf("memory: internal %u KB wanted, PSRAM %u KB\n", (unsigned)(enc.fast.peak >> 10), (unsigned)(enc.slow.peak >> 10));
    }
}
