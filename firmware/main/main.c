// Starts the board, the recognizer and the tasks of the application (app/, in Rust).
// With main/test.pcm (s16le, 16 kHz) that recording is heard first, at the speed of the microphone.
#include <stdio.h>
#include "board.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "speech.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

void mic_task(void *);
void status_task(void *);
void app_run(const char *error);

static speech_t asr;
static volatile int busy;

#ifdef SELF_TEST
extern const int16_t TEST[] asm("_binary_test_pcm_start"), TEST_END[] asm("_binary_test_pcm_end");
static void test_task(void *x) {
    int64_t t0 = esp_timer_get_time(), used = 0;
    int n = (TEST_END - TEST) / CHUNK;
    for (int i = 0; i < n; i++) {
        while (esp_timer_get_time() - t0 < (int64_t)i * 32000) vTaskDelay(1);
        int64_t t = esp_timer_get_time();
        speech_push(&asr, TEST + i * CHUNK);
        used += esp_timer_get_time() - t;
    }
    printf("recording heard; %.2f ms per 32 ms for the VAD; stack left %u\n", used / 1e3 / n, (unsigned)uxTaskGetStackHighWaterMark(NULL));
    mic_task(NULL);
}
#define MIC_TASK test_task
#else
#define MIC_TASK mic_task
#endif

void sleep_ms(int ms) { vTaskDelay(pdMS_TO_TICKS(ms) + 1); }
void asr_push(const int16_t *x) { speech_push(&asr, x); }
int asr_speaking(void) { return asr.speaking; }
int asr_busy(void) { return busy; }
int asr_next(char *text, int size) {
    int64_t t = esp_timer_get_time();
    busy = 1;
    int n = speech_next(&asr, 0, text, size);
    busy = 0;
    if (n < 0) return n;
    float s = (esp_timer_get_time() - t) / 1e6f, late = (asr.head - asr.from) * 0.032f;
    printf("%.1f s heard, %.1f s behind: %.2f s for %.2f s (%.2f), encoder %.2f s, %d tokens:%s\n", asr.head * 0.032f, late, s, asr.seconds, s / asr.seconds, asr.encoder, asr.tokens, text);
    printf("   decoder %.2f s; stack left %u; internal %u KB wanted, PSRAM %u KB\n", s - asr.encoder, (unsigned)uxTaskGetStackHighWaterMark(NULL), (unsigned)(asr.enc.fast.peak >> 10), (unsigned)(asr.enc.slow.peak >> 10));
#ifdef ENCODER_TIMES
    void encoder_times(void);
    encoder_times();
    extern int k_remaps, k_remap_us;
    printf("  %d moves of the window, %d ms\n", k_remaps, k_remap_us / 1000); k_remaps = k_remap_us = 0;
#endif
    return n;
}
void app_main(void) {
    const char *err = board_init();
    printf("board: %s\n", err ? err : "ok");
    xTaskCreatePinnedToCore(status_task, "status", 4096, NULL, 3, NULL, 0);
    if (!err) {
        TaskHandle_t t;
        // the rest of the internal memory is for the encoder
        static StackType_t stack[20480] __attribute__((aligned(16)));
        static StaticTask_t tcb;
        size_t nf = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) - 1024, ns = heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM) - 65536;
        void *pf = heap_caps_aligned_alloc(64, nf, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT), *ps = heap_caps_aligned_alloc(64, ns, MALLOC_CAP_SPIRAM);
        err = pf && ps ? speech_init(&asr, pf, nf, ps, ns, 1248, 468) : "out of memory";
        printf("recognizer: %s; internal %u KB (%u left), PSRAM %u KB of which %u for the models\n", err ? err : "ok", (unsigned)(nf >> 10), (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) >> 10), (unsigned)(ns >> 10), (unsigned)(asr.enc.slow.size >> 10));
        if (!err) t = xTaskCreateStaticPinnedToCore(MIC_TASK, "mic", sizeof stack, NULL, 6, stack, &tcb, 0), (void)t;
    }
    app_run(err);
}
