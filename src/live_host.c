// The device's whole path on a PC: a recording in, lines of text out (host live)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "speech.h"
int live_run(const int16_t *x, int n, int longest, char *out, int size) {
    static speech_t s;
    enum { RING = 1248, NS = 32 << 20 };
    int nf = (getenv("FAST") ? atoi(getenv("FAST")) : 240) << 10;  // KB of internal memory
    void *f = _aligned_malloc(nf, 64), *p = _aligned_malloc(NS, 64);
    const char *err = speech_init(&s, f, nf, p, NS, RING, longest);
    if (err) { snprintf(out, size, "%s", err); return 0; }
    encoder_states = getenv("STATES") != NULL;
    int at = 0, behind = getenv("BEHIND") ? atoi(getenv("BEHIND")) : 0;  // chunks waiting before a piece is taken
    for (int i = 0;;) {
        int last = i + CHUNK > n && !s.waiting, k = last || (int)(s.head - s.from) >= behind ? speech_next(&s, last, out + at, size - at) : -1;
        if (k >= 0) { fprintf(stderr, "%5.1f s, %5.2f s long, %3d tokens:%s\n", s.from * 0.032, s.seconds, s.tokens, out + at); at += k; }
        else if (last) break;
        static const int16_t silence[CHUNK];
        if (!last) { speech_push(&s, i + CHUNK > n ? silence : x + i); i += CHUNK; }
    }
    fprintf(stderr, "%d tokens, %d passes; PSRAM %d KB for the models\n", decoder_steps, decoder_passes, (int)(s.enc.slow.peak >> 10));
    return at;
}
