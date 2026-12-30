#include "parts.h"
#include "speech.h"

// ---- FFT of 256 complex values, in place
static void fft256(const fbank_t *f, float *re, float *im) {
    enum { H = 256 };
    for (int i = 1, j = 0; i < H; i++) {
        int bit = H >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j |= bit;
        if (i < j) { float t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (int len = 2; len <= H; len <<= 1)
        for (int k = 0, st = 512 / len; k < len / 2; k++) {
            float c = f->cos_[k * st], d = f->sin_[k * st];
            for (int a = k; a < H; a += len) {
                int b = a + len / 2;
                float xr = re[b] * c - im[b] * d, xi = re[b] * d + im[b] * c;
                re[b] = re[a] - xr; im[b] = im[a] - xi;
                re[a] += xr; im[a] += xi;
            }
        }
}
static double mel_scale(double f) { return 1127.0 * log(1.0 + f / 700.0); }
void fbank_init(fbank_t *f) {
    const double pi = 3.14159265358979323846;
    for (int i = 0; i < 400; i++) f->window[i] = (float)pow(0.5 - 0.5 * cos(2 * pi * i / 399), 0.85);
    for (int i = 0; i < 256; i++) { f->cos_[i] = (float)cos(-2 * pi * i / 512); f->sin_[i] = (float)sin(-2 * pi * i / 512); }
    double lo = mel_scale(20), step = (mel_scale(7600) - lo) / (MEL + 1);
    int at = 0;
    for (int b = 0; b < MEL; b++) {
        double l = lo + b * step, c = l + step, r = c + step;
        f->first[b] = f->count[b] = 0;
        for (int i = 0; i < 256; i++) {
            double m = mel_scale(i * 16000.0 / 512);
            if (m <= l || m >= r) continue;
            if (!f->count[b]) f->first[b] = (uint16_t)i;
            f->count[b]++;
            f->mel[at++] = (float)(m <= c ? (m - l) / (c - l) : (r - m) / (r - c));
        }
    }
}
int fbank_rows(int n) { return (n + 80) / 160; }
typedef struct { const fbank_t *f; const int16_t *x; int n, all; float *out; } rows_t;
static void fbank_job(void *arg, int c) {
    const rows_t *p = arg;
    const fbank_t *f = p->f;
    FOR2(i, fbank_rows(p->all), c) {
        float w[400], re[256] = {0}, im[256] = {0}, pw[256], mean = 0;
        for (int j = 0; j < 400; j++) {
            int s = i * 160 - 120 + j;
            while (s < 0 || s >= p->all) s = s < 0 ? -s - 1 : 2 * p->all - 1 - s;
            w[j] = s < p->n ? p->x[s] * (1 / 32768.0f) : 0;
            mean += w[j];
        }
        mean /= 400;
        for (int j = 0; j < 400; j++) w[j] -= mean;
        for (int j = 399; j > 0; j--) w[j] -= 0.97f * w[j - 1];
        w[0] -= 0.97f * w[0];
        for (int k = 0; k < 200; k++) { re[k] = w[2 * k] * f->window[2 * k]; im[k] = w[2 * k + 1] * f->window[2 * k + 1]; }
        fft256(f, re, im);
        pw[0] = (re[0] + im[0]) * (re[0] + im[0]);
        for (int k = 1; k < 128; k++) {
            int nk = 256 - k;
            float er = 0.5f * (re[k] + re[nk]), ei = 0.5f * (im[k] - im[nk]), or = 0.5f * (im[k] + im[nk]), oi = 0.5f * (re[nk] - re[k]);
            float tr = or * f->cos_[k] - oi * f->sin_[k], ti = or * f->sin_[k] + oi * f->cos_[k];
            pw[k] = (er + tr) * (er + tr) + (ei + ti) * (ei + ti);
            pw[nk] = (er - tr) * (er - tr) + (ti - ei) * (ti - ei);
        }
        pw[128] = re[128] * re[128] + im[128] * im[128];
        const float *m = f->mel;
        for (int b = 0; b < MEL; b++) {
            float s = 0;
            for (int k = 0; k < f->count[b]; k++) s += *m++ * pw[f->first[b] + k];
            p->out[(size_t)i * MEL + b] = logf(maxf(s, 1.1920929e-7f));
        }
    }
}
void fbank_run(const fbank_t *f, const int16_t *x, int n, int zeros, float *out) {
    rows_t p = {f, x, n, n + zeros, out};
    k_both(fbank_job, &p);
}

// ---- Silero VAD v5 / v6: magnitudes of 4 windows of 256, 4 convolutions, an LSTM of 128
struct vad { encoder_t *e; const fbank_t *f; lin_t c[4], ih, hh; float win[256], out[129], h[128], s[128], ctx[64];
    float x[VAD_BATCH * 6 * 129], y[VAD_BATCH * 512]; int8_t hi[VAD_BATCH * 4 * 448 + 64], lo[VAD_BATCH * 4 * 448 + 64]; };
static int vad_matrix(encoder_t *e, arena_t *a, const char *name, lin_t *l) {
    const entry_t *t = find(e, name);
    if (!t) return 0;
    uint8_t *w = take(a, (size_t)t->n * t->k);
    float *s = take(a, t->n * 4), *b = take(a, t->n * 4);
    if (!w || !s || !b) return 0;
    memcpy(w, k_image(t->off, t->n * t->k), (size_t)t->n * t->k);
    halves(t->s, s, t->n);
    halves(t->b, b, t->n);
    for (uint32_t i = 0; i < t->n; i++) s[i] /= K_ONE;
    *l = (lin_t){.kind = LIN8, .n = t->n, .k = t->k, .w = w, .s = s, .b = b};
    return 1;
}
vad_t *vad_new(encoder_t *e, void *mem, size_t n) {
    arena_t a = {mem, n, 0, 0, 0};
    vad_t *v = take(&a, sizeof *v);
    if (!v) return NULL;
    memset(v, 0, sizeof *v);
    v->e = e;
    char name[8] = "vad.c0";
    for (int i = 0; i < 4; i++) { name[5] = (char)('0' + i); if (!vad_matrix(e, &a, name, v->c + i)) return NULL; }
    if (!vad_matrix(e, &a, "vad.ih", &v->ih) || !vad_matrix(e, &a, "vad.hh", &v->hh)) return NULL;
    memcpy(v->win, k_image(find(e, "vad.win")->off, 1024), 1024);
    memcpy(v->out, k_image(find(e, "vad.out")->off, 129 * 4), 129 * 4);
    return v;
}
// y = l x for `rows` rows of n values that begin at x + at[row], in 15 bits
static void wide(vad_t *v, const lin_t *l, const float *x, const int *at, int rows, int n, float *y) {
    int8_t *hi = (int8_t *)(((uintptr_t)v->hi + 15) & ~(uintptr_t)15), *lo = (int8_t *)(((uintptr_t)v->lo + 15) & ~(uintptr_t)15);
    ACC a[16], b[16];
    _Alignas(16) int8_t tile[416 * 16 + 32];
    float sx[VAD_BATCH * 4];
    for (int r = 0; r < rows; r++) {
        const float *f = x + at[r];
        float m = 1e-9f;
        for (int i = 0; i < n; i++) m = maxf(m, fabsf(f[i]));
        float k = 126.0f * 128 / m;
        sx[r] = m / 126;
        int8_t *h = hi + r * l->k, *q = lo + r * l->k;
        for (int i = 0; i < n; i++) split15(fround(f[i] * k), h + i, q + i);
        memset(h + n, 0, l->k - n); memset(q + n, 0, l->k - n);
    }
    for (int p = 0; p < l->n / 16; p++) {
        memcpy(tile, l->w + (size_t)p * l->k * 16, l->k * 16);
        for (int r = 0; r < rows; r++) {
            k_panel(hi + r * l->k, tile, a, l->k / 32);
            k_panel(lo + r * l->k, tile, b, l->k / 32);
            float *o = y + r * l->n + p * 16;
            for (int i = 0; i < 16; i++) o[i] = (a[i] + b[i] * (1 / 128.0f)) * (l->s[p * 16 + i] * sx[r]) + l->b[p * 16 + i];
        }
    }
}
void vad_run(vad_t *v, const int16_t *x, float *prob) {
    enum { B = VAD_BATCH };
    float *x1 = v->x, *y = v->y;
    int at[B * 4];
    // every chunk of the batch: a row of zeros before and after the rows of its image
    memset(x1, 0, sizeof v->x);
    for (int c = 0; c < B; c++, x += CHUNK) {
        float a[64 + CHUNK + 64], *o = x1 + c * 6 * 129;
        memcpy(a, v->ctx, sizeof v->ctx);
        for (int i = 0; i < CHUNK; i++) a[64 + i] = x[i] * (1 / 32768.0f);
        memcpy(v->ctx, a + CHUNK, sizeof v->ctx);
        for (int i = 0; i < 64; i++) a[64 + CHUNK + i] = a[62 + CHUNK - i];
        for (int t = 0; t < 4; t += 2) {  // two real windows as one complex
            float re[256], im[256];
            for (int i = 0; i < 256; i++) { re[i] = a[t * 128 + i] * v->win[i]; im[i] = a[(t + 1) * 128 + i] * v->win[i]; }
            fft256(v->f, re, im);
            for (int k = 0; k <= 128; k++) {
                int n = (256 - k) & 255;
                float ar = 0.5f * (re[k] + re[n]), ai = 0.5f * (im[k] - im[n]), br = 0.5f * (im[k] + im[n]), bi = 0.5f * (re[n] - re[k]);
                o[(t + 1) * 129 + k] = sqrtf(ar * ar + ai * ai);
                o[(t + 2) * 129 + k] = sqrtf(br * br + bi * bi);
            }
        }
    }
    int rows = 4, ch = 129;
    for (int l = 0; l < 4; l++) {
        int st = l == 1 || l == 2 ? 2 : 1, n = v->c[l].n, to = (rows - 1) / st + 1;
        for (int c = 0; c < B; c++) for (int t = 0; t < to; t++) at[c * to + t] = (c * (rows + 2) + t * st) * ch;
        wide(v, v->c + l, x1, at, B * to, 3 * ch, y);
        memset(x1, 0, (size_t)B * (to + 2) * n * 4);
        for (int c = 0; c < B; c++) for (int i = 0; i < to * n; i++) x1[(c * (to + 2) + 1) * n + i] = maxf(y[c * to * n + i], 0);
        rows = to; ch = n;
    }
    for (int c = 0; c < B; c++) at[c] = (c * 3 + 1) * 128;
    wide(v, &v->ih, x1, at, B, 128, y);
    for (int c = 0; c < B; c++) {
        float g2[512], *g = y + c * 512, z = v->out[128];
        const int first = 0;
        wide(v, &v->hh, v->h, &first, 1, 128, g2);
        for (int j = 0; j < 128; j++) {
            for (int k = 0; k < 4; k++) g[k * 128 + j] += g2[k * 128 + j];
            v->s[j] = sigmoid_t(v->e, g[128 + j]) * v->s[j] + sigmoid_t(v->e, g[j]) * tanh_t(v->e, g[256 + j]);
            v->h[j] = sigmoid_t(v->e, g[384 + j]) * tanh_t(v->e, v->s[j]);
            z += maxf(v->h[j], 0) * v->out[j];
        }
        prob[c] = 1 / (1 + expf(-z));
    }
}

// ---- pieces
#ifdef ESP_PLATFORM
#include "esp_timer.h"
static float now(void) { return esp_timer_get_time() / 1e6f; }
#else
static float now(void) { return 0; }
#endif
const char *speech_init(speech_t *s, void *pf, size_t nf, void *ps, size_t ns, int chunks, int longest) {
    size_t own = SPEECH_BYTES(chunks, longest);
    if (ns < own + (1 << 20)) return "too little memory";
    memset(s, 0, sizeof *s);
    arena_t a = {ps, own, 0, 0, 0};
    s->chunks = chunks; s->longest = longest;
    s->ring = take(&a, (size_t)chunks * CHUNK * 2); s->prob = take(&a, chunks);
    int n = SPEECH_SAMPLES(longest);
    s->audio = take(&a, (size_t)n * 2); s->feats = take(&a, (size_t)fbank_rows(n + TAIL) * MEL * 4); s->out = take(&a, (size_t)((n + TAIL) / FRAME + 2) * 512 * 4);
    void *vad = take(&a, VAD_BYTES);
    if (!vad) return "too little memory";
    fbank_init(&s->fbank);
    const char *err = encoder_init(&s->enc, pf, nf, (uint8_t *)ps + ((own + 63) & ~(size_t)63), ns - ((own + 63) & ~(size_t)63));
    if (err) return err;
    s->vad = vad_new(&s->enc, vad, VAD_BYTES);
    if (!s->vad) return "no VAD in the image";
    s->vad->f = &s->fbank;
    return NULL;
}
void speech_push(speech_t *s, const int16_t *x) {
    // the VAD sees VAD_BATCH chunks at a time; the ring holds a whole number of batches
    memcpy(s->ring + (size_t)((s->head + s->waiting) % s->chunks) * CHUNK, x, CHUNK * 2);
    if (++s->waiting < VAD_BATCH) return;
    uint32_t i = s->head % s->chunks;
    float p[VAD_BATCH];
    vad_run(s->vad, s->ring + (size_t)i * CHUNK, p);
    for (int c = 0; c < VAD_BATCH; c++) {
        s->speaking = p[c] > 0.5f || (s->speaking && p[c] > 0.35f);
        s->prob[i + c] = (uint8_t)(((int)(p[c] * 254) & ~1) | s->speaking);
    }
    s->waiting = 0;
    s->head = s->head + VAD_BATCH;
}
#define SECONDS(s) ((int)((s) * 16000 / CHUNK))
// The next piece, from *a to *b. A piece ends in a pause; it is not worth starting for less than 4 s unless the pause is
// long (reading the weights costs about 2 s whatever the length). Behind schedule, pieces are as long as they may be;
// speech without a pause is cut after 10 s.
static int next_piece(speech_t *s, int finish, uint32_t *a, uint32_t *b) {
    uint32_t n = s->head, keep = s->chunks - SECONDS(1);
    if (n - s->from > keep) s->from = n - keep;  // too slow: the oldest audio is lost
#define SPEECH(i) (s->prob[(i) % s->chunks] & 1)
    uint32_t f = s->from;
    while (f < n && !SPEECH(f)) f++;
    if (f == n) { if (n - s->from > SECONDS(0.5)) s->from = n - SECONDS(0.5); return 0; }
    *a = f - s->from > SECONDS(0.5) ? f - SECONDS(0.5) : s->from;
    uint32_t end = *a + s->longest, cut = 0;
    int quiet = 0;
    for (; f < n && f < end; f++) {
        if (!cut && f == *a + SECONDS(10)) { end = f; break; }
        quiet = SPEECH(f) ? 0 : quiet + 1;
        if (quiet == SECONDS(0.5)) cut = f + 1;
        if (quiet >= SECONDS(1.3)) { *b = cut; return 1; }
    }
    if (cut && (cut - *a >= SECONDS(4) || f == end)) { *b = cut; return 1; }
    if (f == end) {  // no pause: where speech is least likely, in the last 3 s
        *b = end;
        int low = 256;
        for (uint32_t i = end - SECONDS(3); i < end; i++) if (s->prob[i % s->chunks] <= low) { low = s->prob[i % s->chunks]; *b = i + 1; }
        return 1;
    }
    *b = n;
    return finish;
}
void speech_warm(speech_t *s) {
    int16_t ids[8], frames[8];
    memset(s->feats, 0, 32 * MEL * 4);
    int t = encoder_run(&s->enc, s->feats, 32, s->out);
    if (t) decoder_run(&s->enc, s->out, t, ids, frames, 8);
}
int speech_next(speech_t *s, int finish, char *text, int size) {
    uint32_t a, b;
    if (!next_piece(s, finish, &a, &b)) return -1;
    int n = (int)(b - a) * CHUNK;
    for (uint32_t i = a; i < b; i++) memcpy(s->audio + (size_t)(i - a) * CHUNK, s->ring + (size_t)(i % s->chunks) * CHUNK, CHUNK * 2);
    s->from = b;
    s->seconds = n / 16000.0f; s->tokens = 0;
    fbank_run(&s->fbank, s->audio, n, TAIL, s->feats);
    state_floats("features", s->feats, fbank_rows(n + TAIL) * MEL);
    float t0 = now();
    int t = encoder_run(&s->enc, s->feats, fbank_rows(n + TAIL), s->out);
    s->encoder = now() - t0;
    state_floats("encoder", s->out, t * 512);
    int16_t ids[256], frames[256];
    int k = t ? decoder_run(&s->enc, s->out, t, ids, frames, 256) : -1;
    if (k < 0) { snprintf(text, size, " [out of memory]"); return (int)strlen(text); }
    s->tokens = k;
    return decoder_text(&s->enc, ids, k, text, size);
}
