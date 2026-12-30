// Speech to text on the device: log-mel features, the Silero VAD, the transducer's text decoder, and the cutting of a
// microphone's audio into pieces for the full-context encoder.
#pragma once
#include "encoder.h"

enum { MEL = 80, CHUNK = 512, FRAME = 640 };       // VAD step, encoder output frame (samples)

// ---- features (100 rows a second)
typedef struct { float window[400], cos_[256], sin_[256], mel[512]; uint16_t first[MEL], count[MEL]; } fbank_t;
void fbank_init(fbank_t *f);
// Rows of the n samples at x (16 kHz), with `zeros` samples of silence after them: rows of MEL values
int fbank_rows(int n);
void fbank_run(const fbank_t *f, const int16_t *x, int n, int zeros, float *out);

// ---- text decoder: greedy, with predicted durations. Token ids and their encoder frames; < 0: out of memory.
int decoder_run(encoder_t *e, const float *enc, int t, int16_t *ids, int16_t *frames, int max);
extern int decoder_steps, decoder_passes;          // tokens, passes over the vocabulary since the start
// Appends the text of the tokens (UTF-8); returns its length. A word begins with a space.
int decoder_text(encoder_t *e, const int16_t *ids, int n, char *out, int size);

// ---- voice activity
typedef struct vad vad_t;
vad_t *vad_new(encoder_t *e, void *mem, size_t n); // the weights are copied to mem (VAD_BYTES)
enum { VAD_BYTES = 384 << 10, VAD_BATCH = 8 };     // chunks at a time: most of the work is reading the weights
void vad_run(vad_t *v, const int16_t *x, float *prob);  // the probability of speech in each of the next VAD_BATCH chunks

// ---- pieces
typedef struct {
    encoder_t enc;
    fbank_t fbank;
    vad_t *vad;
    int16_t *ring; int chunks;                     // the last `chunks` chunks of audio (a multiple of VAD_BATCH)
    uint8_t *prob; int speaking;                   // of each: 0 to 254, + speech in the lowest bit
    volatile uint32_t head;                        // chunks received
    int waiting;                                   // and those after them the VAD has not seen yet
    uint32_t from;                                 // first chunk not yet transcribed
    int longest;                                   // chunks of a piece
    int16_t *audio; float *feats, *out;            // of a piece
    float seconds, encoder; int tokens;            // of the last piece; encoder: s it took (on the board)
} speech_t;
// mem: slow memory of SPEECH_BYTES(chunks, longest) + the encoder's
#define SPEECH_BYTES(chunks, longest) ((size_t)(chunks) * (CHUNK * 2 + 1) + VAD_BYTES + SPEECH_PIECE(longest) + 1024)
#define SPEECH_SAMPLES(longest) ((longest) * CHUNK)
enum { TAIL = 4800 };                              // silence added after a piece
#define SPEECH_PIECE(longest) (((size_t)SPEECH_SAMPLES(longest) * 2) + ((size_t)(SPEECH_SAMPLES(longest) + TAIL) / 160 + 2) * MEL * 4 + ((size_t)(SPEECH_SAMPLES(longest) + TAIL) / FRAME + 2) * 512 * 4)
const char *speech_init(speech_t *s, void *fast, size_t nfast, void *slow, size_t nslow, int chunks, int longest);
// Loads what stays in memory from piece to piece, so that the first piece is as fast as the others.
void speech_warm(speech_t *s);
// The next CHUNK samples, from the task of the microphone.
void speech_push(speech_t *s, const int16_t *x);
// Transcribes a piece if one is ready (finish: whatever is left). Returns the length of its text; -1: nothing to do yet.
int speech_next(speech_t *s, int finish, char *text, int size);
