// The Zipformer2 encoder of tinyasr (full context) in int8 / int16, for the ESP32-S3. Reads the image of
// tools/pack_model.py.
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct { uint8_t *p; size_t size, at, peak, top; } arena_t;  // 64-byte aligned, top: taken from the end; peak counts what did not fit, too

enum { ENC_LAYERS = 15, ENC_SLOTS = 8, ENC_FRONT = 5, ENC_ENTRIES = 560, ENC_KEPT = 8, ENC_CALIB = 1 + ENC_FRONT + ENC_LAYERS * ENC_SLOTS };

typedef struct {
    const void *dir;          // the image's directory, copied to PSRAM
    int entries;
    uint32_t hash[ENC_ENTRIES]; // of the entries' names: found without reading slow memory
    arena_t fast, slow;       // internal SRAM (falls back to slow), PSRAM
    float calib[ENC_CALIB];   // largest absolute values: residual state, front end, then ENC_SLOTS per layer
    int block;                // rows of the front end computed at a time
    int calibrate;            // PC only: raises calib to what it meets
    float tanh_[1025], sigm[1025];
    int16_t swoosh[2][4096];  // L, R
    uint8_t e8[641];
    uint16_t e16[641];
    int8_t sig[4096];         // 127 sigmoid(i / 128)
    // the text decoder's weights and the kernels of the convolutions stay at the end of slow memory from piece to piece,
    // unless the encoder needs the place
    uint8_t *kept[ENC_KEPT + 2 * ENC_LAYERS]; size_t keep;
} encoder_t;

// Reads the image through k_image. 0, or what is wrong with it.
const char *encoder_init(encoder_t *e, void *fast, size_t nfast, void *slow, size_t nslow);
// feats: t x 80 log-mel features (t >= 9); out: 512 values for each of the returned frames (25 a second), 0: out of memory.
extern int encoder_states;                         // prints a digest of the state after every step
void state_floats(const char *what, const float *x, int n);
int encoder_run(encoder_t *e, const float *feats, int t, float *out);
// CRC-32 of the codes of matrix i, its name hash in *hash; 0 past the end (*hash 0: not a matrix).
int encoder_crc(encoder_t *e, int i, uint32_t *hash, uint32_t *crc);
