// The vector kernels of the encoder: PIE assembly on the ESP32-S3, the same arithmetic in kernels_host.c on a PC.
// Pointers are 16-byte aligned. Sums saturate at 20 bits, as the QACC register does.
#pragma once
#include <stdint.h>

// The kernels return their sums times K_ONE.
#ifdef ESP_PLATFORM
#define K_ONE 4096.0f
#else
#define K_ONE 1.0f
#endif

// 16 sums over k32 * 32 steps p of a[p] * w[p * 16 + lane]
void k_panel(const int8_t *a, const int8_t *w, int32_t *out, int k32);
// t rows of a (k32 * 32 apart) times a panel, in 16 bits: v = sat(clamp((sum + 20 >> 4) * st >> 15, nlim, lim) * mul >> sar + b)
// (20: what the two shifts lose on average)
typedef struct { int16_t st, lim, nlim, sar; } k_row_t;                 // of a row; rows are rstep apart
typedef struct { _Alignas(16) int16_t mul[16], b[16]; int16_t lo, hi, tmp[38]; } k_out_t;  // of a panel; lo, hi: -2048, 2047
// x = sat(x + v), xs values from row to row
void k_add_rows(const int8_t *a, const int8_t *w, int k32, k_out_t *o, const k_row_t *r, int rstep, int t, int16_t *x, int xs);
// h = mid[clamp(v, lo, hi)]
void k_map_rows(const int8_t *a, const int8_t *w, int k32, k_out_t *o, const k_row_t *r, int rstep, int t, int8_t *h, int hs, const int8_t *mid);
// 16 columns of t rows: a = a * g >> 7 (g: 0 to 127); lo, hi: the least and the largest of each column
void k_gate(int16_t *a, const int8_t *g, int t, int16_t *lo, int16_t *hi);
// q (rows step apart) = ((a * mul >> sar) + 128) >> 8
void k_columns8(const int16_t *a, const int16_t *mul, int sar, int t, int8_t *q, int step);
// 16 sums over taps u of x[u * stride + lane] * w[u * 16 + lane]
void k_depthwise(const int8_t *x, const int8_t *w, int32_t *out, int taps, int stride);
// the same for a 7 x 7 patch: rows of taps x[u * stride + lane], the next row at x + row
void k_patch7(const int8_t *x, const int8_t *w, int32_t *out, int stride, int row);
// n (a multiple of 16) int16 to int8 with the largest at 127; returns the step of the result
float k_round8(const int16_t *x, int8_t *q, int n);
// groups of 64 steps of 16 int4 codes (offset by 8) to int8: (code * 16 * f[group * 16 + lane]) >> 7
void k_unpack(const uint8_t *src, int8_t *dst, const int8_t *f, int groups);
// words * 4 bytes of two int4 codes; tab[next 12 bits] = byte | bits used << 8. Goes on from s, at first {in + 2, in[0], in[1], 0}
typedef struct { const uint32_t *in; uint32_t lo, hi, used; } k_huff_t;
void k_huffman(k_huff_t *s, uint8_t *out, const uint16_t *tab, int words);
// len bytes of the model image from off. Good until a call for a place more than 1 MB away (on the board the image is
// seen through a window that moves). One core at a time.
const uint8_t *k_image(uint32_t off, uint32_t len);
// f(arg, 0) and f(arg, 1), one per core
void k_both(void (*f)(void *arg, int core), void *arg);
