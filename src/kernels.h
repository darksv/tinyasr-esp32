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
// 16 sums over taps u of x[u * stride + lane] * w[u * 16 + lane]
void k_depthwise(const int8_t *x, const int8_t *w, int32_t *out, int taps, int stride);
// the same for a 7 x 7 patch: rows of taps x[u * stride + lane], the next row at x + row
void k_patch7(const int8_t *x, const int8_t *w, int32_t *out, int stride, int row);
// n (a multiple of 16) int16 to int8 with the largest at 127; returns the step of the result
float k_round8(const int16_t *x, int8_t *q, int n);
// groups of 64 steps of 16 int4 codes (offset by 8) to int8: (code * 16 * f[group * 16 + lane]) >> 7
void k_unpack(const uint8_t *src, int8_t *dst, const int8_t *f, int groups);
// words * 4 bytes of two int4 codes; tab[next 12 bits] = byte | bits used << 8
void k_huffman(const uint32_t *in, uint8_t *out, const uint16_t *tab, int words);
// len bytes of the model image from off. Good until a call for a place more than 1 MB away (on the board the image is
// seen through a window that moves). One core at a time.
const uint8_t *k_image(uint32_t off, uint32_t len);
// f(arg, 0) and f(arg, 1), one per core
void k_both(void (*f)(void *arg, int core), void *arg);
