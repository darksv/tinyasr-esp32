// Screen and microphones of the Waveshare ESP32-S3-Touch-AMOLED-1.75C (pins and display commands: Waveshare's BSP 3.0.1).
#pragma once
#include <stdint.h>
const char *board_init(void);                 // 0, or what failed
int board_microphone(int16_t *x, int n);      // the next n samples at 16 kHz; 0: failed
void board_draw(int x0, int y0, int x1, int y1, const uint16_t *pixels);  // even x0, y0, x1, y1; waits
void board_screen(int take);                  // the screen's mutex
