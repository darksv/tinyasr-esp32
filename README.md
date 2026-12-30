# tinyasr-esp32

Polish speech recognition with [tinyasr](https://github.com/dkaraush/tinyasr) (Zipformer2 transducer, Apache-2.0) on
the Waveshare ESP32-S3-Touch-AMOLED-1.75C: 8 MB of octal PSRAM, 32 MB of quad flash, no SD card.

State: the encoder runs on a PC in the arithmetic of the board. It has not run on the board yet, and there is no
decoder, VAD, feature extraction or firmware here. What was measured on the board is in `bench/`.

| Path | |
|---|---|
| `tools/pack_model.py` | `.tzf` to the flash image: int4 with a Huffman code per matrix, tokens of one language |
| `src/encoder.c` | the encoder, the same code for the board and the PC |
| `src/kernels.h`, `kernels_host.c` | the vector kernels and their emulation (sums saturate at 20 bits as in QACC) |
| `host/` | runs the C encoder inside tinyasr: comparison, calibration, error of every module |
| `bench/` | speed tests for the board: kernels, feed-forward block and flash (2), attention, convolution, Huffman (3) |

## On a PC

Not in Git: `models/pl-cs-sk.tzf`, `models/silero_vad.onnx`, test recordings, and `third_party/original` (tinyasr at
commit c2e03f26442ab2e4b9e14c3919a85eede2f86d84). Then:

    python tools/tinyasr.py
    sh tools/check.sh models/kal.pcm models/clean.pcm models/noisy.pcm
    python tools/wer.py tools/tekst.txt out/clean_10.txt
    host/target/release/host modules models/pl.bin models/clean.pcm

## Measured

On the PC, synthetic speech (52 s, one voice, clean and with noise), pieces of at most 10 s; 108 words:

| | original | ours |
|---|---|---|
| word errors, clean / noisy | 12 / 12 | 6 / 5 |
| the same with pieces of 20 s | 8 / 8 | 5 / 7 |

The sample is far too small to say that ours is better; it shows no loss. Real recordings have not been tried.
Encoder output: 11 to 12 dB above the difference from the original.

Image 31.35 MB, 2.20 MB of flash left for the firmware and the VAD. Memory for a 12 s piece: 3.1 MB of PSRAM, 261 KB of
internal RAM.

On the board (`bench/`, 240 MHz, both cores): kernel 6.4 GMAC/s, feed-forward block 2.76 GMAC/s, Huffman 36.6 MB/s of
int4 with reading the flash, flash through the cache 31.6 MB/s, PSRAM to SRAM 84 MB/s.

## What the numbers taught

- The front end needs 15 bits between its convolutions. With 8, the encoder's input is 13 dB above the error, and that
  error dominates everything after it.
- Swoosh must go on as a line beyond the table: the second convolution reaches far below -16.
- `host modules` puts the original's state into ours before every module, so each error is that module's alone. The
  largest left are the feed-forward blocks with large peaks (layers 8 to 11).
- Reading weights above 16 MB through the cache needs `CONFIG_BOOTLOADER_CACHE_32BIT_ADDR_QUAD_FLASH` (experimental).

## Next

Goal: live transcription on the board with the text on its AMOLED, a sentence or at most about 10 s at a time.

1. `kernels_esp.S` from `bench/bench2` and `bench/bench3`, the image in a flash partition, the encoder timed on the
   board and its output compared with the PC.
2. Features, decoder (LSTM and joiner, int8), text.
3. VAD: Silero is 2.2 MB as floats and has to shrink. Then the microphone.
4. The text on the display (CO5300).
5. Word errors on real recordings.
