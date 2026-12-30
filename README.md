# tinyasr-esp32

Polish speech recognition with [tinyasr](https://github.com/dkaraush/tinyasr) (Zipformer2 transducer, Apache-2.0) on
the Waveshare ESP32-S3-Touch-AMOLED-1.75C: 8 MB of octal PSRAM, 32 MB of quad flash, no SD card.

State: live transcription runs on the board, from the microphone to the text sent to the screen, a piece of speech at a
time. Speech
from loudspeakers, heard by the board's microphone, comes out as on the PC. A person's voice has not been measured yet.
It computes for 0.93 to 1.00 s per second of speech, so it just keeps up with uninterrupted speech: the text comes about
6 s behind. 40 s of audio are kept, what is older is lost.

| Path | |
|---|---|
| `tools/pack_model.py` | `.tzf` to the flash image: int4 with a Huffman code per matrix, tokens of one language |
| `src/encoder.c` | the encoder, the same code for the board and the PC |
| `src/decoder.c` | the text decoder (LSTM transducer with predicted durations), greedy |
| `src/speech.c` | log-mel features, Silero VAD, cutting the audio into pieces |
| `src/kernels.h`, `kernels_host.c` | the vector kernels and their emulation (sums saturate at 20 bits as in QACC) |
| `host/` | runs the C encoder inside tinyasr: comparison, calibration, error of every module |
| `firmware/main` | ESP-IDF 6.1: PIE kernels, the model through a moving window of flash, microphone, display |
| `firmware/app` | the application in Rust (`no_std`, toolchain `esp`): text and status on the round screen |
| `bench/` | speed tests for the board: kernels, feed-forward block and flash (2), attention, convolution, Huffman (3) |

## On a PC

Not in Git: `models/pl-cs-sk.tzf`, `models/silero_vad.onnx`, test recordings, and `third_party/original` (tinyasr at
commit c2e03f26442ab2e4b9e14c3919a85eede2f86d84). Then:

    python tools/tinyasr.py
    sh tools/check.sh models/kal.pcm models/clean.pcm models/noisy.pcm
    python tools/wer.py tools/tekst.txt out/clean_10.txt
    host/target/release/host modules models/pl.bin models/clean.pcm

    host/target/release/host live models/pl.bin 15 models/clean.pcm

The last one is the whole path of the board: its own features, VAD, pieces and decoder.

## On the board

    tools/flash.ps1                      # the model, about 4 minutes, after every pack_model.py
    tools/run.ps1 -Until 'recognizer'    # builds and writes the application, prints what it says

A recording `firmware/main/test.pcm` (s16le, 16 kHz, at most 30 s; not in Git) is heard before the microphone, at its
speed. `-Times ON` prints the time of every job.

When the text is wrong:

    tools/run.ps1 -Play speech.wav       # plays it, saves what the recognizer heard as out/mic.pcm (or -Play none)
    python tools/mic.py out/mic.pcm speech.pcm   # level, noise, frequency response
    host/target/release/host live models/pl.bin 15 out/mic.pcm   # the PC's text for the same sound
    tools/run.ps1 -Check ON              # vector kernels against C
    tools/run.ps1 -States ON             # digests of every state; the same from the PC with STATES=1; tools/states.py

With -Play the first 17.5 s come from one microphone and the rest from the other.

## Measured

On the PC, synthetic speech (52 s, one voice, clean and with noise), pieces of at most 10 s; 108 words:

| | original | ours |
|---|---|---|
| word errors, clean / noisy | 12 / 12 | 11 / 12 |
| the same with pieces of 20 s | 8 / 8 | 6 / 7 |
| whole path of the board (`host live`) | | 9 / 9 |

The sample is far too small to say that ours is better; it shows no loss. Real recordings have not been tried.
Encoder output: 11 to 12 dB above the difference from the original.

Image 31.80 MB of the 31.92 MB of its partition. Memory for the models: 2.5 MB of PSRAM for a piece of 9 s, 4.5 MB for
15 s, 199 KB of internal RAM (234 KB wanted).

On the board, live from the microphone, with the VAD running beside:

| piece | total | encoder | decoder |
|---|---|---|---|
| 4.35 s | 4.35 s | 3.66 s | 0.69 s |
| 4.99 s | 4.87 s | 4.12 s | 0.75 s |
| 5.66 s | 5.30 s | 4.51 s | 0.78 s |
| 6.62 s | 6.28 s | 5.26 s | 1.02 s |

More than 1 s of that is reading the weights, whatever the length. 2.1 MB of PSRAM keep the decoder's weights and the
kernels of the convolutions between pieces; a piece of more than about 9 s takes that place, and they are loaded again. The VAD takes 10% of a core.

On the board (`bench/`, 240 MHz, both cores): kernel 6.4 GMAC/s, feed-forward block 2.76 GMAC/s, Huffman 36.6 MB/s of
int4 with reading the flash, flash through the cache 31.6 MB/s, PSRAM to SRAM 84 MB/s.

## What the numbers taught

- The front end needs 15 bits between its convolutions. With 8, the encoder's input is 13 dB above the error, and that
  error dominates everything after it.
- Swoosh must go on as a line beyond the table: the second convolution reaches far below -16.
- `host modules` puts the original's state into ours before every module, so each error is that module's alone. The
  largest left are the feed-forward blocks with large peaks (layers 8 to 11).
- Reading weights above 16 MB through the cache needs `CONFIG_BOOTLOADER_CACHE_32BIT_ADDR_QUAD_FLASH` (experimental).

- Looking up tensors by name in a directory in PSRAM cost 1 s per piece; the hashes are in internal RAM now.
- The LSTM's input matrix is gone: its product with every token's embedding is a table in flash.

- The board sees the image through a 2 MB window. A read at offset 0 (a matrix without a bias) moved it under an open
  stream, and the attention of most layers used wrong weights; the text was still nearly right, only worse. The PC now
  has the same window, so such an error shows there, too.
- Both microphones are alike. Speech from the PC's loudspeakers lacks 20 dB above 1.5 kHz; whether that is the
  loudspeakers or the board is open.

- Both cores reading the same bank of SRAM wait for each other: 805 cycles a row against 564 with the buffers of the
  cores at opposite ends of the memory.
- `ee.srcmb` shifts QACC itself, not only what it returns, and saturates the result.
- The cache's automatic prefetch (4 lines) is worth 3%. The manual preload through the ROM functions ended in a cache
  error ("Dcache preload parameter configuration error"); it is not used.
- Flash at 120 MHz: the chip is a GD25Q256 (C8 4019), and it is not on ESP-IDF's list of chips with a high
  performance mode. Not forced.

## Next

1. More room below 1 s per second of speech. For 5 s of speech: the matrices of all layers 1.4 s (most of it waits for
   the flash), text decoder 0.75 s, convolutions and ConvNeXt of the front end 0.6 s.
2. Word errors on real recordings and with the board's own microphones.
3. Text sooner: the encoder needs the whole piece, so the delay is the piece plus its computation.
