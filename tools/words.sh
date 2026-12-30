#!/bin/sh
# Word errors of the packed model against the original on models/clean.pcm and noisy.pcm, windows of 20 and 10 s
cd "$(dirname "$0")/.."; H=host/target/release/host; cargo build --release -q --manifest-path host/Cargo.toml 2>out/build.log || { cat out/build.log; exit 1; }
for f in clean noisy; do for n in 20 10; do $H compare models/pl.bin $n models/$f.pcm > out/${f}_$n.txt 2> out/${f}_$n.err & done; done; wait
for f in clean noisy; do for n in 20 10; do echo "$f $n: $(grep -o '[0-9.]* dB' out/${f}_$n.err | tr '\n' ' ')"; done; done
python -I tools/wer.py tools/tekst.txt out/clean_20.txt out/clean_10.txt out/noisy_20.txt out/noisy_10.txt
