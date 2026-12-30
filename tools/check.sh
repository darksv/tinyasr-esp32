#!/bin/sh
# Calibrates on CAL.pcm (plus a quiet and a noisy version of it), packs the model and compares the encoder with the
# original on the other recordings: tools/check.sh CAL.pcm A.pcm B.pcm ... (s16le, 16 kHz, mono)
set -e
cd "$(dirname "$0")/.."; mkdir -p out; H=host/target/release/host; CAL=$1; shift
cargo build --release -q --manifest-path host/Cargo.toml 2>out/build.log || { cat out/build.log; exit 1; }
python -I - "$CAL" <<'PY'
import sys, numpy as np
x = np.fromfile(sys.argv[1], '<i2').astype(float); r = np.random.default_rng(1)
(x*.15).astype('<i2').tofile('out/quiet.pcm'); np.clip(x+r.normal(0, 600, len(x)), -32768, 32767).astype('<i2').tofile('out/noise.pcm')
PY
python -I tools/pack_model.py models/pl-cs-sk.tzf out/raw.bin >/dev/null
$H calibrate out/raw.bin models/calib.f32 "$CAL" out/quiet.pcm out/noise.pcm > out/calib.txt
python -I tools/pack_model.py models/pl-cs-sk.tzf models/pl.bin models/calib.f32 | tail -1
$H check models/pl.bin
for f in "$@"; do for n in 20 10; do b=out/$(basename "$f" .pcm)_$n; $H compare models/pl.bin $n "$f" > $b.txt 2> $b.err & done; done; wait
for f in "$@"; do for n in 20 10; do
    b=out/$(basename "$f" .pcm)_$n; echo "== $b"; grep -o '[0-9.]* dB' $b.err | tr '\n' ' '; tail -1 $b.err
    sed -n 1p $b.txt | tr ' ' '\n' > $b.a; sed -n 2p $b.txt | tr ' ' '\n' > $b.b; diff $b.a $b.b | grep '^[<>]' | tr '\n' ' '; echo
done; done
