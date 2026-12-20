#!/usr/bin/env bash
# Clean every clip with one of the tested settings, then the same depth chain -> -16 LUFS.
#   MODE=enhance  Resemble Enhance, LAMBD / TAU (default 0.9 / 0.3, "fort naturel"; 0.5 / 0.0 = "IA legere")
#   MODE=denoise  Resemble denoiser only (no voice rebuild), on the GPU
#   MODE=classic  no AI: ffmpeg afftdn noise reduction
#   MODE=radio61  final voice validated by the team (2026-12-19): enhance lambd 0.9, tau 0,
#                 nfe 128, then de-esser and a warmer "radio" depth chain (RADIO61 below)
#   OUTDIR        where the cleaned clips go (default clean)
# Usage (from video/audio): MODE=denoise OUTDIR=clean_debruitage ./process_all.sh raw/*.m4a
set -uo pipefail
cd "$(dirname "$0")"
MODE="${MODE:-enhance}"; OUTDIR="${OUTDIR:-clean}"
mkdir -p work "$OUTDIR"
DEPTH="highpass=f=60,equalizer=f=400:t=o:w=1.2:g=-3,lowshelf=f=140:g=4,acompressor=threshold=-22dB:ratio=3:attack=8:release=120:makeup=2,loudnorm=I=-16:TP=-1.5:LRA=7"
RADIO61="highpass=f=60,deesser=i=0.6:m=0.65:f=0.5:s=o,equalizer=f=400:t=o:w=1.2:g=-3,lowshelf=f=150:g=7,acompressor=threshold=-22dB:ratio=3:attack=8:release=120:makeup=2,loudnorm=I=-16:TP=-1.5:LRA=7"
# NAME=<base> (one input file) sets the output name; default is the input's basename.
for f in "$@"; do
  name="${NAME:-$(basename "${f%.*}")}"
  if [ -f "$OUTDIR/$name.wav" ]; then echo "skip $name (done)"; continue; fi
  ffmpeg -hide_banner -loglevel error -y -i "$f" -ac 1 -ar 44100 "work/$name.wav"
  case "$MODE" in
    enhance) .venv-enhance/bin/python -I enhance.py "work/$name.wav" "work/${name}_$MODE.wav" \
               --mode enhance --lambd "${LAMBD:-0.9}" --tau "${TAU:-0.3}" --device cpu 2>&1 | grep -E "audio in|Error"
             chain="$DEPTH" ;;
    denoise) .venv-enhance/bin/python -I enhance.py "work/$name.wav" "work/${name}_$MODE.wav" \
               --mode denoise --device mps 2>&1 | grep -E "audio in|Error"
             chain="$DEPTH" ;;
    radio61) .venv-enhance/bin/python -I enhance.py "work/$name.wav" "work/${name}_$MODE.wav" \
               --mode enhance --lambd 0.9 --tau 0.0 --nfe 128 --device cpu 2>&1 | grep -E "audio in|Error"
             chain="$RADIO61" ;;
    classic) cp "work/$name.wav" "work/${name}_$MODE.wav"
             chain="afftdn=nr=12:nf=-40:tn=1,$DEPTH" ;;
    *) echo "unknown MODE $MODE"; exit 1 ;;
  esac
  ffmpeg -hide_banner -loglevel error -y -i "work/${name}_$MODE.wav" -af "$chain" -ar 48000 "$OUTDIR/$name.wav" \
      && echo "OK $OUTDIR/$name.wav"
done
