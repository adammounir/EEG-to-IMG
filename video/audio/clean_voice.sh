#!/usr/bin/env bash
# Clean and standardise one voice clip for the video soundtrack.
# Usage: video/audio/clean_voice.sh <input audio> <output.wav>
# Same chain for every speaker, so the three voices end up with the same
# loudness, noise floor and tone.
set -euo pipefail
in="$1"; out="$2"

chain=(
  "highpass=f=80"                                   # rumble, desk thumps
  "afftdn=nr=12:nf=-40:tn=1"                        # steady background noise (fan, room)
  "agate=threshold=0.015:ratio=3:range=0.12:attack=5:release=250"  # quieter breaths between phrases
  "equalizer=f=120:t=q:w=1:g=3"                     # warmth / depth ("radio" body)
  "equalizer=f=350:t=q:w=1.2:g=-2.5"                # boxiness from small rooms
  "equalizer=f=4000:t=q:w=1.5:g=2"                  # presence, intelligibility
  "deesser=i=0.4"                                   # harsh s sounds
  "acompressor=threshold=-20dB:ratio=3:attack=10:release=120:makeup=2"  # even out loud/quiet words
  "loudnorm=I=-16:TP=-1.5:LRA=7"                    # same loudness for everyone (-16 LUFS)
  "lowpass=f=15000"                                 # source is AAC: drop stray limiter spikes above ~16 kHz
)
filter=$(IFS=,; echo "${chain[*]}")
ffmpeg -hide_banner -loglevel error -y -i "$in" -ac 1 -af "$filter" -ar 48000 "$out"
echo "wrote $out"
