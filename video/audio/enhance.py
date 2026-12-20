"""Restore a voice clip with Resemble Enhance (local, Apple GPU if available).

Usage (from video/audio):
  PYTHONPATH=enhance_shim .venv-enhance/bin/python enhance.py IN.wav OUT.wav --mode enhance --lambd 0.5 --tau 0.5
mode=denoise : only remove noise/room; mode=enhance : denoise + rebuild a studio-like voice.
lambd = how much denoising before the enhancer (0..1); tau = how much the enhancer may invent (0..1).
"""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import torch
import torchaudio
from resemble_enhance.enhancer.inference import denoise, enhance

RUN_DIR = Path(__file__).parent / "models" / "resemble-enhance" / "enhancer_stage2"

ap = argparse.ArgumentParser()
ap.add_argument("inp")
ap.add_argument("out")
ap.add_argument("--mode", choices=["denoise", "enhance"], default="enhance")
ap.add_argument("--lambd", type=float, default=0.5)
ap.add_argument("--tau", type=float, default=0.5)
ap.add_argument("--nfe", type=int, default=64)
ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
a = ap.parse_args()

wav, sr = torchaudio.load(a.inp)
wav = wav.mean(0)
t = time.time()
if a.mode == "denoise":
    out, osr = denoise(wav, sr, a.device, run_dir=RUN_DIR)
else:
    out, osr = enhance(wav, sr, a.device, nfe=a.nfe, solver="midpoint", lambd=a.lambd, tau=a.tau, run_dir=RUN_DIR)
torchaudio.save(a.out, out.cpu()[None], osr)
print(f"{a.out}: {len(wav)/sr:.1f}s audio in {time.time()-t:.1f}s on {a.device}, {osr} Hz")
