"""Team assets for block 1: the logos in white, the first page of Adam's paper.

Sources (downloaded once into raw/ and next to this file):
  raw/centralesupelec.svg  commons.wikimedia.org, File:Ecole Centrale Supelec logo.svg
  raw/inria.svg            commons.wikimedia.org, File:Inr logo rouge.svg
  raw/kcl.svg              commons.wikimedia.org, File:King's College London logo.svg
  raw/icm.png              fr.wikipedia.org, Fichier:Logo Institut-cerveau-2020.png
  nlag_paper.pdf           arxiv.org/abs/2609.33880 (Mounir et al., Neuron-Level Architecture Growth)
  julien_p1.png            biorxiv.org/content/10.1101/2025.10.27.684791v2 (Pigeon et al., Post-translational Tuning of
                           Human Cortical Progenitor Neuronal Output): page 1 at 200 dpi, crop (181, 181, 1527, 1700);
                           the 20 MB PDF is not kept here, set JULIEN_PDF to redo the crop
The SVG logos are turned white in the scene (common.logo); only the PNG is done here.
Run: ../../.venv/bin/python prepare.py   (needs pdftoppm for the paper page)
"""
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent

# ICM logo: transparent background, so white = keep the alpha, paint every pixel white
a = np.asarray(Image.open(HERE / "raw/icm.png").convert("RGBA")).copy()
a[..., :3] = 255
ys, xs = np.nonzero(a[..., 3] > 8)
Image.fromarray(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]).save(HERE / "icm_white.png")

# paper: first page, top part (title, authors, abstract, Figure 1)
subprocess.run(["pdftoppm", "-r", "200", "-f", "1", "-l", "1", "-png", str(HERE / "nlag_paper.pdf"), str(HERE / "page")], check=True)
p = Image.open(HERE / "page-1.png").convert("RGB")
p.crop((90, 200, 1610, 1330)).save(HERE / "paper_p1.png")

# Julien's paper: page 1, title to the end of the abstract (only if the PDF is given)
import os
if os.environ.get("JULIEN_PDF"):
    subprocess.run(["pdftoppm", "-r", "200", "-f", "1", "-l", "1", "-png", os.environ["JULIEN_PDF"], str(HERE / "jpage")], check=True)
    Image.open(HERE / "jpage-1.png").convert("RGB").crop((181, 181, 1527, 1700)).save(HERE / "julien_p1.png")
