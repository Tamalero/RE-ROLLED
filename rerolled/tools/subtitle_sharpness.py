#!/usr/bin/env python3
"""Star Fox (docked, 3840x2160 shots): how sharp the white subtitle text is.

Usage: python3 -I subtitle_sharpness.py shot1.ppm [shot2.ppm ...]
Reads the subtitle band (y 1880-2160, x 600-3240) and prints "maxgrad": the 90th percentile of the horizontal
edge gradient. Calibrated 2026-11-21 on the tester's F3 shots: sharp (4K output) ~0.70-0.77, soft (the game's 720p
fallback stretched) ~0.31-0.33. Shots must be 3840x2160 (fullscreen); others are skipped. "no text" = no bright
text in the band (other scenes: cockpit dialogue is green and elsewhere). ramp/solid is a secondary, noisier number.
"""
import sys, numpy as np
from PIL import Image
for p in sys.argv[1:]:
    im = np.asarray(Image.open(p).convert('L'), dtype=np.float32)
    h, w = im.shape
    if h != 2160: print(p, 'size', w, h, 'skipped'); continue
    r = im[1880:2160, 600:3240]            # subtitle band
    hi = np.percentile(r, 99.5)
    if hi < 150: print(p, 'no text'); continue
    t = r / hi
    mid = ((t > 0.2) & (t < 0.8)).sum(); full = (t >= 0.8).sum()
    gx = np.abs(np.diff(t, axis=1)); print(f'{p.split("/")[-1]}  ramp/solid {mid/max(full,1):.3f}  maxgrad {np.percentile(gx[gx>0.05],90):.3f}')
