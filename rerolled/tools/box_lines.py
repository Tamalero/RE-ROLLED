#!/usr/bin/env python3
"""Star Fox (docked, 3840x2160 shots): how many "overlay rectangle" edges a frame shows.

Usage: python3 -I box_lines.py shot1.ppm [...]
The rectangles (playtests 2026-11-20/21) are screen-space boxes whose borders are 1-2 px dark, perfectly straight horizontal
or vertical lines. Counts, inside the picture (letterbox excluded), runs of >= MINRUN pixels on one row (or column)
that are darker than both neighbours 2 px away by > THR levels. Prints h/v counts (natural edges are rarely that
straight and long). Calibrated 2026-11-21 on the Venom descent (rig runs rectA/rectB).
"""
import sys
import numpy as np
from PIL import Image

MINRUN, THR = 120, 5.0


def runs(mask, minrun):
    n = 0
    for row in mask:
        r = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        st, en = np.where(r == 1)[0], np.where(r == -1)[0]
        n += int(((en - st) >= minrun).sum())
    return n


for p in sys.argv[1:]:
    im = np.asarray(Image.open(p).convert("L"), dtype=np.float32)
    if im.shape != (2160, 3840):
        print(p, "skipped (not 3840x2160)"); continue
    rows = np.where(im[:, 1600:2240].mean(axis=1) > 6)[0]   # picture rows (not the black bars)
    if len(rows) < 200:
        print(p, "no picture"); continue
    y0, y1 = rows[0] + 8, rows[-1] - 8
    a = im[y0:y1, 8:-8]
    h = (a[2:-2] < a[:-4] - THR) & (a[2:-2] < a[4:] - THR)
    v = (a[:, 2:-2] < a[:, :-4] - THR) & (a[:, 2:-2] < a[:, 4:] - THR)
    print(f"{p.split('/')[-1]}  h {runs(h, MINRUN):4d}  v {runs(v.T, MINRUN):4d}")
