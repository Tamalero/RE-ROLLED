#!/usr/bin/env python3
"""Re-Rolled branding: an original low-poly starfighter doing a barrel roll.

Renders the ship with a tiny numpy rasterizer (flat shading, z-buffer, supersampling) and writes:
  out/ship/frame_NNN.png      transparent ship frames (512x512)
  out/rerolled-ship.webp      the same as a looping animated WebP
  out/rerolled-ship-sheet.png sprite sheet (256px cells, 10 columns)
  out/rerolled-banner.{png,webp}   launcher banner, 1280x320 (static frame + animation)
  out/rerolled-logo.png       transparent ship + wordmark, for READMEs/about boxes
  out/rerolled-splash.{png,webp}   1280x720 splash for the shader preload (space left for a progress bar)

All geometry is our own; nothing comes from a game. Needs numpy + Pillow (system python has both).
    python3 make_rerolled.py
"""
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
FONT = "/usr/share/fonts/TTF/MonaSansDisplayExpanded-Black.ttf"

FRAMES = 60          # 2 s loop at 30 fps
FPS = 30
ROLL_FRAMES = 34     # frames spent rolling; the rest is level flight
SIZE = 512
SS = 3               # supersampling factor

# palette
HULL = (0.90, 0.92, 0.95)
HULL_DARK = (0.55, 0.60, 0.68)
ACCENT = (1.00, 0.50, 0.10)      # Re-Rolled amber
ACCENT_DARK = (0.80, 0.30, 0.05)
GLASS = (0.10, 0.75, 0.85)
METAL = (0.30, 0.33, 0.40)
GLOW = (0.55, 0.90, 1.00)
OUTLINE = (12, 16, 34)


# ---------------------------------------------------------------- geometry (x right, y up, +z = nose)
def section(w, t, b):
    return [(0, t), (0.72 * w, 0.72 * t), (w, 0.05), (0.72 * w, -0.65 * b),
            (0, -b), (-0.72 * w, -0.65 * b), (-w, 0.05), (-0.72 * w, 0.72 * t)]


def loft(rings, colors, nose=None, tail=None, tail_color=None, tail_emissive=False):
    """rings: list of (z, [(x,y)...]) with equal point counts; colors: one per band"""
    tris = []
    n = len(rings[0][1])
    pts = [[(x, y, z) for x, y in sec] for z, sec in rings]
    if nose is not None:
        for i in range(n):
            tris.append((nose, pts[0][i], pts[0][(i + 1) % n], colors[0], False))
    for r in range(len(pts) - 1):
        c = colors[min(r + (1 if nose else 0), len(colors) - 1)]
        for i in range(n):
            a, b = pts[r][i], pts[r][(i + 1) % n]
            c2, d = pts[r + 1][(i + 1) % n], pts[r + 1][i]
            tris.append((a, b, c2, c, False))
            tris.append((a, c2, d, c, False))
    if tail is not None:
        last = pts[-1]
        for i in range(n):
            tris.append((tail, last[(i + 1) % n], last[i], tail_color, tail_emissive))
    return tris


def quad(a, b, c, d, col, em=False):
    return [(a, b, c, col, em), (a, c, d, col, em)]


def mirror(tris):
    m = lambda p: (-p[0], p[1], p[2])
    return [(m(a), m(c), m(b), col, em) for a, b, c, col, em in tris]


def lerp(p, q, t):
    return tuple(p[i] + (q[i] - p[i]) * t for i in range(3))


def build_ship():
    tris = []
    # fuselage
    rings = [(2.3, section(0.16, 0.13, 0.11)), (1.1, section(0.38, 0.32, 0.26)),
             (-0.3, section(0.52, 0.40, 0.33)), (-1.5, section(0.48, 0.36, 0.30)),
             (-2.0, section(0.36, 0.27, 0.22))]
    tris += loft(rings, [HULL, HULL, HULL, HULL_DARK, HULL_DARK], nose=(0, 0.0, 3.2),
                 tail=(0, 0.02, -2.05), tail_color=GLOW, tail_emissive=True)
    # nose accent band (thin ring just ahead of the canopy)
    tris += loft([(1.75, section(0.285, 0.235, 0.195)), (1.55, section(0.32, 0.265, 0.215))],
                 [ACCENT, ACCENT])
    # canopy
    F, L, R = (0, 0.29, 1.55), (-0.25, 0.31, 0.45), (0.25, 0.31, 0.45)
    T1, T2, B = (0, 0.60, 0.35), (0, 0.55, -0.35), (0, 0.40, -0.95)
    L2, R2 = (-0.28, 0.37, -0.45), (0.28, 0.37, -0.45)
    for a, b, c in [(F, L, T1), (F, T1, R), (L, L2, T2), (L, T2, T1), (R, T1, T2), (R, T2, R2),
                    (L2, B, T2), (T2, B, R2)]:
        tris.append((a, b, c, GLASS, False))
    # dorsal spine fin
    tris += [((0, 0.38, -1.0), (0, 0.75, -1.85), (0, 0.33, -1.95), ACCENT, False)]

    side = []
    # wing (right side; mirrored below). swept back with a little anhedral
    rl, rt = (0.42, 0.0, 0.75), (0.46, 0.0, -1.45)
    tl, tt = (2.95, -0.30, -1.25), (3.05, -0.30, -1.95)
    th_root, th_tip = 0.08, 0.025
    up = lambda p, h: (p[0], p[1] + h, p[2])
    k = 0.60  # where the amber band starts
    ml, mt = lerp(rl, tl, k), lerp(rt, tt, k)
    hm = th_root + (th_tip - th_root) * k
    side += quad(up(rl, th_root), up(ml, hm), up(mt, hm), up(rt, th_root), HULL)
    side += quad(up(ml, hm), up(tl, th_tip), up(tt, th_tip), up(mt, hm), ACCENT)
    side += quad(up(rt, -th_root), up(tt, -th_tip), up(tl, -th_tip), up(rl, -th_root), HULL_DARK)
    side += quad(up(rl, -th_root), up(tl, -th_tip), up(tl, th_tip), up(rl, th_root), HULL)      # leading edge
    side += quad(up(rt, th_root), up(tt, th_tip), up(tt, -th_tip), up(rt, -th_root), METAL)     # trailing edge
    side += quad(up(tl, th_tip), up(tl, -th_tip), up(tt, -th_tip), up(tt, th_tip), ACCENT_DARK)  # tip
    # canted wingtip fin
    fb1, fb2, ftop = (2.92, -0.28, -1.05), (3.06, -0.28, -2.0), (3.32, 0.62, -1.95)
    side += [(fb1, fb2, ftop, ACCENT, False), (fb1, ftop, fb2, ACCENT, False)]
    # engine nacelle
    ex, ey, r = 0.98, -0.20, 0.21
    hexa = lambda rad: [(ex + rad * math.cos(a), ey + rad * math.sin(a)) for a in
                        np.linspace(0, 2 * math.pi, 7)[:-1]]
    side += loft([(0.35, hexa(r * 0.75)), (0.05, hexa(r)), (-1.75, hexa(r)), (-2.05, hexa(r * 0.85))],
                 [METAL, HULL, HULL_DARK, METAL], nose=(ex, ey, 0.75),
                 tail=(ex, ey, -2.06), tail_color=GLOW, tail_emissive=True)
    tris += side + mirror(side)
    return tris


SHIP = build_ship()
TIPS = [(3.32, 0.62, -1.95), (-3.32, 0.62, -1.95)]          # contrails come off the fin tops
EXHAUST = [(0.98, -0.20, -2.1), (-0.98, -0.20, -2.1), (0, 0.02, -2.1)]


# ---------------------------------------------------------------- math
def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# heading: nose toward the upper right and a bit toward the viewer, seen from slightly above
VIEW = rot_z(math.radians(12)) @ rot_x(math.radians(42)) @ rot_y(math.radians(58)) @ rot_x(math.radians(-10))
FORWARD = VIEW @ np.array([0, 0, 1.0])
LIGHT = np.array([-0.45, 0.80, 0.55]); LIGHT /= np.linalg.norm(LIGHT)
HALF = LIGHT + np.array([0, 0, 1.0]); HALF /= np.linalg.norm(HALF)


def ease(t):
    return 0.5 - 0.5 * math.cos(math.pi * t)


def roll_angle(f):
    f %= FRAMES
    if f >= ROLL_FRAMES:
        return 0.0
    return 2 * math.pi * ease(f / ROLL_FRAMES)


def ship_transform(f):
    th = roll_angle(f)
    R = VIEW @ rot_z(th)
    # a real barrel roll flies a helix: small sideways/up offset that returns to 0
    off = 0.55 * np.array([math.sin(th), 1 - math.cos(th), 0]) * 0.5
    return R, VIEW @ off


def project(p, scale, cx, cy, dist=14.0):
    w = 1.0 / (1.0 - p[..., 2] / dist)
    return np.stack([cx + scale * p[..., 0] * w, cy - scale * p[..., 1] * w, p[..., 2]], -1)


# ---------------------------------------------------------------- rasterizer
_FIT = None


def fit():
    """(scale, centre x, centre y) per unit of frame size so every roll frame fits, centred"""
    global _FIT
    if _FIT is None:
        verts = np.array([v for t in SHIP for v in t[:3]], float)
        pts = np.concatenate([project(verts @ ship_transform(f)[0].T + ship_transform(f)[1], 1, 0, 0)
                              for f in range(FRAMES)])
        lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
        k = 0.84 / max(hi - lo)
        mid = (lo + hi) / 2
        _FIT = (k, 0.5 - k * mid[0], 0.5 - k * mid[1])
    return _FIT


def render_ship(f, size=SIZE, scale=None, trails=True):
    S = size * SS
    k, fx, fy = fit()
    scale = k * size * SS
    cx, cy = fx * S, fy * S
    R, off = ship_transform(f)
    rgb = np.zeros((S, S, 3)); alpha = np.zeros((S, S)); zbuf = np.full((S, S), -1e9)

    tri = np.array([[a, b, c] for a, b, c, _, _ in SHIP], float)       # (T,3,3)
    world = tri @ R.T + off
    scr = project(world, scale, cx, cy)
    for i, (_, _, _, col, em) in enumerate(SHIP):
        p = world[i]
        n = np.cross(p[1] - p[0], p[2] - p[0]); nl = np.linalg.norm(n)
        if nl < 1e-9:
            continue
        n /= nl
        if n[2] < 0:
            n = -n  # two-sided
        if em:
            c = np.array(col) * 1.1
        else:
            d = max(0.0, float(n @ LIGHT)); s = max(0.0, float(n @ HALF)) ** 24
            rim = (1 - abs(n[2])) ** 3 * 0.25
            c = np.array(col) * (0.40 + 0.66 * d) + 0.45 * s + rim
        q = scr[i]
        x0, x1 = int(max(0, q[:, 0].min())), int(min(S - 1, q[:, 0].max() + 1))
        y0, y1 = int(max(0, q[:, 1].min())), int(min(S - 1, q[:, 1].max() + 1))
        if x1 <= x0 or y1 <= y0:
            continue
        ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1] + 0.5
        (ax, ay, az), (bx, by, bz), (qx, qy, qz) = q
        den = (by - qy) * (ax - qx) + (qx - bx) * (ay - qy)
        if abs(den) < 1e-9:
            continue
        w0 = ((by - qy) * (xs - qx) + (qx - bx) * (ys - qy)) / den
        w1 = ((qy - ay) * (xs - qx) + (ax - qx) * (ys - qy)) / den
        w2 = 1 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        z = w0 * az + w1 * bz + w2 * qz
        zb = zbuf[y0:y1 + 1, x0:x1 + 1]
        m = inside & (z > zb)
        zb[m] = z[m]
        rgb[y0:y1 + 1, x0:x1 + 1][m] = np.clip(c, 0, 1)
        alpha[y0:y1 + 1, x0:x1 + 1][m] = 1

    ship = Image.fromarray(np.dstack([rgb * 255, alpha * 255]).astype(np.uint8), "RGBA")
    ship = ship.resize((size, size), Image.Resampling.BOX)

    # outline so the ship reads on any background
    a = ship.getchannel("A")
    ring = a.filter(ImageFilter.MaxFilter(5))
    base = Image.new("RGBA", ship.size, OUTLINE + (0,)); base.putalpha(ring)

    layer = Image.new("RGBA", ship.size, (0, 0, 0, 0))
    if trails:
        layer = Image.alpha_composite(layer, draw_trails(f, size, scale / SS, cx / S, cy / S))
    layer = Image.alpha_composite(layer, draw_glow(f, size, scale / SS, cx / S, cy / S))
    layer = Image.alpha_composite(layer, base)
    layer = Image.alpha_composite(layer, ship)
    return layer


def draw_trails(f, size, scale, ux, uy, length=16, speed=0.42):
    """contrails off both fin tips: past tip positions pushed back along the flight path"""
    S = size * 2
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d, dg = ImageDraw.Draw(img), ImageDraw.Draw(glow)
    for tip in TIPS:
        pts = []
        for k in range(length):
            R, off = ship_transform(f - k)
            p = R @ np.array(tip) + off - FORWARD * speed * k
            pts.append(project(p, scale * 2, ux * S, uy * S))
        for k in range(length - 1, 0, -1):
            t = 1 - k / length
            seg = [tuple(pts[k][:2]), tuple(pts[k - 1][:2])]
            dg.line(seg, fill=(255, 130, 30, int(150 * t ** 1.2)), width=max(2, int(30 * t)))
            d.line(seg, fill=(255, int(200 + 55 * t), int(150 + 105 * t), int(235 * t ** 1.2)),
                   width=max(1, int(12 * t)))
    img = Image.alpha_composite(glow.filter(ImageFilter.GaussianBlur(6)), img.filter(ImageFilter.GaussianBlur(1.0)))
    return img.resize((size, size), Image.Resampling.LANCZOS)


def draw_glow(f, size, scale, ux, uy):
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    R, off = ship_transform(f)
    flick = 1 + 0.12 * math.sin(f * 2.1) + 0.06 * math.sin(f * 5.3)
    for i, e in enumerate(EXHAUST):
        p = project(R @ np.array(e) + off, scale, ux * size, uy * size)
        rad = (16 if i < 2 else 11) * flick * size / 512
        g = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        ImageDraw.Draw(g).ellipse([p[0] - rad, p[1] - rad, p[0] + rad, p[1] + rad], fill=(140, 225, 255, 230))
        g = g.filter(ImageFilter.GaussianBlur(rad * 0.55))
        img = Image.alpha_composite(img, g)
    return img


# ---------------------------------------------------------------- wordmark and backgrounds
def wordmark(height):
    font = ImageFont.truetype(FONT, height)
    parts = [("RE", (255, 140, 40)), ("-", (255, 140, 40)), ("ROLLED", (245, 248, 255))]
    widths = [font.getlength(t) for t, _ in parts]
    W, H = int(sum(widths) + height * 1.2), int(height * 1.6)
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    x = height * 0.55
    for (t, col), w in zip(parts, widths):
        d.text((x, height * 0.12), t, font=font, fill=col + (255,),
               stroke_width=max(2, height // 14), stroke_fill=OUTLINE + (255,))
        x += w
    # forward-leaning italic
    sk = 0.22
    img = img.transform((int(W + H * sk), H), Image.Transform.AFFINE, (1, sk, -H * sk, 0, 1, 0),
                        resample=Image.Resampling.BICUBIC)
    # amber underline swoosh
    d = ImageDraw.Draw(img)
    y = int(height * 1.25)
    d.polygon([(height * 0.45, y), (img.width - height * 0.1, y - height * 0.06),
               (img.width - height * 0.25, y + height * 0.06), (height * 0.3, y + height * 0.1)],
              fill=(255, 140, 40, 255))
    return img.crop(img.getbbox())


def space_bg(w, h, f, seed=7, density=0.00035):
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((xx - w * 0.3) / w, (yy - h * 0.5) / h)
    base = np.dstack([10 + 18 * np.exp(-r * 3), 12 + 22 * np.exp(-r * 3), 28 + 45 * np.exp(-r * 2.5)])
    img = Image.fromarray(base.astype(np.uint8), "RGB").convert("RGBA")
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(seed)
    n = int(w * h * density)
    sx, sy = rng.random(n) * w, rng.random(n) * h
    depth = rng.integers(1, 4, n)
    # stars stream down-left, opposite the heading; each layer wraps an integer number of times per loop
    dx, dy = -math.cos(math.radians(25)), math.sin(math.radians(25))
    for x, y, z in zip(sx, sy, depth):
        travel = (f / FRAMES) * z * w * 0.5
        px, py = (x + dx * travel) % w, (y + dy * travel) % h
        L = 2 + 4 * z
        c = 120 + 45 * z
        d.line([(px, py), (px - dx * L, py - dy * L)], fill=(c, c, min(255, c + 30), 255), width=1)
    return img


def paste(dst, src, xy):
    layer = Image.new("RGBA", dst.size, (0, 0, 0, 0))
    layer.paste(src, (int(xy[0]), int(xy[1])), src)
    return Image.alpha_composite(dst, layer)


def save_anim(frames, path, bg=None):
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / FPS), loop=0,
                   lossless=False, quality=92, method=6, **({"background": bg} if bg else {}))


# ---------------------------------------------------------------- main
def main():
    os.makedirs(os.path.join(OUT, "ship"), exist_ok=True)
    ships = []
    for f in range(FRAMES):
        im = render_ship(f)
        im.save(os.path.join(OUT, "ship", f"frame_{f:03d}.png"))
        ships.append(im)
        print(f"ship {f + 1}/{FRAMES}", end="\r", flush=True)
    print()
    save_anim(ships, os.path.join(OUT, "rerolled-ship.webp"), bg=(0, 0, 0, 0))

    cols, cell = 10, 256
    sheet = Image.new("RGBA", (cols * cell, math.ceil(FRAMES / cols) * cell), (0, 0, 0, 0))
    for i, im in enumerate(ships):
        sheet.paste(im.resize((cell, cell), Image.Resampling.LANCZOS), ((i % cols) * cell, (i // cols) * cell))
    sheet.save(os.path.join(OUT, "rerolled-ship-sheet.png"))

    hero = 12  # mid-roll frame used for the static images
    wm = wordmark(110)

    # banner 1280x320
    banner = []
    for f in range(FRAMES):
        bg = space_bg(1280, 320, f)
        s = ships[f].resize((400, 400), Image.Resampling.LANCZOS)
        bg = paste(bg, s, (40, -40))
        bg = paste(bg, wm, (430, (320 - wm.height) // 2))
        banner.append(bg)
    banner[hero].convert("RGB").save(os.path.join(OUT, "rerolled-banner.png"))
    save_anim(banner, os.path.join(OUT, "rerolled-banner.webp"))

    # transparent logo
    s = ships[hero].resize((360, 360), Image.Resampling.LANCZOS)
    logo = Image.new("RGBA", (360 + wm.width, 360), (0, 0, 0, 0))
    logo = paste(logo, s, (0, 0))
    logo = paste(logo, wm, (330, (360 - wm.height) // 2))
    logo.crop(logo.getbbox()).save(os.path.join(OUT, "rerolled-logo.png"))

    # splash 1280x720: ship centred, wordmark under it, the bottom band left free for a progress bar
    wm_s = wordmark(64)
    splash = []
    for f in range(FRAMES):
        bg = space_bg(1280, 720, f, seed=11, density=0.00018)
        bg = paste(bg, ships[f].resize((440, 440), Image.Resampling.LANCZOS), (420, 40))
        bg = paste(bg, wm_s, ((1280 - wm_s.width) // 2, 470))
        splash.append(bg)
    splash[hero].convert("RGB").save(os.path.join(OUT, "rerolled-splash.png"))
    save_anim(splash, os.path.join(OUT, "rerolled-splash.webp"))
    print("done:", OUT)


if __name__ == "__main__":
    main()
