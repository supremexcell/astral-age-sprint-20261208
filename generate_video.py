#!/usr/bin/env python3
"""Astral Age Sprint — procedural 80s New Age space-magic fantasy video generator.

Renders a 60 s vertical video (720x1280, 24 fps, 8 scenes x 7.5 s) from scratch
with numpy + PIL only: no network, no downloads, no borrowed assets.
Fully deterministic: fixed seed, fixed encoder settings, single-threaded x264.

Scenes:
  1 opening   hooded traveller under a huge nebula + title ASTRAL AGE
  2 crystal cavern, glowing crystals
  3 chrome monolith reflecting the nebula
  4 glowing sigil portal / spell circle
  5 neon star-city on floating islands
  6 traveller walking a bridge of light
  7 aurora + comet
  8 closing   traveller returns, dawn nebula (bookend of shot 1)

Audio: original synth-pad chord progression + shimmer arpeggio, synthesised
with numpy (Cmaj9 -> Am9 -> Fmaj9 -> G6), 60 s stereo 44.1 kHz.
"""
import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

SEED = 20261208
W, H = 720, 1280            # output frame
MW, MH = 1080, 1920         # master canvas (zoom headroom)
FPS = 24
DUR = 60.0
SCENES = 8
SCENE_LEN = DUR / SCENES    # 7.5 s
FRAMES_PER_SCENE = int(SCENE_LEN * FPS)   # 180
TOTAL_FRAMES = int(DUR * FPS)             # 1440

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_PATH = os.path.join(OUT_DIR, "video.mp4")
AUDIO_PATH = os.path.join(OUT_DIR, "audio.wav")

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

# ---------------------------------------------------------------- helpers

def vgrad(w, h, stops):
    """Vertical gradient. stops: [(pos0..1, (r,g,b)), ...]."""
    arr = np.zeros((h, w, 3), dtype=np.float32)
    ys = np.linspace(0.0, 1.0, h)
    xp = [s[0] for s in stops]
    for ch in range(3):
        fp = [s[1][ch] for s in stops]
        arr[:, :, ch] = np.interp(ys, xp, fp)[:, None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def add_arrays(base, layer, strength=1.0):
    a = np.asarray(base).astype(np.float32)
    b = np.asarray(layer).astype(np.float32)
    out = np.clip(a + b * strength, 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGB")


def screen_blend(base, layer):
    a = np.asarray(base).astype(np.float32) / 255.0
    b = np.asarray(layer).astype(np.float32) / 255.0
    out = (1.0 - (1.0 - a) * (1.0 - b)) * 255.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def nebula_layer(size, rng, blobs, blur=90):
    """Soft coloured blobs on black, heavily blurred."""
    w, h = size
    layer = Image.new("RGB", size, (0, 0, 0))
    d = ImageDraw.Draw(layer)
    for (cx, cy, rx, ry, col) in blobs:
        d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=col)
    return layer.filter(ImageFilter.GaussianBlur(blur))


def add_stars(img, rng, n, ymax=None, bright=1.0):
    """Star field on a transparent layer, composited over img."""
    w, h = img.size
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ymax = ymax or h
    for _ in range(n):
        x = int(rng.integers(0, w))
        y = int(rng.integers(0, ymax))
        r = int(rng.choice([1, 1, 1, 2, 2, 3]))
        a = int(rng.integers(140, 255) * bright)
        tint = rng.choice([0, 0, 0, 1, 2])  # mostly white, some gold/cyan
        col = [(255, 255, 255), (255, 220, 160), (170, 230, 255)][tint]
        d.ellipse([x - r, y - r, x + r, y + r], fill=col + (a,))
        if r >= 2 and rng.random() < 0.35:
            d.line([x - 7, y, x + 7, y], fill=col + (a // 2,), width=1)
            d.line([x, y - 7, x, y + 7], fill=col + (a // 2,), width=1)
    return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")


def glow_sprite(size, color):
    """Radial glow, RGBA, size x size."""
    s = size
    yy, xx = np.mgrid[0:s, 0:s]
    dist = np.sqrt((xx - s / 2.0) ** 2 + (yy - s / 2.0) ** 2) / (s / 2.0)
    alpha = np.clip(1.0 - dist, 0, 1) ** 2 * 255
    arr = np.zeros((s, s, 4), dtype=np.uint8)
    arr[..., 0] = color[0]
    arr[..., 1] = color[1]
    arr[..., 2] = color[2]
    arr[..., 3] = alpha.astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def vignette(img, strength=0.42):
    w, h = img.size
    yy, xx = np.mgrid[0:h, 0:w]
    dx = (xx - w / 2.0) / (w / 2.0)
    dy = (yy - h / 2.0) / (h / 2.0)
    dist = np.sqrt(dx * dx + dy * dy)
    mask = np.clip(1.0 - strength * np.clip(dist - 0.55, 0, 1) ** 1.6, 0, 1)
    arr = np.asarray(img).astype(np.float32) * mask[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def planet(img, cx, cy, r, c1, c2, ring_col):
    """Chrome-ish banded planet with a ring. Drawn onto img (RGB)."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    # back half of ring
    d.arc([cx - int(r * 1.9), cy - int(r * 0.42), cx + int(r * 1.9), cy + int(r * 0.42)],
          start=180, end=360, fill=ring_col + (200,), width=7)
    # planet disc: vertical gradient bands
    grad = Image.new("RGB", (2 * r, 2 * r))
    garr = np.zeros((2 * r, 2 * r, 3), dtype=np.float32)
    ys = np.linspace(0, 1, 2 * r)
    for ch in range(3):
        band = np.interp(ys, [0, 0.25, 0.5, 0.75, 1.0],
                         [c1[ch], c2[ch], c1[ch], c2[ch], c1[ch]])
        garr[:, :, ch] = band[:, None]
    grad = Image.fromarray(np.clip(garr, 0, 255).astype(np.uint8), "RGB")
    mask = Image.new("L", (2 * r, 2 * r), 0)
    ImageDraw.Draw(mask).ellipse([0, 0, 2 * r - 1, 2 * r - 1], fill=255)
    layer.paste(grad, (cx - r, cy - r), mask)
    # terminator shadow, clipped to the disc so it never leaks outside it
    sh = Image.new("RGBA", (2 * r, 2 * r), (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse([r, -r // 2, 3 * r, 3 * r], fill=(8, 4, 24, 130))
    sh.putalpha(ImageChops.multiply(sh.getchannel("A"), mask))
    layer.paste(sh, (cx - r, cy - r), sh)
    # front half of ring
    d.arc([cx - int(r * 1.9), cy - int(r * 0.42), cx + int(r * 1.9), cy + int(r * 0.42)],
          start=0, end=180, fill=ring_col + (230,), width=7)
    return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")


# ---------------------------------------------------------------- traveller

def traveller_sprite(h_px):
    """Hooded traveller with staff + glowing orb. RGBA, height h_px.

    Same sprite in scenes 1, 4 (small), 6 and 8 so the character is
    recognisable across the whole video.
    """
    w = int(h_px * 0.60)
    h = h_px
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = w // 2
    u = h / 100.0  # unit

    def cloak_poly(dx=0, dy=0):
        return [
            (cx + dx, 2 * u + dy),                    # hood tip
            (cx + 13 * u + dx, 10 * u + dy),          # hood right
            (cx + 15 * u + dx, 20 * u + dy),          # shoulder right
            (cx + 12 * u + dx, 46 * u + dy),          # waist right
            (cx + 20 * u + dx, 96 * u + dy),          # hem right
            (cx + 8 * u + dx, 99 * u + dy),
            (cx + dx, 95 * u + dy),                   # hem centre dip
            (cx - 8 * u + dx, 99 * u + dy),
            (cx - 20 * u + dx, 96 * u + dy),          # hem left
            (cx - 12 * u + dx, 46 * u + dy),          # waist left
            (cx - 15 * u + dx, 20 * u + dy),          # shoulder left
            (cx - 13 * u + dx, 10 * u + dy),          # hood left
        ]

    # rim light: magenta on the left, cyan on the right
    d.polygon(cloak_poly(dx=-int(2.2 * u)), fill=(255, 64, 178, 255))
    d.polygon(cloak_poly(dx=int(2.2 * u)), fill=(64, 220, 255, 255))
    # cloak body
    d.polygon(cloak_poly(), fill=(30, 18, 62, 255))
    # cloak folds (darker)
    for fx in (-9, -3, 4, 10):
        d.line([(cx + fx * u, 34 * u), (cx + fx * u * 1.5, 94 * u)],
               fill=(16, 8, 38, 255), width=max(2, int(1.2 * u)))
    # gold clasp + belt
    d.line([(cx - 11 * u, 44 * u), (cx + 11 * u, 44 * u)], fill=(255, 205, 110, 255),
           width=max(2, int(1.6 * u)))
    d.ellipse([cx - 2.4 * u, 42 * u, cx + 2.4 * u, 46.5 * u], fill=(255, 215, 130, 255))
    # hood opening: deep shadow + soft glow + two eyes
    d.ellipse([cx - 8.5 * u, 7 * u, cx + 8.5 * u, 19 * u], fill=(6, 3, 16, 255))
    face_glow = glow_sprite(int(16 * u), (255, 190, 120))
    img.paste(face_glow, (int(cx - 8 * u), int(8 * u)), face_glow)
    for ex in (-3.2, 3.2):
        d.ellipse([cx + ex * u - 1.3 * u, 12.5 * u, cx + ex * u + 1.3 * u, 14.6 * u],
                  fill=(190, 240, 255, 255))
    # staff (right side) + glowing orb — light violet so it reads on dark bg
    sx0, sx1 = cx + 17 * u, cx + 21 * u
    d.line([(sx0, 30 * u), (sx1, 97 * u)], fill=(140, 108, 175, 255), width=max(3, int(3 * u)))
    orb = glow_sprite(int(15 * u), (255, 200, 90))
    img.paste(orb, (int(sx0 - 7.5 * u), int(30 * u - 7.5 * u)), orb)
    d.ellipse([sx0 - 3.4 * u, 30 * u - 3.4 * u, sx0 + 3.4 * u, 30 * u + 3.4 * u],
              fill=(255, 236, 180, 255))
    return img

# ---------------------------------------------------------------- scenes
# Each scene builder returns (master RGB 1080x1920, dynamic(frame, t, i), cam)
# cam = (zoom0, zoom1, panx0, panx1, pany0, pany1); pan in -1..1 of slack.
# dynamic() gets the 720x1280 frame, t in 0..1 within the scene, i frame index.

def scene1_opening(rng):
    """Hooded traveller on a ridge under a huge nebula + ASTRAL AGE title."""
    img = vgrad(MW, MH, [(0.0, (10, 4, 34)), (0.45, (42, 12, 84)),
                          (0.72, (96, 22, 110)), (1.0, (24, 6, 44))])
    img = add_arrays(img, nebula_layer((MW, MH), rng, [
        (300, 420, 420, 300, (150, 40, 170)),
        (760, 300, 380, 260, (40, 120, 190)),
        (540, 640, 520, 300, (200, 60, 120)),
        (180, 900, 300, 200, (90, 30, 140)),
    ], blur=110))
    img = add_stars(img, rng, 420, ymax=1500)
    img = planet(img, 880, 560, 110, (200, 170, 220), (120, 90, 170), (255, 205, 130))
    # ridge silhouette
    ridge = Image.new("RGBA", (MW, MH), (0, 0, 0, 0))
    rd = ImageDraw.Draw(ridge)
    pts = [(0, MH)]
    x = 0
    while x < MW:
        pts.append((x, int(rng.integers(1560, 1720))))
        x += int(rng.integers(70, 170))
    pts += [(MW, MH)]
    rd.polygon(pts, fill=(12, 5, 30, 255))
    img = Image.alpha_composite(img.convert("RGBA"), ridge).convert("RGB")
    # traveller, big, centre-low
    trav = traveller_sprite(860)
    img.paste(trav, (MW // 2 - trav.width // 2, 1010), trav)
    # title
    d = ImageDraw.Draw(img, "RGBA")
    f_title = ImageFont.truetype(FONT_BOLD, 92)
    f_sub = ImageFont.truetype(FONT_REG, 34)
    title = "ASTRAL AGE"
    tw = d.textlength(title, font=f_title)
    # gold glow behind title
    tg = glow_sprite(700, (255, 190, 90))
    img.paste(tg, (MW // 2 - 350, 180), tg)
    d.text(((MW - tw) / 2, 250), title, font=f_title, fill=(255, 224, 150, 255))
    d.line([(MW // 2 - 190, 380), (MW // 2 + 190, 380)], fill=(255, 205, 110, 255), width=4)
    sub = "O N E   M I N U T E   O F   S T A R   M A G I C"
    sw = d.textlength(sub, font=f_sub)
    d.text(((MW - sw) / 2, 400), sub, font=f_sub, fill=(200, 225, 255, 230))
    img = vignette(img)
    orb = glow_sprite(220, (255, 200, 90))

    def dyn(master, t, i):
        # orb pulse on the staff (master coords; staff orb at ~(686, 1268))
        s = 1.0 + 0.18 * math.sin(t * math.pi * 4)
        g = orb.resize((int(220 * s), int(220 * s)), Image.BILINEAR)
        master.paste(g, (686 - g.width // 2, 1268 - g.height // 2), g)
        return master

    return img, dyn, (1.12, 1.0, 0.0, 0.0, 0.0, 0.06)


def crystal(img_draw, x, y_base, w, h, body, facet, edge):
    """One faceted crystal: single pointed tip, wide base, centre ridge."""
    tip = (x + w * 0.5, y_base - h)
    pts = [tip,
           (x + w, y_base - h * 0.55),
           (x + w * 0.82, y_base),
           (x + w * 0.18, y_base),
           (x, y_base - h * 0.55)]
    img_draw.polygon(pts, fill=body)
    img_draw.polygon([tip, (x + w * 0.5, y_base), (x + w * 0.18, y_base),
                      (x, y_base - h * 0.55)], fill=facet)
    img_draw.line([tip, (x + w, y_base - h * 0.55), (x + w * 0.82, y_base)],
                  fill=edge, width=4)
    img_draw.line([tip, (x + w * 0.5, y_base)], fill=edge, width=3)


def scene2_crystals(rng):
    """Crystal cavern: glowing faceted crystals, magenta + cyan."""
    img = vgrad(MW, MH, [(0.0, (8, 4, 30)), (0.55, (30, 10, 66)), (1.0, (10, 4, 28))])
    img = add_arrays(img, nebula_layer((MW, MH), rng, [
        (540, 500, 480, 320, (120, 30, 150)),
        (200, 1100, 320, 240, (30, 110, 160)),
        (880, 1200, 320, 240, (160, 40, 110)),
    ], blur=100))
    img = add_stars(img, rng, 150, ymax=900, bright=0.7)
    # glow wash behind the cluster
    wash = glow_sprite(900, (190, 60, 200))
    img.paste(wash, (90, 700), wash)
    d = ImageDraw.Draw(img, "RGBA")
    # back row, darker
    for (x, w, h) in [(80, 190, 560), (300, 150, 430), (700, 170, 480), (880, 200, 610)]:
        crystal(d, x, 1500, w, h, (52, 26, 96), (70, 38, 128), (140, 90, 200))
    # front row, bright
    crystal(d, 130, 1680, 260, 900, (40, 200, 220), (120, 235, 255), (200, 245, 255))
    crystal(d, 430, 1720, 300, 1050, (210, 60, 200), (245, 130, 235), (255, 190, 245))
    crystal(d, 760, 1700, 240, 820, (90, 80, 230), (150, 140, 255), (210, 220, 255))
    # small floating shards
    for _ in range(9):
        sx = int(rng.integers(80, 980))
        sy = int(rng.integers(300, 900))
        sw = int(rng.integers(24, 60))
        sh = int(rng.integers(60, 140))
        col = [(40, 200, 220), (210, 60, 200), (150, 120, 255)][int(rng.integers(0, 3))]
        crystal(d, sx, sy + sh, sw, sh, col, col, (255, 255, 255))
    # cave floor
    d.polygon([(0, 1680), (MW, 1640), (MW, MH), (0, MH)], fill=(10, 5, 26, 255))
    img = vignette(img)
    glow = glow_sprite(500, (140, 220, 255))

    def dyn(master, t, i):
        a = 0.25 + 0.15 * math.sin(t * math.pi * 3)
        g = glow.copy()
        g.putalpha(g.getchannel("A").point(lambda v: int(v * a)))
        master.paste(g, (MW // 2 - 250, 1150), g)
        return master

    return img, dyn, (1.0, 1.12, 0.0, 0.0, 0.10, -0.05)


def scene3_chrome(rng):
    """Chrome monolith reflecting the nebula, floating chrome spheres."""
    img = vgrad(MW, MH, [(0.0, (6, 20, 44)), (0.5, (26, 40, 96)), (1.0, (60, 16, 80))])
    img = add_arrays(img, nebula_layer((MW, MH), rng, [
        (300, 380, 400, 260, (40, 120, 190)),
        (800, 520, 420, 280, (190, 50, 140)),
        (540, 900, 500, 300, (90, 40, 160)),
    ], blur=110))
    img = add_stars(img, rng, 380, ymax=1300)
    # monolith: chrome gradient body clipped to a tapered polygon
    poly = [(430, 420), (650, 420), (700, 1500), (380, 1500)]
    grad = Image.new("RGB", (MW, MH))
    garr = np.zeros((MH, MW, 3), dtype=np.float32)
    xs = np.linspace(0, 1, MW)
    bands = np.interp(xs, [0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0],
                      [25, 175, 45, 205, 50, 180, 30])
    for ch, mult in enumerate([0.85, 0.92, 1.08]):
        garr[:, :, ch] = bands[None, :] * mult
    # nebula colour streaks across the chrome
    streak = nebula_layer((MW, MH), rng, [
        (480, 700, 90, 260, (200, 60, 160)),
        (600, 1000, 80, 300, (50, 160, 220)),
        (520, 1250, 90, 240, (230, 120, 60)),
    ], blur=60)
    garr = np.clip(garr * 0.72 + np.asarray(streak).astype(np.float32) * 0.62, 0, 255)
    grad = Image.fromarray(garr.astype(np.uint8), "RGB")
    mask = Image.new("L", (MW, MH), 0)
    ImageDraw.Draw(mask).polygon(poly, fill=255)
    img.paste(grad, (0, 0), mask)
    d = ImageDraw.Draw(img, "RGBA")
    d.line([(430, 420), (380, 1500)], fill=(255, 255, 255, 220), width=6)
    d.line([(650, 420), (700, 1500)], fill=(20, 10, 40, 200), width=5)
    # floating chrome spheres
    for (sx, sy, sr) in [(230, 620, 95), (870, 760, 120), (180, 1150, 70), (920, 1250, 80)]:
        img = planet(img, sx, sy, sr, (210, 200, 230), (90, 100, 140), (255, 220, 150))
    # mirror floor
    floor = img.crop((0, 1450, MW, 1700)).transpose(Image.FLIP_TOP_BOTTOM)
    floor = floor.filter(ImageFilter.GaussianBlur(6))
    fa = np.asarray(floor).astype(np.float32) * 0.45
    img.paste(Image.fromarray(np.clip(fa, 0, 255).astype(np.uint8), "RGB"), (0, 1560))
    d = ImageDraw.Draw(img, "RGBA")
    d.polygon([(0, 1560), (MW, 1560), (MW, MH), (0, MH)], fill=(10, 6, 26, 180))
    img = vignette(img)
    shine = Image.new("RGBA", (MW, MH), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shine)
    sd.polygon([(0, 0), (270, 0), (90, MH), (0, MH)], fill=(255, 255, 255, 26))

    def dyn(master, t, i):
        # slow diagonal shimmer sweeping across the chrome
        off = int((t - 0.5) * 700)
        master.paste(shine, (off, 0), shine)
        return master

    return img, dyn, (1.12, 1.0, 0.0, 0.0, -0.06, 0.04)


def scene4_sigil(rng):
    """Glowing sigil portal: concentric spell rings over a swirling disc."""
    img = vgrad(MW, MH, [(0.0, (6, 4, 28)), (0.6, (24, 8, 58)), (1.0, (40, 10, 50))])
    img = add_arrays(img, nebula_layer((MW, MH), rng, [
        (540, 800, 520, 360, (140, 40, 160)),
        (540, 800, 300, 220, (40, 130, 190)),
    ], blur=100))
    img = add_stars(img, rng, 300, ymax=1100)
    # swirling portal disc
    disc = Image.new("RGB", (900, 900), (0, 0, 0))
    dd = ImageDraw.Draw(disc)
    for k in range(26):
        ang = k * 0.9
        rr = 60 + k * 13
        col = [(190, 70, 210), (60, 170, 230), (240, 140, 90)][k % 3]
        dd.arc([450 - rr, 450 - rr, 450 + rr, 450 + rr],
               start=math.degrees(ang), end=math.degrees(ang) + 150, fill=col, width=14)
    disc = disc.filter(ImageFilter.GaussianBlur(7))
    dmask = Image.new("L", (900, 900), 0)
    ImageDraw.Draw(dmask).ellipse([0, 0, 899, 899], fill=255)
    img.paste(disc, (90, 430), dmask)
    # rotating rings layer (kept separate for the dynamic step)
    rings = Image.new("RGBA", (1080, 1080), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rings)
    cx = cy = 540
    rd.ellipse([cx - 500, cy - 500, cx + 500, cy + 500], outline=(255, 205, 110, 255), width=8)
    rd.ellipse([cx - 440, cy - 440, cx + 440, cy + 440], outline=(90, 220, 255, 255), width=5)
    rd.ellipse([cx - 330, cy - 330, cx + 330, cy + 330], outline=(255, 120, 200, 255), width=4)
    # rune ticks + glyphs around the outer ring
    for k in range(24):
        a = k * math.pi / 12
        x0 = cx + 470 * math.cos(a)
        y0 = cy + 470 * math.sin(a)
        x1 = cx + 500 * math.cos(a)
        y1 = cy + 500 * math.sin(a)
        rd.line([(x0, y0), (x1, y1)], fill=(255, 220, 150, 255), width=5)
    for k in range(12):
        a = k * math.pi / 6 + 0.26
        gx = cx + 385 * math.cos(a)
        gy = cy + 385 * math.sin(a)
        rd.line([(gx - 16, gy - 16), (gx + 16, gy + 10)], fill=(255, 230, 170, 255), width=5)
        rd.line([(gx + 16, gy - 16), (gx - 16, gy + 10)], fill=(255, 230, 170, 255), width=5)
    # traveller gazing up, small, bottom centre — fully inside the frame
    trav = traveller_sprite(520)
    img.paste(trav, (MW // 2 - trav.width // 2, 1330), trav)
    img = vignette(img)
    # centre the rings layer on the portal disc (disc centre 540, 880)
    ring_cx, ring_cy = 540, 880

    def dyn(master, t, i):
        rot = rings.rotate(t * 42, resample=Image.BILINEAR, center=(540, 540))
        master.paste(rot, (0, 340), rot)
        return master

    return img, dyn, (1.0, 1.12, 0.0, 0.0, 0.05, -0.05)


def island_shape(rng, x, y, w, h, top_col, edge_col):
    """One floating island as an RGBA layer (rock + neon rim + towers)."""
    layer = Image.new("RGBA", (MW, MH), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    # rock body: flat top, tapering underside
    pts = [(x, y), (x + w, y),
           (x + w * 0.82, y + h * 0.55), (x + w * 0.55, y + h),
           (x + w * 0.38, y + h * 0.62), (x + w * 0.14, y + h * 0.5)]
    d.polygon(pts, fill=(26, 14, 52, 255))
    # neon rim along the top + hanging crystal
    d.line([(x, y), (x + w, y)], fill=edge_col + (255,), width=6)
    d.polygon([(x + w * 0.55, y + h * 0.55), (x + w * 0.62, y + h * 0.8),
               (x + w * 0.55, y + h)], fill=(90, 220, 255, 255))
    # towers with lit windows
    for k in range(int(rng.integers(2, 5))):
        tx = x + int(rng.integers(10, max(11, w - 60)))
        tw = int(rng.integers(26, 54))
        th = int(rng.integers(50, 130))
        d.rectangle([tx, y - th, tx + tw, y], fill=(40, 22, 78, 255))
        d.rectangle([tx, y - th, tx + tw, y - th + 5], fill=edge_col + (255,))
        for wy in range(y - th + 14, y - 8, 16):
            if rng.random() < 0.7:
                d.rectangle([tx + 5, wy, tx + tw - 5, wy + 7], fill=(255, 210, 120, 255))
    # top glow line
    g = glow_sprite(w, top_col)
    layer.paste(g, (x, y - w // 2), g)
    return layer


def scene5_starcity(rng):
    """Neon star-city on floating islands."""
    img = vgrad(MW, MH, [(0.0, (8, 4, 36)), (0.5, (30, 12, 78)), (1.0, (70, 18, 96))])
    img = add_arrays(img, nebula_layer((MW, MH), rng, [
        (280, 420, 380, 260, (150, 40, 170)),
        (820, 300, 360, 240, (40, 120, 190)),
        (540, 1300, 500, 300, (190, 60, 120)),
    ], blur=110))
    img = add_stars(img, rng, 460, ymax=1600)
    img = planet(img, 800, 1650, 150, (190, 160, 220), (110, 90, 160), (255, 205, 130))
    # islands on a separate layer so they can bob (NOT baked into the master)
    islands = Image.new("RGBA", (MW, MH), (0, 0, 0, 0))
    for (x, y, w, h, ec) in [(90, 520, 380, 260, (64, 220, 255)),
                             (560, 700, 430, 300, (255, 64, 178)),
                             (180, 1080, 420, 300, (255, 205, 110)),
                             (620, 1300, 340, 240, (64, 220, 255))]:
        isl = island_shape(rng, x, y, w, h, ec, ec)
        islands = Image.alpha_composite(islands, isl)
    img = vignette(img)

    def dyn(master, t, i):
        # bob the islands gently
        off = int(10 * math.sin(t * math.pi * 2))
        master.paste(islands, (0, off), islands)
        return master

    return img, dyn, (1.12, 1.0, 0.0, 0.0, -0.04, 0.05)


def scene6_bridge(rng):
    """Traveller walking a bridge of light across a nebula chasm."""
    img = vgrad(MW, MH, [(0.0, (10, 4, 38)), (0.5, (40, 12, 88)), (1.0, (16, 6, 40))])
    img = add_arrays(img, nebula_layer((MW, MH), rng, [
        (540, 500, 520, 320, (170, 50, 150)),
        (200, 1400, 380, 280, (40, 110, 180)),
        (900, 1500, 360, 260, (190, 60, 120)),
    ], blur=110))
    img = add_stars(img, rng, 420, ymax=1500)
    img = planet(img, 240, 300, 100, (200, 170, 220), (120, 90, 170), (255, 205, 130))
    d = ImageDraw.Draw(img, "RGBA")
    # bridge of light: one smooth glowing band along an arc + white core
    arc_pts = []
    for k in range(61):
        tt = k / 60.0
        arc_pts.append((60 + tt * 960, 1560 - 260 * math.sin(tt * math.pi) - 40 * tt))
    bridge = Image.new("RGBA", (MW, MH), (0, 0, 0, 0))
    bd = ImageDraw.Draw(bridge)
    bd.line(arc_pts, fill=(110, 210, 255, 255), width=30)
    bd.line(arc_pts, fill=(255, 130, 215, 160), width=16)
    bridge = bridge.filter(ImageFilter.GaussianBlur(10))
    img = Image.alpha_composite(img.convert("RGBA"), bridge).convert("RGB")
    d = ImageDraw.Draw(img, "RGBA")
    d.line(arc_pts, fill=(255, 255, 255, 230), width=7)
    # glow under the bridge
    glow = glow_sprite(700, (120, 180, 255))
    img.paste(glow, (190, 1150), glow)
    img = vignette(img)
    trav = traveller_sprite(620)

    def dyn(master, t, i):
        # traveller walks left -> right along the bridge arc
        tt = 0.12 + 0.76 * t
        bx = 60 + tt * 960
        by = 1560 - 260 * math.sin(tt * math.pi) - 40 * tt
        bob = int(6 * math.sin(t * math.pi * 14))
        master.paste(trav, (int(bx - trav.width // 2), int(by - trav.height + 30 + bob)), trav)
        return master

    return img, dyn, (1.0, 1.12, -0.05, 0.05, 0.0, 0.0)


def scene7_aurora(rng):
    """Aurora bands + a comet over dark mountains."""
    img = vgrad(MW, MH, [(0.0, (4, 8, 30)), (0.55, (14, 24, 64)), (1.0, (8, 4, 26))])
    img = add_stars(img, rng, 620, ymax=1700)
    # aurora bands: wavy thick lines, blurred, screen-blended
    aur = Image.new("RGB", (MW, MH), (0, 0, 0))
    ad = ImageDraw.Draw(aur)
    for (base_y, amp, col, wd) in [(420, 90, (60, 220, 190), 90),
                                   (560, 120, (90, 120, 255), 110),
                                   (700, 80, (220, 80, 200), 80)]:
        pts = []
        for x in range(0, MW + 1, 12):
            y = base_y + amp * math.sin(x / 170.0 + base_y) + 30 * math.sin(x / 61.0)
            pts.append((x, y))
        ad.line(pts, fill=col, width=wd)
    aur = aur.filter(ImageFilter.GaussianBlur(46))
    img = screen_blend(img, aur)
    # mountains
    mtn = Image.new("RGBA", (MW, MH), (0, 0, 0, 0))
    md = ImageDraw.Draw(mtn)
    pts = [(0, MH)]
    x = 0
    while x < MW:
        pts.append((x, int(rng.integers(1420, 1620))))
        x += int(rng.integers(80, 180))
    pts += [(MW, MH)]
    md.polygon(pts, fill=(16, 10, 38, 255))
    img = Image.alpha_composite(img.convert("RGBA"), mtn).convert("RGB")
    img = vignette(img)
    comet_glow = glow_sprite(260, (170, 230, 255))

    def dyn(master, t, i):
        # comet streaks top-left -> bottom-right across the sky
        hx = 120 + t * 760
        hy = 180 + t * 560
        d = ImageDraw.Draw(master, "RGBA")
        for k in range(14):
            kk = k / 13.0
            tx = hx - kk * 300
            ty = hy - kk * 210
            a = int(200 * (1 - kk))
            d.line([(tx, ty), (tx - 26, ty - 18)], fill=(200, 235, 255, a), width=max(1, 7 - k // 2))
        master.paste(comet_glow, (int(hx - 130), int(hy - 130)), comet_glow)
        d.ellipse([hx - 14, hy - 14, hx + 14, hy + 14], fill=(255, 255, 255, 255))
        return master

    return img, dyn, (1.12, 1.0, 0.0, 0.0, 0.0, 0.08)


def scene8_dawn(rng):
    """Closing: the traveller returns, dawn nebula — bookend of shot 1."""
    img = vgrad(MW, MH, [(0.0, (14, 6, 44)), (0.45, (74, 22, 96)),
                          (0.72, (150, 60, 90)), (1.0, (30, 8, 46))])
    img = add_arrays(img, nebula_layer((MW, MH), rng, [
        (300, 420, 420, 300, (170, 60, 150)),
        (760, 300, 380, 260, (60, 130, 200)),
        (540, 640, 520, 300, (230, 110, 90)),
        (180, 900, 300, 200, (120, 50, 150)),
    ], blur=110))
    img = add_stars(img, rng, 380, ymax=1300)
    img = planet(img, 830, 330, 120, (220, 180, 200), (130, 95, 160), (255, 215, 140))
    # ridge silhouette (same shape family as scene 1)
    ridge = Image.new("RGBA", (MW, MH), (0, 0, 0, 0))
    rd = ImageDraw.Draw(ridge)
    pts = [(0, MH)]
    x = 0
    while x < MW:
        pts.append((x, int(rng.integers(1560, 1720))))
        x += int(rng.integers(70, 170))
    pts += [(MW, MH)]
    rd.polygon(pts, fill=(14, 6, 32, 255))
    img = Image.alpha_composite(img.convert("RGBA"), ridge).convert("RGB")
    # rising sun glow on the horizon
    sun = glow_sprite(760, (255, 170, 90))
    img.paste(sun, (MW // 2 - 380, 1080), sun)
    trav = traveller_sprite(860)
    img.paste(trav, (MW // 2 - trav.width // 2, 1010), trav)
    img = vignette(img)
    orb = glow_sprite(220, (255, 200, 90))

    def dyn(master, t, i):
        s = 1.0 + 0.18 * math.sin(t * math.pi * 4)
        g = orb.resize((int(220 * s), int(220 * s)), Image.BILINEAR)
        master.paste(g, (MW // 2 + 150 - g.width // 2, 1010 + 255 - g.height // 2), g)
        return master

    return img, dyn, (1.0, 1.12, 0.0, 0.0, 0.06, 0.0)


SCENE_BUILDERS = [scene1_opening, scene2_crystals, scene3_chrome, scene4_sigil,
                  scene5_starcity, scene6_bridge, scene7_aurora, scene8_dawn]

# ---------------------------------------------------------------- audio

def midi_to_freq(m):
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def synth_audio():
    """Original synth-pad progression + shimmer arpeggio, 60 s stereo."""
    sr = 44100
    n = int(DUR * sr)
    t = np.arange(n, dtype=np.float64) / sr
    mix = np.zeros((2, n), dtype=np.float64)
    rng = np.random.default_rng(SEED + 55)

    chords = [  # (midi notes, seconds)
        ([48, 52, 55, 59, 62], 15.0),   # Cmaj9
        ([45, 48, 52, 55, 59], 15.0),   # Am9
        ([41, 45, 48, 52, 55], 15.0),   # Fmaj9
        ([43, 47, 50, 52, 55], 15.0),   # G6
    ]
    start = 0.0
    for notes, length in chords:
        m = int(length * sr)
        tt = np.arange(m, dtype=np.float64) / sr
        seg = np.zeros((2, m), dtype=np.float64)
        for note in notes:
            f = midi_to_freq(note)
            for k in range(1, 7):
                amp = 0.30 / (k ** 1.6)
                # detuned pair: left +3 cents, right -3 cents
                seg[0] += amp * np.sin(2 * np.pi * f * k * 1.0017 * tt + 0.3 * k)
                seg[1] += amp * np.sin(2 * np.pi * f * k * 0.9983 * tt)
        # sub octave under the root
        f0 = midi_to_freq(notes[0] - 12)
        seg[0] += 0.22 * np.sin(2 * np.pi * f0 * tt)
        seg[1] += 0.22 * np.sin(2 * np.pi * f0 * tt + 0.4)
        # slow swell + 2 s raised-cosine crossfades at both ends
        env = np.ones(m)
        fl = int(2.0 * sr)
        env[:fl] = 0.5 - 0.5 * np.cos(np.pi * np.arange(fl) / fl)
        env[-fl:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(fl) / fl)
        trem = 0.85 + 0.15 * np.sin(2 * np.pi * 0.08 * tt)
        seg *= env[None, :] * trem[None, :]
        s0 = int(start * sr)
        mix[:, s0:s0 + m] += seg
        start += length

    # shimmer arpeggio: pentatonic, one note per 0.45 s, alternating pan
    scale = [72, 74, 76, 79, 81, 84, 88, 91]
    step = 0.45
    k = 0
    while k * step < DUR - 1.0:
        note = int(rng.choice(scale))
        f = midi_to_freq(note)
        dur = 1.6
        m = int(dur * sr)
        tt = np.arange(m, dtype=np.float64) / sr
        decay = np.exp(-tt / 0.45)
        tone = (np.sin(2 * np.pi * f * tt)
                + 0.35 * np.sin(2 * np.pi * f * 2 * tt)) * decay * 0.16
        s0 = int(k * step * sr)
        m_eff = min(m, n - s0)
        if m_eff <= 0:
            break
        tone = tone[:m_eff]
        if k % 2 == 0:
            mix[0, s0:s0 + m_eff] += tone
            mix[1, s0:s0 + m_eff] += tone * 0.45
        else:
            mix[0, s0:s0 + m_eff] += tone * 0.45
            mix[1, s0:s0 + m_eff] += tone
        k += 1

    # master fades + normalise
    env = np.ones(n)
    fl = int(2.0 * sr)
    env[:fl] = 0.5 - 0.5 * np.cos(np.pi * np.arange(fl) / fl)
    fo = int(5.0 * sr)
    env[-fo:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(fo) / fo)
    mix *= env[None, :]
    peak = np.max(np.abs(mix))
    mix *= 0.85 / peak
    pcm = np.clip(mix, -1.0, 1.0)
    pcm16 = (pcm * 32767).astype(np.int16)
    with wave.open(AUDIO_PATH, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.T.tobytes())
    print(f"audio: {AUDIO_PATH} ({os.path.getsize(AUDIO_PATH)} bytes)", flush=True)


# ---------------------------------------------------------------- render

def cam_crop(cam, t):
    z0, z1, px0, px1, py0, py1 = cam
    z = z0 + (z1 - z0) * t
    cw, ch = MW / z, MH / z
    slack_x, slack_y = MW - cw, MH - ch
    px = px0 + (px1 - px0) * t
    py = py0 + (py1 - py0) * t
    x0 = slack_x * (0.5 + 0.5 * px)
    y0 = slack_y * (0.5 + 0.5 * py)
    return (int(x0), int(y0), int(x0 + cw), int(y0 + ch))


def grain_tiles():
    rng = np.random.default_rng(SEED + 777)
    return [rng.integers(-6, 7, size=(H, W, 3), dtype=np.int16) for _ in range(6)]


def render_frame(master, dyn, cam, t):
    m = master.copy()
    dyn(m, t, 0)
    return m.crop(cam_crop(cam, t)).resize((W, H), Image.BILINEAR)


def render_still(t_sec, out_path):
    """Render one frame at t_sec (for fast visual QC before the full render)."""
    si = min(int(t_sec // SCENE_LEN), SCENES - 1)
    t = (t_sec - si * SCENE_LEN) / SCENE_LEN
    rng = np.random.default_rng(SEED + si * 1000)
    master, dyn, cam = SCENE_BUILDERS[si](rng)
    fr = render_frame(master, dyn, cam, t)
    fr.save(out_path)
    print(f"still scene {si + 1} t={t_sec:.2f} -> {out_path}", flush=True)


def render_video():
    synth_audio()
    tiles = grain_tiles()
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "pipe:0",
        "-i", AUDIO_PATH,
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p", "-threads", "1",
        "-video_track_timescale", "24000",
        "-c:a", "aac", "-b:a", "160k", "-ar", "44100",
        "-movflags", "+faststart", "-map_metadata", "-1",
        "-metadata", "creation_time=",
        "-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact",
        "-shortest", VIDEO_PATH,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    frame_no = 0
    try:
        for si, builder in enumerate(SCENE_BUILDERS):
            rng = np.random.default_rng(SEED + si * 1000)
            master, dyn, cam = builder(rng)
            for i in range(FRAMES_PER_SCENE):
                t = (i + 0.5) / FRAMES_PER_SCENE
                fr = render_frame(master, dyn, cam, t)
                arr = np.asarray(fr).astype(np.int16) + tiles[frame_no % 6]
                proc.stdin.write(np.clip(arr, 0, 255).astype(np.uint8).tobytes())
                frame_no += 1
                if frame_no % 360 == 0:
                    print(f"  ... {frame_no}/{TOTAL_FRAMES} frames", flush=True)
            del master
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed with code {proc.returncode}")
    print(f"video: {VIDEO_PATH} ({os.path.getsize(VIDEO_PATH)} bytes, "
          f"{frame_no} frames)", flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--still":
        render_still(float(sys.argv[2]), sys.argv[3])
    else:
        render_video()
