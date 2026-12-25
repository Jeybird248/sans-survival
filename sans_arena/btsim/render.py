"""Draw one BTArena env as an RGB frame (debug videos; not the real game's art)."""
import math

import numpy as np
from PIL import Image, ImageDraw

from .script import KIND, COLOR, K_BONE, K_STAB, K_WARN, K_SKULL, K_BEAM, K_PLAT

COLORS = {0: (255, 255, 255), 1: (20, 170, 255), 2: (255, 160, 30)}


def _poly(cx, cy, hw, hh, a):
    c, s = math.cos(a), math.sin(a)
    pts = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    return [(cx + c * x - s * y, cy + s * x + c * y) for x, y in pts]


def render_frame(env, i=0, caption=None, scale=1.0):
    img = Image.new("RGB", (640, 480), (0, 0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    geo = env._geo if getattr(env, "_geo", None) is not None else env.geometry(env.tick)
    box = env.box_at(env.tick)[i].tolist()
    L, T, R, B = box
    d.rectangle([L, T, R, B], outline=(255, 255, 255), width=5)
    kind = env.haz[i, :, KIND].long().tolist()
    color = env.haz[i, :, COLOR].long().tolist()
    vis = geo["visible"][i].tolist()
    act = geo["active"][i].tolist()
    cx, cy, hw, hh, a = (geo[k][i].tolist() for k in ("cx", "cy", "hw", "hh", "a"))
    order = sorted(range(len(kind)), key=lambda j: {K_WARN: 0, K_PLAT: 1, K_BEAM: 2, K_SKULL: 3}.get(kind[j], 4))
    for j in order:
        if not vis[j]:
            continue
        p = _poly(cx[j], cy[j], max(hw[j], 0.5), max(hh[j], 0.5), a[j])
        k = kind[j]
        if k == K_WARN:
            d.polygon(p, outline=(0, 255, 0, 200), fill=(0, 255, 0, 40))
        elif k == K_PLAT:
            d.polygon(p, fill=(0, 200, 60))
        elif k == K_SKULL:
            d.polygon(p, outline=(200, 200, 200), fill=(90, 90, 90, 160))
        elif k == K_BEAM:
            if act[j]:
                d.polygon(p, fill=(255, 255, 255, 230))
        else:
            d.polygon(p, fill=COLORS.get(color[j], (255, 255, 255)))
    hx, hy = env.pos[i].tolist()
    hc = (255, 0, 0) if env.mode[i] == 0 else (0, 60, 255)
    d.rectangle([hx - 8, hy - 8, hx + 8, hy + 8], outline=hc, width=2)
    d.rectangle([hx - 2, hy - 2, hx + 2, hy + 2], fill=hc)
    txt = f"t={int(env.tick[i])} hits={int(env.hits[i])}" + (f"  {caption}" if caption else "")
    d.text((8, 8), txt, fill=(255, 255, 0))
    out = np.asarray(img)
    if scale != 1.0:
        out = np.asarray(img.resize((int(640 * scale), int(480 * scale))))
    return out
