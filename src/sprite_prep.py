"""Chroma-key extraction, green-spill removal, and studio background preparation for 2D cast sprites."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .config import RAW_ASSETS_DIR, SPRITES_DIR

# Calibrated mouth positions (x_frac, y_frac) relative to the cropped character sprite
# and soft bottom bust fade so sprites seat seamlessly on the couch.
DEFAULT_MOUTH_ANCHORS: Dict[str, Tuple[float, float]] = {
    "JAX": (0.64, 0.495),
    "MILO": (0.63, 0.51),
    "ZOE": (0.33, 0.51),
    "JAX_BAND": (0.468, 0.256),
    "MILO_BAND": (0.432, 0.296),
    "ZOE_BAND": (0.502, 0.312),
}

# Calibrated eye blink anchors: (left_x_frac, right_x_frac, y_frac, rx_px, ry_px)
DEFAULT_EYE_ANCHORS: Dict[str, Tuple[float, float, float, int, int]] = {
    "JAX": (0.535, 0.725, 0.365, 22, 11),
    "MILO": (0.505, 0.720, 0.352, 21, 10),
    "ZOE": (0.212, 0.412, 0.372, 18, 10),
    "JAX_BAND": (0.440, 0.528, 0.190, 12, 6),
    "MILO_BAND": (0.418, 0.538, 0.207, 13, 6),
    "ZOE_BAND": (0.422, 0.562, 0.225, 13, 6),
}


def chroma_key_green(img: Image.Image) -> Image.Image:
    """Clean flood-fill green-screen removal + spill suppression for cartoon cel-shaded artwork."""
    rgba = img.convert("RGBA")
    arr = np.array(rgba, dtype=np.float32)
    h, w, _ = arr.shape
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Green dominance metric: bright #00FF00 background has huge G - max(R, B)
    max_rb = np.maximum(r, b)
    g_excess = g - max_rb
    is_green = (g > 115) & (g_excess > 38)

    # Flood-fill from all 4 image edges so interior non-background pixels are never accidentally punched out
    visited = np.zeros((h, w), dtype=bool)
    bg_mask = np.zeros((h, w), dtype=bool)
    q: deque[Tuple[int, int]] = deque()

    for x in range(w):
        for y in (0, h - 1):
            if is_green[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if is_green[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))

    while q:
        cy, cx = q.popleft()
        bg_mask[cy, cx] = True
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                if is_green[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))

    # Build soft alpha around boundary to kill jagged chroma edges
    alpha = np.where(bg_mask, 0.0, 255.0).astype(np.float32)

    # Soft transition for pixels right on the chroma border with moderate green spill
    soft_green = (g > 90) & (g_excess > 18) & (~bg_mask)
    if np.any(soft_green):
        # Dilate bg_mask by 3 pixels using simple shifts to only touch outer boundary fringe
        fringe = np.zeros_like(bg_mask)
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                shifted = np.roll(np.roll(bg_mask, dy, axis=0), dx, axis=1)
                fringe |= shifted
        edge_green = soft_green & fringe
        # Reduce alpha proportionally to green excess on the edge and clamp green spill
        spill_factor = np.clip((g_excess - 18.0) / 55.0, 0.0, 1.0)
        alpha = np.where(edge_green, alpha * (1.0 - spill_factor * 0.92), alpha)
        arr[:, :, 1] = np.where(fringe & (g > max_rb), max_rb + (g - max_rb) * 0.15, g)

    # Global gentle green-despill on anti-aliased black outline edges
    despill = (g > max_rb + 12) & (alpha > 0)
    arr[:, :, 1] = np.where(despill, max_rb + 4.0, arr[:, :, 1])
    arr[:, :, 3] = np.clip(alpha, 0, 255)

    out = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
    # Crop tightly to non-transparent pixels
    bbox = out.getbbox()
    if bbox:
        pad = 6
        x0 = max(0, bbox[0] - pad)
        y0 = max(0, bbox[1] - pad)
        x1 = min(w, bbox[2] + pad)
        y1 = min(h, bbox[3] + pad)
        out = out.crop((x0, y0, x1, y1))

    # Slight alpha smoothing for ultra-clean anti-aliased edge
    r_ch, g_ch, b_ch, a_ch = out.split()
    a_ch = a_ch.filter(ImageFilter.GaussianBlur(radius=0.6))
    out = Image.merge("RGBA", (r_ch, g_ch, b_ch, a_ch))
    return out


def _apply_soft_bust_bottom(img: Image.Image) -> Image.Image:
    """Gentle curved fade on the bottom 12% so flat-cut torsos blend cleanly onto the couch."""
    arr = np.array(img, dtype=np.float32)
    h, w, _ = arr.shape
    fade_start = int(h * 0.87)
    if fade_start < h:
        rows = np.linspace(1.0, 0.0, h - fade_start)[:, None]
        arr[fade_start:, :, 3] *= rows
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def _sample_skin_color(img: Image.Image, mouth_frac: Tuple[float, float]) -> Tuple[int, int, int]:
    """Sample median skin RGB slightly above the character's mouth for seamless mouth-rig masking."""
    w, h = img.size
    mx = int(w * mouth_frac[0])
    my = int(h * (mouth_frac[1] - 0.035))
    patch = img.crop((max(0, mx - 14), max(0, my - 10), min(w, mx + 14), min(h, my + 6)))
    arr = np.array(patch)
    opaque = arr[arr[:, :, 3] > 200]
    if len(opaque) == 0:
        return (228, 182, 146)
    # Exclude dark ink outline pixels (brightness > 95)
    bright = opaque[(opaque[:, 0].astype(int) + opaque[:, 1].astype(int) + opaque[:, 2].astype(int)) > 270]
    target = bright if len(bright) > 5 else opaque
    med = np.median(target[:, :3], axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


def prepare_all_sprites(force: bool = False) -> Dict[str, dict]:
    """Prepare studio background (1080x1920) and transparent character sprites + rig metadata."""
    SPRITES_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = SPRITES_DIR / "rig_meta.json"
    if meta_path.exists() and not force:
        return json.loads(meta_path.read_text(encoding="utf-8"))

    # 1. Studio & 3 Unique Band Gig Stage Backgrounds (1080x1920)
    bg_specs = [
        ("studio_bg.jpg", "studio_bg.png", (42, 24, 48)),
        ("gig_punk_bg.jpg", "gig_punk_bg.png", (58, 22, 24)),
        ("gig_synth_bg.jpg", "gig_synth_bg.png", (20, 26, 58)),
        ("gig_rooftop_bg.jpg", "gig_rooftop_bg.png", (38, 28, 52)),
    ]
    for raw_bg_name, out_bg_name, fb_col in bg_specs:
        bg_raw = RAW_ASSETS_DIR / raw_bg_name
        bg_out = SPRITES_DIR / out_bg_name
        if bg_raw.exists():
            bg = Image.open(bg_raw).convert("RGB")
            target_w, target_h = 1080, 1920
            scale = max(target_w / bg.width, target_h / bg.height)
            nw, nh = int(bg.width * scale), int(bg.height * scale)
            bg = bg.resize((nw, nh), Image.Resampling.LANCZOS)
            left = (nw - target_w) // 2
            top = (nh - target_h) // 2
            bg = bg.crop((left, top, left + target_w, top + target_h))
            bg.save(bg_out)
        elif not bg_out.exists():
            bg = Image.new("RGB", (1080, 1920), (16, 18, 28))
            draw = ImageDraw.Draw(bg)
            draw.rectangle([0, 920, 1080, 1520], fill=fb_col)
            bg.save(bg_out)

    # 2. Characters (Couch Busts + Rockstar Band Instrument Sprites)
    rig_meta: Dict[str, dict] = {}
    sprite_jobs = [
        ("JAX", "jax.jpg", "jax.png", 520, 1.0),
        ("MILO", "milo.jpg", "milo.png", 520, 1.0),
        ("ZOE", "zoe.jpg", "zoe.png", 520, 1.0),
        ("JAX_BAND", "jax_band.jpg", "jax_band.png", 560, 0.54),
        ("MILO_BAND", "milo_band.jpg", "milo_band.png", 560, 0.56),
        ("ZOE_BAND", "zoe_band.jpg", "zoe_band.png", 560, 0.56),
    ]
    for char_key, raw_name, out_name, target_h, mouth_scale in sprite_jobs:
        raw_path = RAW_ASSETS_DIR / raw_name
        out_path = SPRITES_DIR / out_name
        mouth_frac = DEFAULT_MOUTH_ANCHORS[char_key]

        if raw_path.exists():
            src = Image.open(raw_path)
            keyed = chroma_key_green(src)
            scale = target_h / max(1, keyed.height)
            keyed = keyed.resize((int(keyed.width * scale), target_h), Image.Resampling.LANCZOS)
            keyed = _apply_soft_bust_bottom(keyed)
            skin_rgb = _sample_skin_color(keyed, mouth_frac)
            keyed.save(out_path)
            rig_meta[char_key] = {
                "sprite_path": str(out_path),
                "width": keyed.width,
                "height": keyed.height,
                "mouth_frac": list(mouth_frac),
                "mouth_scale": mouth_scale,
                "eye_anchor": list(DEFAULT_EYE_ANCHORS[char_key]),
                "skin_rgb": list(skin_rgb),
            }
        else:
            base_k = char_key.replace("_BAND", "")
            if base_k in rig_meta:
                rig_meta[char_key] = dict(rig_meta[base_k])
            else:
                fallback = Image.new("RGBA", (420, target_h), (0, 0, 0, 0))
                d = ImageDraw.Draw(fallback)
                d.ellipse([80, 40, 340, 310], fill=(230, 185, 150, 255), outline=(10, 10, 10, 255), width=8)
                fallback.save(out_path)
                rig_meta[char_key] = {
                    "sprite_path": str(out_path),
                    "width": 420,
                    "height": target_h,
                    "mouth_frac": [0.5, 0.45],
                    "mouth_scale": mouth_scale,
                    "skin_rgb": [230, 185, 150],
                }

    meta_path.write_text(json.dumps(rig_meta, indent=2), encoding="utf-8")
    return rig_meta


if __name__ == "__main__":
    info = prepare_all_sprites(force=True)
    print(json.dumps(info, indent=2))
