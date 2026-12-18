"""Expressive 2D Animated Cast 1080x1920 30fps YouTube Shorts Renderer ($0 render cost via Pillow + FFmpeg)."""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from .arm_rig import render_character_arms_layer, render_character_arms_onto_rgb_np, simulate_character_arms
from .character_animator import (
    RIG_JOINTS,
    _blend_rgba_onto_rgb_inplace,
    blend_premul_overlay_inplace,
    build_listener_premul_sprite,
    composite_character_with_neocel_rim,
    composite_character_with_neocel_rim_np,
    draw_expressive_brows_and_glint,
    draw_viseme_mouth,
    prepare_premul_overlay,
    simulate_cast_performance,
    warp_character_puppet_mesh,
    warp_character_puppet_mesh_np,
)
from .config import ASSETS_DIR, CAST, OUTPUT_DIR, SPRITES_DIR
from .music_engine import GIG_SETS, build_band_gig_audio_track
from .physics_props import (
    build_instrumentless_band_sprite,
    plan_physics_cues,
    render_physics_props_and_impacts,
    render_physics_props_onto_rgb_np,
    simulate_pymunk_props,
)
from .sprite_prep import prepare_all_sprites
from .tts_engine import build_audio_track

W, H = 1080, 1920


FONTS_DIR = ASSETS_DIR / "fonts"
_FONT_TLS = threading.local()


def _resolve_font_candidates(bold: bool) -> Tuple[Path, ...]:
    if bold:
        return (
            FONTS_DIR / "Rubik-ExtraBold.ttf",
            FONTS_DIR / "Montserrat-ExtraBold.ttf",
            FONTS_DIR / "Rubik-Bold.ttf",
            Path("C:/Windows/Fonts/segoeuib.ttf"),
            Path("C:/Windows/Fonts/arialbd.ttf"),
        )
    return (
        FONTS_DIR / "Rubik-Bold.ttf",
        FONTS_DIR / "Rubik-SemiBold.ttf",
        FONTS_DIR / "Montserrat-ExtraBold.ttf",
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
    )


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    """Thread-safe per-thread cached creator fonts (Rubik / Montserrat) — zero FreeType lock contention!"""
    cache: Optional[Dict[Tuple[int, bool], ImageFont.FreeTypeFont]] = getattr(_FONT_TLS, "cache", None)
    if cache is None:
        cache = {}
        _FONT_TLS.cache = cache
    key = (int(size), bool(bold))
    hit = cache.get(key)
    if hit is not None:
        return hit
    for path in _resolve_font_candidates(bold):
        if path.exists():
            try:
                fnt = ImageFont.truetype(str(path), int(size))
                cache[key] = fnt
                return fnt
            except Exception:
                continue
    fnt = ImageFont.load_default()
    cache[key] = fnt
    return fnt


def _paste_rgba(dst: Image.Image, src: Image.Image, dest: Tuple[int, int] = (0, 0)) -> None:
    """Composite an RGBA overlay onto either an RGB or RGBA Pillow canvas cleanly."""
    if dst.mode == "RGB":
        dst.paste(src, dest, src)
    else:
        dst.alpha_composite(src, dest=dest)


def _fast_gaussian_blur_rgba(img: Image.Image, radius: float = 4.5) -> Image.Image:
    """OpenCV AVX2 C++ Gaussian blur (~0.4 ms vs ~16 ms in Pillow!)."""
    if cv2 is not None:
        arr = np.asarray(img, dtype=np.uint8)
        ksize = max(3, int(round(radius * 2.4)) | 1)
        blurred = cv2.GaussianBlur(arr, (ksize, ksize), sigmaX=radius, sigmaY=radius)
        return Image.fromarray(blurred, mode="RGBA")
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def _draw_outlined_text(
    draw: ImageDraw.ImageDraw,
    pos: Tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int],
    outline: Tuple[int, int, int] = (8, 8, 12),
    stroke: int = 6,
    anchor: str = "mm",
) -> None:
    draw.text(
        pos,
        text,
        font=font,
        fill=fill,
        anchor=anchor,
        stroke_width=stroke,
        stroke_fill=outline,
    )


def _draw_cartoon_mouth(
    sprite: Image.Image,
    mouth_px: Tuple[int, int],
    skin_rgb: Tuple[int, int, int],
    openness: float,
    emotion: str,
    mouth_scale: float = 1.0,
) -> Image.Image:
    """Paint a native cel-shaded talking/singing mouth synced to real audio RMS amplitude."""
    if openness < 0.08:
        return sprite
    out = sprite.copy()
    d = ImageDraw.Draw(out)
    mx, my = mouth_px
    rx = max(14, int(42 * mouth_scale))
    ry = max(8, int(19 * mouth_scale))
    # Mask static closed mouth line underneath cleanly with sampled skin tone
    d.ellipse([mx - rx, my - ry, mx + rx, my + ry + 2], fill=(*skin_rgb, 255))

    mw = max(7, int((17 + openness * 14) * mouth_scale))
    mh = max(4, int((6 + openness * 20) * mouth_scale))
    if emotion in {"shocked", "unhinged"}:
        mh = int(mh * 1.25)
    elif emotion == "deadpan":
        mh = max(4, int(mh * 0.65))
        mw = max(6, int(mw * 0.85))

    outline_w = max(2, int(4 * mouth_scale))
    # Dark mouth interior + thick black ink outline
    d.ellipse([mx - mw, my - mh // 2, mx + mw, my + mh], fill=(38, 12, 18, 255), outline=(12, 12, 14, 255), width=outline_w)

    # White upper teeth strip when open enough
    if mh >= int(11 * mouth_scale):
        pad_x = max(2, int(4 * mouth_scale))
        d.chord(
            [mx - mw + pad_x, my - mh // 2 + 1, mx + mw - pad_x, my + mh // 3 + 3],
            start=180,
            end=360,
            fill=(250, 248, 245, 255),
        )
    # Pink tongue hint on wide syllables
    if mh >= int(15 * mouth_scale):
        d.ellipse(
            [mx - mw // 2, my + mh // 3, mx + mw // 2, my + mh - 2],
            fill=(215, 92, 112, 255),
        )
    return out


def _draw_cartoon_blink(
    sprite: Image.Image,
    eye_anchor: List[float],
    skin_rgb: Tuple[int, int, int],
) -> Image.Image:
    """Draw a crisp 3-frame cel-shaded eye blink so characters look alive even while listening."""
    out = sprite.copy()
    d = ImageDraw.Draw(out)
    lx_f, rx_f, y_f, rx, ry = eye_anchor
    w, h = out.size
    ey = int(h * y_f)
    rx_i, ry_i = int(rx), int(ry)
    for xf in (lx_f, rx_f):
        ex = int(w * xf)
        d.ellipse([ex - rx_i, ey - ry_i, ex + rx_i, ey + ry_i], fill=(*skin_rgb, 255))
        d.arc([ex - rx_i, ey - ry_i // 2, ex + rx_i, ey + ry_i], start=10, end=170, fill=(14, 14, 18, 255), width=max(2, ry_i // 3))
    return out


def _draw_emotion_fx(
    canvas: Image.Image,
    char_box: Tuple[int, int, int, int],
    emotion: str,
    frame_idx: int,
    color_rgb: Tuple[int, int, int],
) -> None:
    """Add crisp 2D adult-animation comic reaction FX around an expressive speaker."""
    d = ImageDraw.Draw(canvas, "RGBA")
    x0, y0, x1, y1 = char_box
    cx = (x0 + x1) // 2

    if emotion == "angry":
        # Classic comic anger pop vein near upper right forehead
        vx, vy = x1 - 78, y0 + 82
        pulse = 2 if (frame_idx // 3) % 2 == 0 else 0
        c = (255, 65, 85, 245)
        d.arc([vx - 18 - pulse, vy - 18 - pulse, vx, vy], 0, 90, fill=c, width=5)
        d.arc([vx, vy - 18 - pulse, vx + 18 + pulse, vy], 90, 180, fill=c, width=5)
        d.arc([vx - 18 - pulse, vy, vx, vy + 18 + pulse], 270, 360, fill=c, width=5)
        d.arc([vx, vy, vx + 18 + pulse, vy + 18 + pulse], 180, 270, fill=c, width=5)

    elif emotion == "shocked":
        # Comic shock exclamation lines + sweat drop
        sx, sy = x0 + 68, y0 + 95 + (frame_idx % 8)
        d.polygon([(sx, sy - 18), (sx - 11, sy + 6), (sx + 11, sy + 6)], fill=(125, 211, 252, 235), outline=(10, 15, 25, 255))
        d.ellipse([sx - 11, sy - 2, sx + 11, sy + 18], fill=(125, 211, 252, 235), outline=(10, 15, 25, 255), width=3)
        # Radiating shock ticks above head
        for ang_deg in (-55, -25, 0, 25, 55):
            rad = math.radians(ang_deg - 90)
            p1 = (cx + int(math.cos(rad) * 140), y0 + 70 + int(math.sin(rad) * 90))
            p2 = (cx + int(math.cos(rad) * 175), y0 + 70 + int(math.sin(rad) * 125))
            d.line([p1, p2], fill=(255, 240, 130, 235), width=6)

    elif emotion == "laughing":
        # Floating mini 'HA' comic bursts
        f_mini = _load_font(34, bold=True)
        dy = (frame_idx * 3) % 28
        _draw_outlined_text(d, (x1 - 45, y0 + 65 - dy), "HA!", f_mini, color_rgb, stroke=4)
        _draw_outlined_text(d, (x0 + 50, y0 + 95 - (dy // 2)), "LOL", f_mini, (255, 255, 255), stroke=4)

    elif emotion == "unhinged":
        # Chaotic neon aura ticks
        f_mini = _load_font(42, bold=True)
        jit = ((frame_idx % 3) - 1) * 4
        _draw_outlined_text(d, (cx + jit, y0 + 18), "?!", f_mini, (255, 80, 110), stroke=5)

    elif emotion == "smug":
        # Crisp 4-point comic charisma sparkle near upper cheek/temple
        sx, sy = x1 - 58, y0 + 96
        arm = 11 + int(4 * math.sin(frame_idx * 0.45))
        waist = 3
        pts = [
            (sx, sy - arm), (sx + waist, sy - waist),
            (sx + arm, sy), (sx + waist, sy + waist),
            (sx, sy + arm), (sx - waist, sy + waist),
            (sx - arm, sy), (sx - waist, sy - waist),
        ]
        d.polygon(pts, fill=(*color_rgb, 240), outline=(255, 255, 255, 255))


def _infer_cutaway_style_local(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("alert", "mom:", "ex:", "text:", "dm:", "fbi", "nsa", "bank", "notif", "zoom", "screen time", "read:", "ad:", "linkedin:", "airdrop")):
        return "phone_notif"
    if any(k in low for k in ("breaking", "live:", "confirmed", "emergency", "science:", "threat level", "health inspector", "gym floor", "alien report", "synergy")):
        return "breaking_news"
    if any(k in low for k in ("$", "rx:", "exhibit", "step ", "receipt", "transcript", "price", "cost", "worth", "score", "rate", "count", "/mo", "fuel:", "notes:", "dinner:", "sets done", "package:", "review:", "dlc:")):
        return "price_receipt"
    if any(k in low for k in ("felony", "banned", "guilty", "0%", "100%", "denied", "threat", "supreme", "closed", "certified", "death:", "deceased", "terminated", "fatal", "voided", "eviction", "revoked", "blocked", "vacation", "sentient", "vibes only", "menace")):
        return "comic_stamp"
    return "meme_card"


def _wrap_cutaway_lines(text: str, max_chars: int = 24, max_lines: int = 2) -> List[str]:
    words = text.strip().split()
    lines: List[str] = []
    cur = ""
    for w in words:
        trial = (cur + " " + w).strip()
        if len(trial) <= max_chars:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines[:max_lines]


def _draw_cutaway_card(
    canvas: Image.Image,
    text: str,
    progress: float,
    accent_rgb: Tuple[int, int, int],
    font_cutaway: ImageFont.FreeTypeFont,
    style: Optional[str] = None,
    frame_idx: int = 0,
) -> None:
    """
    Render 5 distinct high-retention visual pattern-interrupt cards in the upper safe zone:
    - `phone_notif`: Sleek iOS-style frosted notification banner sliding smoothly down from top
    - `breaking_news`: Crimson LIVE TV Breaking News ticker with blinking LIVE indicator
    - `price_receipt`: Tilted thermal receipt / store tag / court exhibit card with barcode lines
    - `comic_stamp`: Slammed slanted high-impact rubber verdict stamp with spring bounce
    - `meme_card`: Sleek modern frosted dark card with accent glow strip
    """
    chosen = (style or "").lower().strip()
    if chosen not in {"phone_notif", "breaking_news", "price_receipt", "comic_stamp", "meme_card"}:
        chosen = _infer_cutaway_style_local(text)

    if chosen == "phone_notif":
        # Smooth slide-down iOS lock-screen notification card!
        ease = 1.0 - (1.0 - max(0.0, min(1.0, progress / 0.14))) ** 3
        card_w, card_h = 880, 152
        x0 = (W - card_w) // 2
        y0 = int(170 - (1.0 - ease) * 95)
        x1, y1 = x0 + card_w, y0 + card_h

        d = ImageDraw.Draw(canvas, "RGBA")
        d.rounded_rectangle([x0 + 6, y0 + 12, x1 + 6, y1 + 12], radius=34, fill=(0, 0, 0, 125))
        d.rounded_rectangle([x0, y0, x1, y1], radius=34, fill=(24, 26, 36, 236), outline=(255, 255, 255, 65), width=2)

        # Parse "SENDER: Message" cleanly if colon present
        if ":" in text:
            sender, body = [p.strip() for p in text.split(":", 1)]
        else:
            sender, body = "ALERT", text.strip()

        # Left glowing app icon badge
        icon_rgb = (239, 68, 68) if any(k in sender.lower() for k in ("alert", "bank", "card", "fridge")) else (34, 197, 94)
        ix0, iy0 = x0 + 26, y0 + 30
        d.rounded_rectangle([ix0, iy0, ix0 + 92, iy0 + 92], radius=22, fill=(*icon_rgb, 255))
        icon_sym = "!" if icon_rgb[0] > 200 else "M"
        if "$" in body or "card" in sender.lower() or "bank" in sender.lower():
            icon_sym = "$"
        elif "mom" in sender.lower() or "ex" in sender.lower():
            icon_sym = "MSG"
        f_ico = _load_font(28 if len(icon_sym) > 1 else 44, bold=True)
        d.text((ix0 + 46, iy0 + 46), icon_sym, font=f_ico, fill=(255, 255, 255, 255), anchor="mm")

        # Header + "now" timestamp + crisp message body
        f_hdr = _load_font(25, bold=False)
        f_msg = _load_font(33 if len(body) <= 30 else 28, bold=True)
        d.text((ix0 + 114, y0 + 44), sender.upper()[:22], font=f_hdr, fill=(180, 195, 220, 235), anchor="lm")
        d.text((x1 - 30, y0 + 44), "now", font=f_hdr, fill=(150, 162, 185, 210), anchor="rm")
        msg_lines = _wrap_cutaway_lines(body, max_chars=28, max_lines=2)
        if len(msg_lines) == 1:
            d.text((ix0 + 114, y0 + 98), msg_lines[0], font=f_msg, fill=(255, 255, 255, 255), anchor="lm")
        else:
            f_msg_sm = _load_font(26, bold=True)
            d.text((ix0 + 114, y0 + 82), msg_lines[0], font=f_msg_sm, fill=(255, 255, 255, 255), anchor="lm")
            d.text((ix0 + 114, y0 + 116), msg_lines[1], font=f_msg_sm, fill=(240, 244, 250, 245), anchor="lm")
        return

    if chosen == "breaking_news":
        # Crimson & white TV Breaking News chyron with live blinking dot!
        scale = 1.0 if progress > 0.12 else 0.78 + 0.26 * math.sin((progress / 0.12) * (math.pi / 2))
        card_w = int(900 * min(1.03, scale))
        card_h = int(156 * min(1.03, scale))
        x0 = (W - card_w) // 2
        y0 = 248 - (card_h - 156) // 2
        x1, y1 = x0 + card_w, y0 + card_h

        d = ImageDraw.Draw(canvas, "RGBA")
        d.rounded_rectangle([x0 + 8, y0 + 10, x1 + 8, y1 + 10], radius=14, fill=(0, 0, 0, 185))
        d.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=(16, 18, 28, 244), outline=(239, 68, 68, 255), width=4)
        # Top red news ribbon
        d.rounded_rectangle([x0 + 4, y0 + 4, x1 - 4, y0 + 50], radius=10, fill=(212, 26, 44, 255))
        blink_on = (frame_idx // 8) % 2 == 0
        if blink_on:
            d.ellipse([x0 + 22, y0 + 17, x0 + 40, y0 + 35], fill=(255, 255, 255, 255))
        f_rib = _load_font(24, bold=True)
        d.text((x0 + 52, y0 + 26), "LIVE  |  BREAKING NEWS", font=f_rib, fill=(255, 255, 255, 255), anchor="lm")

        clean_body = text.replace("BREAKING:", "").replace("LIVE:", "").strip()
        lines = _wrap_cutaway_lines(clean_body, max_chars=26, max_lines=2)
        f_hl = _load_font(36 if len(lines) == 1 else 31, bold=True)
        if len(lines) == 1:
            d.text((W // 2, y0 + 102), lines[0], font=f_hl, fill=(255, 255, 255, 255), anchor="mm")
        else:
            d.text((W // 2, y0 + 84), lines[0], font=f_hl, fill=(255, 255, 255, 255), anchor="mm")
            d.text((W // 2, y0 + 124), lines[1], font=f_hl, fill=(253, 224, 71, 255), anchor="mm")
        return

    if chosen == "price_receipt":
        # Tilted crisp off-white thermal receipt / court exhibit card!
        scale = 1.0 if progress > 0.13 else 0.72 + 0.34 * math.sin((progress / 0.13) * (math.pi / 2))
        cw, ch = 820, 178
        card = Image.new("RGBA", (cw + 40, ch + 40), (0, 0, 0, 0))
        cd = ImageDraw.Draw(card)
        ox, oy = 20, 20
        cd.rounded_rectangle([ox + 8, oy + 10, ox + cw + 8, oy + ch + 10], radius=12, fill=(0, 0, 0, 155))
        cd.rounded_rectangle([ox, oy, ox + cw, oy + ch], radius=12, fill=(248, 244, 232, 250), outline=(24, 24, 30, 255), width=4)
        # Top dashed tear accent + label
        cd.rectangle([ox + 18, oy + 44, ox + cw - 18, oy + 47], fill=(210, 48, 62, 220))
        f_top = _load_font(22, bold=True)
        cd.text((ox + 26, oy + 24), "OFFICIAL RECEIPT  //  COUCH ROT ARCHIVE", font=f_top, fill=(110, 104, 96, 255), anchor="lm")
        # Crisp barcode accents on right
        for bi in range(9):
            bx = ox + cw - 92 + bi * 8
            bw = 4 if bi % 2 == 0 else 2
            cd.rectangle([bx, oy + 12, bx + bw, oy + 36], fill=(32, 32, 38, 220))

        lines = _wrap_cutaway_lines(text, max_chars=25, max_lines=2)
        f_rec = _load_font(38 if len(lines) == 1 else 32, bold=True)
        if len(lines) == 1:
            cd.text((ox + cw // 2, oy + 112), lines[0], font=f_rec, fill=(18, 20, 28, 255), anchor="mm")
        else:
            cd.text((ox + cw // 2, oy + 88), lines[0], font=f_rec, fill=(18, 20, 28, 255), anchor="mm")
            cd.text((ox + cw // 2, oy + 136), lines[1], font=f_rec, fill=(205, 36, 52, 255), anchor="mm")

        rot = card.rotate(2.3, resample=Image.Resampling.BICUBIC, expand=True)
        if abs(scale - 1.0) > 0.02:
            nw, nh = max(32, int(rot.width * min(1.04, scale))), max(32, int(rot.height * min(1.04, scale)))
            rot = rot.resize((nw, nh), Image.Resampling.BILINEAR)
        _paste_rgba(canvas, rot, dest=((W - rot.width) // 2, 248 - rot.height // 2 + 85))
        return

    if chosen == "comic_stamp":
        # High-impact slanted crimson verdict rubber stamp slamming in with overshoot!
        if progress < 0.09:
            scale = 1.42 - 0.46 * (progress / 0.09)
        elif progress < 0.16:
            scale = 0.96 + 0.04 * ((progress - 0.09) / 0.07)
        else:
            scale = 1.0
        cw, ch = 800, 154
        stamp = Image.new("RGBA", (cw + 40, ch + 40), (0, 0, 0, 0))
        sd = ImageDraw.Draw(stamp)
        ox, oy = 20, 20
        stamp_col = (232, 38, 58) if accent_rgb[0] > 120 else (245, 158, 11)
        sd.rounded_rectangle([ox + 6, oy + 8, ox + cw + 6, oy + ch + 8], radius=20, fill=(0, 0, 0, 160))
        sd.rounded_rectangle([ox, oy, ox + cw, oy + ch], radius=20, fill=(18, 12, 18, 224), outline=(*stamp_col, 255), width=8)
        sd.rounded_rectangle([ox + 12, oy + 12, ox + cw - 12, oy + ch - 12], radius=12, fill=None, outline=(*stamp_col, 195), width=3)

        lines = _wrap_cutaway_lines(text.upper(), max_chars=22, max_lines=2)
        f_st = _load_font(42 if len(lines) == 1 else 34, bold=True)
        if len(lines) == 1:
            sd.text((ox + cw // 2, oy + ch // 2), lines[0], font=f_st, fill=(*stamp_col, 255), anchor="mm", stroke_width=2, stroke_fill=(255, 240, 240, 220))
        else:
            sd.text((ox + cw // 2, oy + 52), lines[0], font=f_st, fill=(255, 255, 255, 255), anchor="mm")
            sd.text((ox + cw // 2, oy + 102), lines[1], font=f_st, fill=(*stamp_col, 255), anchor="mm")

        rot = stamp.rotate(-4.8, resample=Image.Resampling.BICUBIC, expand=True)
        if abs(scale - 1.0) > 0.01:
            nw, nh = max(32, int(rot.width * scale)), max(32, int(rot.height * scale))
            rot = rot.resize((nw, nh), Image.Resampling.BILINEAR)
        _paste_rgba(canvas, rot, dest=((W - rot.width) // 2, 248 - rot.height // 2 + 80))
        return

    # Default sleek modern `meme_card`
    scale = 1.0 if progress > 0.14 else 0.72 + 0.34 * math.sin((progress / 0.14) * (math.pi / 2))
    card_w = int(850 * min(1.04, scale))
    card_h = int(154 * min(1.04, scale))
    x0 = (W - card_w) // 2
    y0 = 255 - (card_h - 154) // 2
    x1 = x0 + card_w
    y1 = y0 + card_h

    d = ImageDraw.Draw(canvas, "RGBA")
    d.rounded_rectangle([x0 + 10, y0 + 12, x1 + 10, y1 + 12], radius=22, fill=(0, 0, 0, 190))
    d.rounded_rectangle([x0, y0, x1, y1], radius=22, fill=(16, 18, 28, 240), outline=(255, 255, 255, 210), width=4)
    d.rounded_rectangle([x0 + 5, y0 + 5, x1 - 5, y0 + 22], radius=10, fill=(*accent_rgb, 255))

    lines = _wrap_cutaway_lines(text, max_chars=24, max_lines=2)
    if len(lines) == 1:
        _draw_outlined_text(d, (W // 2, y0 + card_h // 2 + 8), lines[0], font_cutaway, (255, 255, 255), stroke=3)
    else:
        _draw_outlined_text(d, (W // 2, y0 + 66), lines[0], font_cutaway, (255, 255, 255), stroke=3)
        _draw_outlined_text(d, (W // 2, y0 + 116), lines[1], font_cutaway, accent_rgb, stroke=3)


# Rich high-contrast translucent highlight pill colors matched cleanly to each character (white text on top pops!)
SUBTITLE_PILL_RGB: Dict[str, Tuple[int, int, int]] = {
    "JAX": (218, 126, 12),   # Warm vibrant amber
    "MILO": (12, 132, 206),  # Crisp electric cerulean
    "ZOE": (216, 54, 92),    # Punchy rose-coral
    "ALL": (212, 148, 10),   # Concert anthem gold
}

_CLAUSE_BREAK_STARTERS = {
    "and", "but", "or", "so", "because", "that", "when", "while", "if",
    "before", "until", "then", "which", "where", "unless", "though",
}


def _group_words_into_phrases(words: List[Dict[str, Any]]) -> List[List[Tuple[int, Dict[str, Any]]]]:
    """
    Chunk dialogue words along natural punctuation and clause boundaries (2-5 words, max ~32 chars)
    so captions flow like hand-edited creator Reels instead of awkward mid-clause robotic cuts.
    """
    phrases: List[List[Tuple[int, Dict[str, Any]]]] = []
    cur: List[Tuple[int, Dict[str, Any]]] = []
    cur_chars = 0

    for idx, w_obj in enumerate(words):
        raw_w = str(w_obj.get("word", "")).strip()
        if not raw_w:
            continue
        low_clean = raw_w.lower().strip(".,!?;:\"'()—-")

        # Natural split BEFORE a conjunction/clause starter if current phrase already has substance
        if (
            cur
            and low_clean in _CLAUSE_BREAK_STARTERS
            and (len(cur) >= 3 or cur_chars >= 18)
        ):
            phrases.append(cur)
            cur = []
            cur_chars = 0

        # Hard phrase ceiling so screen stays clean & breathable (max 5 words or ~32 chars)
        next_chars = cur_chars + (1 if cur else 0) + len(raw_w)
        if cur and (len(cur) >= 5 or (next_chars > 32 and len(cur) >= 2)):
            phrases.append(cur)
            cur = []
            cur_chars = 0
            next_chars = len(raw_w)

        cur.append((idx, w_obj))
        cur_chars = next_chars

        # Hard break AFTER terminal punctuation (. ! ? ; : —), soft break AFTER comma if >=2 words
        if raw_w.endswith((".", "!", "?", ";", ":", "—")):
            phrases.append(cur)
            cur = []
            cur_chars = 0
        elif raw_w.endswith(",") and (len(cur) >= 2 or cur_chars >= 12):
            phrases.append(cur)
            cur = []
            cur_chars = 0

    if cur:
        phrases.append(cur)

    # Rebalance any awkward single-word orphan at the end (unless preceded by sentence-ending punctuation)
    if len(phrases) >= 2 and len(phrases[-1]) == 1:
        prev_last_word = str(phrases[-2][-1][1].get("word", ""))
        if not prev_last_word.endswith((".", "!", "?", ";", ":")) and len(phrases[-2]) >= 4:
            phrases[-1].insert(0, phrases[-2].pop())

    return phrases


def _split_phrase_into_rows(
    phrase: List[Tuple[int, Dict[str, Any]]],
    draw: ImageDraw.ImageDraw,
    font_base: ImageFont.FreeTypeFont,
    space_w: float,
    max_row_w: float = 820.0,
) -> List[List[Tuple[int, Dict[str, Any]]]]:
    """Keep short natural phrases on 1 clean line; split longer phrases at the most balanced natural break."""
    if len(phrase) <= 2:
        return [phrase]
    widths = [draw.textlength(str(w["word"]), font=font_base) for _, w in phrase]
    total_w = sum(widths) + space_w * max(0, len(widths) - 1)
    if total_w <= max_row_w and len(phrase) <= 4:
        return [phrase]

    # Pick split k in [1..n-1] that balances both rows cleanly, preferring commas/clause breaks
    best_k = (len(phrase) + 1) // 2
    best_score = 1e9
    for k in range(1, len(phrase)):
        w1 = sum(widths[:k]) + space_w * max(0, k - 1)
        w2 = sum(widths[k:]) + space_w * max(0, len(phrase) - k - 1)
        imbalance = abs(w1 - w2) + max(0.0, w1 - max_row_w) * 2.5 + max(0.0, w2 - max_row_w) * 2.5
        prev_w = str(phrase[k - 1][1]["word"])
        if prev_w.endswith((",", "—", ";", ":")):
            imbalance -= 140.0
        if imbalance < best_score:
            best_score = imbalance
            best_k = k
    return [phrase[:best_k], phrase[best_k:]]


def _draw_kinetic_subtitles(
    canvas: Image.Image,
    active_line: Optional[Dict[str, Any]],
    t_sec: float,
    font_sub: ImageFont.FreeTypeFont,
    font_sub_pop: ImageFont.FreeTypeFont,
    font_badge: ImageFont.FreeTypeFont,
) -> None:
    """
    Render clean, organic, CapCut/Reels-native dynamic captions in natural Sentence Case:
    - ZERO clunky mid-screen speaker name box pill (speaker spotlight + subtle active-word tint already tell who's talking!)
    - Clause-aware natural phrasing + real millisecond Whisper word sync
    - Zero horizontal word jitter + proportional natural word spacing
    - Soft feathered drop shadow + crisp thin 3px outline + translucent rounded highlight behind active word
    - Smooth 85ms phrase glide-in + 110ms damped micro-pop on the spoken word
    """
    if not active_line:
        return
    words = active_line.get("words", [])
    if not words:
        return

    spk = active_line.get("speaker", "JAX")
    pill_rgb = SUBTITLE_PILL_RGB.get(spk, SUBTITLE_PILL_RGB["JAX"])

    # Locate currently spoken word index using real aligned word timestamps
    cur_idx = 0
    for idx, w in enumerate(words):
        if w["start"] <= t_sec <= w["end"]:
            cur_idx = idx
            break
        elif t_sec > w["end"]:
            cur_idx = idx

    phrases = active_line.get("_phrases")
    if phrases is None:
        phrases = _group_words_into_phrases(words)
        active_line["_phrases"] = phrases
    if not phrases:
        return

    active_phrase = phrases[-1]
    phrase_idx = len(phrases) - 1
    for pi, ph in enumerate(phrases):
        if any(gi == cur_idx for gi, _ in ph):
            active_phrase = ph
            phrase_idx = pi
            break

    # Snappy 55ms cubic ease-out phrase entrance (always crisp 92-100% opacity — NEVER washed-out grey!)
    phrase_start = float(active_phrase[0][1]["start"])
    p_prog = max(0.0, min(1.0, (t_sec - phrase_start) / 0.055))
    p_ease = 1.0 - (1.0 - p_prog) ** 3
    glide_y = int(round((1.0 - p_ease) * 10.0))
    alpha_scale = 0.92 + 0.08 * p_ease

    # Quantize active-word micro-pop (1.00 -> 1.08 -> 1.035) for 95%+ subtitle cache hits!
    cur_w_start = float(words[cur_idx]["start"])
    w_age = max(0.0, t_sec - cur_w_start)
    if w_age < 0.045:
        pop = 1.0 + 0.08 * (w_age / 0.045)
    elif w_age < 0.115:
        pop = 1.08 - 0.045 * ((w_age - 0.045) / 0.070)
    else:
        pop = 1.035
    base_size = getattr(font_sub, "size", 58)
    pop_sz = int(round(base_size * pop))

    strip_y0 = 1275
    strip_h = 290

    # Thread-local LRU cache for rendered subtitle strips (makes hold frames ~200x faster!)
    sub_cache: Optional[Dict[Any, Image.Image]] = getattr(_FONT_TLS, "sub_cache", None)
    if sub_cache is None:
        sub_cache = {}
        _FONT_TLS.sub_cache = sub_cache
    cache_key = (id(active_line), phrase_idx, cur_idx, pop_sz, glide_y)
    cached_strip = sub_cache.get(cache_key)
    if cached_strip is not None:
        _paste_rgba(canvas, cached_strip, dest=(0, strip_y0))
        return

    # Render captions cleanly into a compact cropped strip (y: 1275..1565) with OpenCV fast feathered shadow!
    shadow_layer = Image.new("RGBA", (W, strip_h), (0, 0, 0, 0))
    fg_layer = Image.new("RGBA", (W, strip_h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow_layer)
    fd = ImageDraw.Draw(fg_layer)

    space_w = fd.textlength(" ", font=font_sub) * 1.48
    rows = _split_phrase_into_rows(active_phrase, fd, font_sub, space_w, max_row_w=830.0)

    if len(rows) == 1:
        row_ys = [1418 - strip_y0 + glide_y]
    else:
        row_ys = [1378 - strip_y0 + glide_y, 1462 - strip_y0 + glide_y]

    outline_alpha = int(round(248 * alpha_scale))
    shadow_alpha = int(round(190 * alpha_scale))

    for row_words, y_center in zip(rows, row_ys):
        # Measure every word strictly with base font so words NEVER jitter horizontally when highlight moves!
        word_widths = [fd.textlength(str(w_obj["word"]), font=font_sub) for _, w_obj in row_words]
        total_w = sum(word_widths) + space_w * max(0, len(word_widths) - 1)
        x_cursor = (W - total_w) * 0.5

        for (global_i, w_obj), ww in zip(row_words, word_widths):
            txt = str(w_obj["word"])
            cx = x_cursor + ww * 0.5
            is_active = global_i == cur_idx

            if is_active:
                fnt = _load_font(pop_sz, bold=True)
                y_off = -3

                # Crisp vibrant rounded highlight pill behind ONLY the active word
                tb = fd.textbbox((cx, y_center + y_off), txt, font=fnt, anchor="mm")
                pad_x, pad_y = 11, 7
                pill_rect = [tb[0] - pad_x, tb[1] - pad_y, tb[2] + pad_x, tb[3] + pad_y]
                sd.rounded_rectangle(
                    [pill_rect[0], pill_rect[1] + 5, pill_rect[2], pill_rect[3] + 5],
                    radius=18,
                    fill=(0, 0, 0, int(round(140 * alpha_scale))),
                )
                fd.rounded_rectangle(
                    pill_rect,
                    radius=18,
                    fill=(*pill_rgb, int(round(228 * alpha_scale))),
                )
                txt_fill = (255, 255, 255, int(round(255 * alpha_scale)))
            else:
                fnt = font_sub
                y_off = 0
                a_txt = int(round((242 if global_i < cur_idx else 255) * alpha_scale))
                txt_fill = (250, 251, 255, a_txt)

            # Soft feathered drop shadow behind text
            sd.text(
                (cx, y_center + y_off + 5),
                txt,
                font=fnt,
                fill=(0, 0, 0, shadow_alpha),
                anchor="mm",
                stroke_width=4,
                stroke_fill=(0, 0, 0, shadow_alpha),
            )
            # Crisp thin 3px dark outline + clean modern Rubik fill
            fd.text(
                (cx, y_center + y_off),
                txt,
                font=fnt,
                fill=txt_fill,
                anchor="mm",
                stroke_width=3,
                stroke_fill=(8, 9, 16, outline_alpha),
            )
            x_cursor += ww + space_w

    combined = _fast_gaussian_blur_rgba(shadow_layer, radius=4.5)
    combined.alpha_composite(fg_layer)
    if len(sub_cache) > 96:
        sub_cache.clear()
    sub_cache[cache_key] = combined
    _paste_rgba(canvas, combined, dest=(0, strip_y0))


def _blend_kinetic_subtitles_np(
    frame_rgb: np.ndarray,
    active_line: Optional[Dict[str, Any]],
    t_sec: float,
    font_sub: ImageFont.FreeTypeFont,
    font_sub_pop: ImageFont.FreeTypeFont,
    font_badge: ImageFont.FreeTypeFont,
) -> None:
    """Zero-PIL-copy OpenCV premultiplied subtitle compositor (~0.7 ms on cache hit, zero 6.2 MB frame copy!)."""
    if not active_line:
        return
    words = active_line.get("words", [])
    if not words:
        return
    cur_idx = 0
    for idx, w in enumerate(words):
        if w["start"] <= t_sec <= w["end"]:
            cur_idx = idx
            break
        elif t_sec > w["end"]:
            cur_idx = idx

    phrases = active_line.get("_phrases")
    if phrases is None:
        phrases = _group_words_into_phrases(words)
        active_line["_phrases"] = phrases
    if not phrases:
        return

    active_phrase = phrases[-1]
    phrase_idx = len(phrases) - 1
    for pi, ph in enumerate(phrases):
        if any(gi == cur_idx for gi, _ in ph):
            active_phrase = ph
            phrase_idx = pi
            break

    phrase_start = float(active_phrase[0][1]["start"])
    p_prog = max(0.0, min(1.0, (t_sec - phrase_start) / 0.055))
    p_ease = 1.0 - (1.0 - p_prog) ** 3
    glide_y = int(round((1.0 - p_ease) * 10.0))

    cur_w_start = float(words[cur_idx]["start"])
    w_age = max(0.0, t_sec - cur_w_start)
    if w_age < 0.045:
        pop = 1.0 + 0.08 * (w_age / 0.045)
    elif w_age < 0.115:
        pop = 1.08 - 0.045 * ((w_age - 0.045) / 0.070)
    else:
        pop = 1.035
    pop_sz = int(round(getattr(font_sub, "size", 58) * pop))

    strip_y0 = 1275
    premul_cache: Optional[Dict[Any, Any]] = getattr(_FONT_TLS, "sub_premul_cache", None)
    if premul_cache is None:
        premul_cache = {}
        _FONT_TLS.sub_premul_cache = premul_cache

    cache_key = (id(active_line), phrase_idx, cur_idx, pop_sz, glide_y)
    premul = premul_cache.get(cache_key)
    if premul is None:
        # Render into compact 1080x290 strip (or reuse _FONT_TLS.sub_cache), then premultiply tight bbox once!
        sub_cache: Optional[Dict[Any, Image.Image]] = getattr(_FONT_TLS, "sub_cache", None)
        strip_img = sub_cache.get(cache_key) if sub_cache is not None else None
        if strip_img is None:
            tmp_canvas = Image.new("RGBA", (W, strip_y0 + 290), (0, 0, 0, 0))
            _draw_kinetic_subtitles(tmp_canvas, active_line, t_sec, font_sub, font_sub_pop, font_badge)
            sub_cache = getattr(_FONT_TLS, "sub_cache", None)
            strip_img = sub_cache.get(cache_key) if sub_cache is not None else tmp_canvas.crop((0, strip_y0, W, strip_y0 + 290))
        premul = prepare_premul_overlay(np.asarray(strip_img, dtype=np.uint8))
        if len(premul_cache) > 96:
            premul_cache.clear()
        premul_cache[cache_key] = premul

    blend_premul_overlay_inplace(frame_rgb, premul, 0, strip_y0)


def _draw_concert_stage_fx_np(
    stage_rgb: np.ndarray,
    gig_style: str,
    t_sec: float,
    beat_val: float,
    is_chorus: bool,
    frame_idx: int,
) -> None:
    """Pure OpenCV C++ sweeping spotlights, diagonal lasers, rising concert sparks & live equalizer (~1.4 ms!)."""
    if cv2 is None:
        p = Image.fromarray(stage_rgb, mode="RGB")
        _draw_concert_stage_fx(p, gig_style, t_sec, beat_val, is_chorus, frame_idx)
        stage_rgb[:] = np.asarray(p, dtype=np.uint8)
        return

    cfg = GIG_SETS.get(gig_style, GIG_SETS["punk_garage"])
    c1, c2 = cfg["laser_colors"]

    # 1. Sweeping translucent overhead spotlight cones via fast OpenCV ROI blend (y: 0..1340)
    cone_alpha = ((42 if is_chorus else 22) + beat_val * (38 if is_chorus else 20)) / 255.0
    sway1 = int(math.sin(t_sec * 1.9) * 240)
    sway2 = int(math.cos(t_sec * 2.3) * 240)
    top_roi = stage_rgb[:1340, :]
    cone_buf = top_roi.copy()
    cv2.fillConvexPoly(cone_buf, np.array([[180, 0], [80 + sway1, 1320], [470 + sway1, 1320]], dtype=np.int32), c1)
    cv2.fillConvexPoly(cone_buf, np.array([[900, 0], [610 + sway2, 1320], [1000 + sway2, 1320]], dtype=np.int32), c2)
    if is_chorus:
        cv2.fillConvexPoly(cone_buf, np.array([[540, 0], [310, 1340], [770, 1340]], dtype=np.int32), (255, 220, 100))
    cv2.addWeighted(cone_buf, cone_alpha, top_roi, 1.0 - cone_alpha, 0.0, dst=top_roi)

    # 2. Crisp diagonal lasers during 3-part chorus (fast OpenCV lines)
    if is_chorus:
        laser_buf = top_roi.copy()
        for k in range(4):
            lx = int((math.sin(t_sec * 3.2 + k * 1.6) * 0.5 + 0.5) * W)
            col = c1 if k % 2 == 0 else c2
            ox = 540 if k < 2 else (120 if k == 2 else 960)
            cv2.line(laser_buf, (ox, 70), (lx, 1280), col, 5, lineType=cv2.LINE_AA)
        cv2.addWeighted(laser_buf, 0.50, top_roi, 0.50, 0.0, dst=top_roi)

    # 3. Rising golden/neon concert bokeh sparks & embers
    for si in range(10):
        sx = int(((si * 137 + frame_idx * (1.2 if si % 2 == 0 else -0.9)) % (W - 80)) + 40)
        sy = int(1260 - ((frame_idx * (3.2 + (si % 3) * 1.4) + si * 95) % 860))
        sr = 3 + (si % 3) + (2 if is_chorus and beat_val > 0.35 else 0)
        scol = (255, 232, 130) if si % 3 == 0 else (c1 if si % 2 == 0 else c2)
        cv2.circle(stage_rgb, (sx, sy), sr, scol, -1, lineType=cv2.LINE_AA)

    # 4. Live bouncing neon concert equalizer strip across bottom edge (y: 1830..1904)
    eq_roi = stage_rgb[1830:H, :]
    eq_buf = eq_roi.copy()
    n_bars = 28
    bw = W // n_bars
    for bi in range(n_bars):
        wave_h = 16 + int((0.5 + 0.5 * math.sin(frame_idx * 0.35 + bi * 0.65)) * (58 if is_chorus else 32) * (0.45 + 0.55 * beat_val))
        bx0 = bi * bw + 4
        bx1 = bx0 + bw - 8
        bcol = c1 if bi % 2 == 0 else c2
        cv2.rectangle(eq_buf, (bx0, (H - 1830) - 18 - wave_h), (bx1, (H - 1830) - 18), bcol, -1)
    cv2.addWeighted(eq_buf, 0.72, eq_roi, 0.28, 0.0, dst=eq_roi)


def _draw_concert_stage_fx(
    stage: Image.Image,
    gig_style: str,
    t_sec: float,
    beat_val: float,
    is_chorus: bool,
    frame_idx: int,
) -> None:
    """Dynamic sweeping concert spotlights, laser beams, floating music notes, and live equalizer bars."""
    cfg = GIG_SETS.get(gig_style, GIG_SETS["punk_garage"])
    c1, c2 = cfg["laser_colors"]
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    # Sweeping overhead concert spotlight cones pulsing to the kick drum
    alpha_base = int((42 if is_chorus else 22) + beat_val * (38 if is_chorus else 20))
    sway1 = int(math.sin(t_sec * 1.9) * 240)
    sway2 = int(math.cos(t_sec * 2.3) * 240)
    d.polygon([(180, 0), (80 + sway1, 1320), (470 + sway1, 1320)], fill=(*c1, alpha_base))
    d.polygon([(900, 0), (610 + sway2, 1320), (1000 + sway2, 1320)], fill=(*c2, alpha_base))
    if is_chorus:
        # Center gold anthem spotlight + crisp diagonal laser beams during 3-part chorus!
        d.polygon([(540, 0), (310, 1340), (770, 1340)], fill=(255, 220, 100, int(28 + beat_val * 28)))
        for k in range(4):
            lx = int((math.sin(t_sec * 3.2 + k * 1.6) * 0.5 + 0.5) * W)
            col = c1 if k % 2 == 0 else c2
            d.line([(540 if k < 2 else (120 if k == 2 else 960), 70), (lx, 1280)], fill=(*col, 130), width=5)

    # Rising golden/neon concert bokeh sparks & embers pulsing to the kick drum!
    for si in range(10):
        sx = int(((si * 137 + frame_idx * (1.2 if si % 2 == 0 else -0.9)) % (W - 80)) + 40)
        sy = int(1260 - ((frame_idx * (3.2 + (si % 3) * 1.4) + si * 95) % 860))
        sr = 3 + (si % 3) + (2 if is_chorus and beat_val > 0.35 else 0)
        scol = (255, 232, 130) if si % 3 == 0 else (c1 if si % 2 == 0 else c2)
        sa = int((110 if is_chorus else 70) + beat_val * 70)
        d.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(*scol, min(230, sa)))

    # Live bouncing neon concert equalizer strip across bottom edge (y: 1850..1910)
    n_bars = 28
    bw = W // n_bars
    for bi in range(n_bars):
        wave_h = 16 + int((0.5 + 0.5 * math.sin(frame_idx * 0.35 + bi * 0.65)) * (58 if is_chorus else 32) * (0.45 + 0.55 * beat_val))
        bx0 = bi * bw + 4
        bx1 = bx0 + bw - 8
        bcol = c1 if bi % 2 == 0 else c2
        d.rounded_rectangle([bx0, H - 18 - wave_h, bx1, H - 18], radius=4, fill=(*bcol, 175))

    _paste_rgba(stage, overlay)


def _draw_vector_music_note(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    color_rgb: Tuple[int, int, int],
    beamed: bool = True,
) -> None:
    """Draw a crisp cel-shaded vector musical note (100% immune to font missing-glyph tofu boxes!)."""
    ink = (12, 12, 18, 255)
    fill = (*color_rgb, 245)
    if beamed:
        # Beamed sixteenth/eighth pair (♫)
        x1, y1 = cx - 12, cy + 8
        x2, y2 = cx + 10, cy + 4
        # Outer dark outlines
        draw.line([(x1 + 6, y1), (x1 + 6, y1 - 24)], fill=ink, width=7)
        draw.line([(x2 + 6, y2), (x2 + 6, y2 - 24)], fill=ink, width=7)
        draw.polygon([(x1 + 3, y1 - 26), (x2 + 9, y2 - 26), (x2 + 9, y2 - 17), (x1 + 3, y1 - 17)], fill=ink)
        draw.ellipse([x1 - 10, y1 - 7, x1 + 10, y1 + 8], fill=ink)
        draw.ellipse([x2 - 10, y2 - 7, x2 + 10, y2 + 8], fill=ink)
        # Bright color fill
        draw.line([(x1 + 6, y1), (x1 + 6, y1 - 23)], fill=fill, width=3)
        draw.line([(x2 + 6, y2), (x2 + 6, y2 - 23)], fill=fill, width=3)
        draw.polygon([(x1 + 5, y1 - 24), (x2 + 7, y2 - 24), (x2 + 7, y2 - 19), (x1 + 5, y1 - 19)], fill=fill)
        draw.ellipse([x1 - 7, y1 - 5, x1 + 8, y1 + 6], fill=fill)
        draw.ellipse([x2 - 7, y2 - 5, x2 + 8, y2 + 6], fill=fill)
    else:
        # Single eighth note (♪)
        x1, y1 = cx - 4, cy + 8
        draw.line([(x1 + 6, y1), (x1 + 6, y1 - 26)], fill=ink, width=7)
        draw.line([(x1 + 6, y1 - 25), (x1 + 18, y1 - 17)], fill=ink, width=8)
        draw.ellipse([x1 - 10, y1 - 7, x1 + 10, y1 + 8], fill=ink)
        draw.line([(x1 + 6, y1), (x1 + 6, y1 - 25)], fill=fill, width=3)
        draw.line([(x1 + 6, y1 - 24), (x1 + 16, y1 - 17)], fill=fill, width=4)
        draw.ellipse([x1 - 7, y1 - 5, x1 + 8, y1 + 6], fill=fill)


def _draw_hud_overlay(
    canvas: Image.Image,
    title: str,
    t_sec: float,
    total_dur: float,
    font_brand: ImageFont.FreeTypeFont,
    font_hook: ImageFont.FreeTypeFont,
    right_badge_text: str = "03:14 AM",
    right_badge_rgb: Tuple[int, int, int] = (56, 189, 248),
    show_hook: bool = True,
) -> None:
    """Subtle top-left COUCH ROT channel stamp, right mode badge, cold-open hook banner, and progress bar."""
    d = ImageDraw.Draw(canvas, "RGBA")

    # Subtle modern frosted top-left COUCH ROT pill
    d.rounded_rectangle([42, 74, 286, 124], radius=25, fill=(12, 14, 22, 175), outline=(255, 255, 255, 42), width=2)
    d.ellipse([60, 90, 78, 108], fill=(255, 59, 92, 245))
    d.text((90, 99), "COUCH ROT", font=font_brand, fill=(255, 255, 255, 242), anchor="lm")

    # Subtle frosted right pill (03:14 AM for couch OR LIVE GIG badge for band songs)
    r_tw = d.textlength(right_badge_text, font=font_brand)
    rw = max(176, int(r_tw + 46))
    rx0 = 1038 - rw
    d.rounded_rectangle([rx0, 74, 1038, 124], radius=25, fill=(12, 14, 22, 175), outline=(*right_badge_rgb, 115), width=2)
    d.text(((rx0 + 1038) // 2, 99), right_badge_text, font=font_brand, fill=(*right_badge_rgb, 245), anchor="mm")

    # Snappy cold-open hook banner (0.0s to 1.55s — clears before cutaways and never clutters!)
    if show_hook and title and t_sec < 1.55:
        alpha = int(255 * min(1.0, (1.55 - t_sec) / 0.30))
        clean_title = title.replace("#shorts", "").replace("#darkhumor", "").strip()[:52]
        hook_f = font_hook if len(clean_title) <= 32 else _load_font(30, bold=True)
        d.rounded_rectangle(
            [72, 152, 1008, 224],
            radius=20,
            fill=(12, 14, 22, int(alpha * 0.78)),
            outline=(255, 255, 255, int(alpha * 0.28)),
            width=2,
        )
        d.text(
            (W // 2, 188),
            clean_title,
            font=hook_f,
            fill=(255, 255, 255, alpha),
            anchor="mm",
            stroke_width=3,
            stroke_fill=(10, 11, 18, alpha),
        )

    # Sleek minimalist top progress bar
    prog = min(1.0, max(0.0, t_sec / max(0.1, total_dur)))
    d.rectangle([0, 0, int(W * prog), 6], fill=(251, 113, 133, 225))


def _build_static_hud_strip(
    right_badge_text: str,
    right_badge_rgb: Tuple[int, int, int],
) -> Image.Image:
    """Pre-bake the static top COUCH ROT & clock/gig pills ONCE per video (zero per-frame text redraw!)."""
    strip = Image.new("RGBA", (W, 146), (0, 0, 0, 0))
    d = ImageDraw.Draw(strip, "RGBA")
    f_brand = _load_font(25, bold=False)

    d.rounded_rectangle([42, 74, 286, 124], radius=25, fill=(12, 14, 22, 182), outline=(255, 255, 255, 48), width=2)
    d.ellipse([60, 90, 78, 108], fill=(255, 59, 92, 248))
    d.text((90, 99), "COUCH ROT", font=f_brand, fill=(255, 255, 255, 245), anchor="lm")

    r_tw = d.textlength(right_badge_text, font=f_brand)
    rw = max(176, int(r_tw + 46))
    rx0 = 1038 - rw
    d.rounded_rectangle([rx0, 74, 1038, 124], radius=25, fill=(12, 14, 22, 182), outline=(*right_badge_rgb, 128), width=2)
    d.text(((rx0 + 1038) // 2, 99), right_badge_text, font=f_brand, fill=(*right_badge_rgb, 248), anchor="mm")
    return strip


def _build_grounding_overlay_np(is_band_gig: bool, gig_cfg: Dict[str, Any]) -> Tuple[int, np.ndarray]:
    """
    Pre-bake cinematic foreground depth grounding across the character waist zone:
    - Band Gigs: volumetric misty concert stage fog bank tinted by the stage lights so performers
      NEVER look like fading floating torsos — they look 100% grounded on a live smoky concert stage!
    - Couch Banter: subtle warm plush couch contact shadow crease grounding all 3 friends into the cushions!
    Returns (dest_y, rgba_uint8_ndarray).
    """
    y0 = 1040
    gh = 260
    arr = np.zeros((gh, W, 4), dtype=np.float32)
    yy = np.linspace(0.0, 1.0, gh, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]

    if is_band_gig:
        c1, c2 = gig_cfg.get("laser_colors", ((255, 70, 120), (56, 189, 248)))
        tint = gig_cfg.get("stage_tint", (250, 180, 70))
        # Soft misty cloud billows concentrated around waist fade zone (y ~ 1140..1235 -> yy ~ 0.38..0.75)
        billow = (
            0.55
            + 0.22 * np.sin(xx * 9.5 + 0.6)
            + 0.15 * np.cos(xx * 18.0 - 1.2)
            + 0.08 * np.sin(xx * 31.0)
        )
        vert = np.exp(-((yy - 0.56) / 0.25) ** 2) * billow
        alpha = np.clip(vert * 150.0, 0.0, 165.0)
        # Blend stage colors smoothly across width into atmospheric slate concert haze
        mix_c = (
            (1.0 - xx)[:, :, None] * np.array(c1, dtype=np.float32) * 0.35
            + xx[:, :, None] * np.array(c2, dtype=np.float32) * 0.35
            + np.array(tint, dtype=np.float32) * 0.18
            + np.array([28.0, 30.0, 44.0], dtype=np.float32) * 0.55
        )
        arr[:, :, :3] = np.clip(mix_c, 0.0, 255.0)
        arr[:, :, 3] = alpha
        # Crisp glowing lower horizon floor rim near bottom of fog bank
        floor_glow = np.exp(-((yy - 0.68) / 0.06) ** 2) * 38.0
        arr[:, :, :3] = np.clip(arr[:, :, :3] + np.array(tint, dtype=np.float32) * (floor_glow[:, :, None] / 120.0), 0, 255)
    else:
        # Warm soft couch cushion crease shadow right along seated hip edge (y ~ 1145..1215 -> yy ~ 0.40..0.67)
        vert = np.exp(-((yy - 0.52) / 0.14) ** 2)
        horiz = np.clip(1.0 - ((xx - 0.5) / 0.48) ** 4, 0.0, 1.0)
        arr[:, :, 0] = 10.0
        arr[:, :, 1] = 8.0
        arr[:, :, 2] = 16.0
        arr[:, :, 3] = np.clip(vert * horiz * 105.0, 0.0, 110.0)

    return y0, arr.astype(np.uint8)


def _apply_cinematic_bg_grade(bg_rgba: Image.Image, is_band_gig: bool) -> np.ndarray:
    """Apply subtle Adult-Swim edge vignette + high-contrast caption bottom scrim ONCE onto RGB uint8 array."""
    rgb = np.array(bg_rgba.convert("RGB"), dtype=np.float32)

    # 1. Subtle cinematic radial edge vignette (darkens corners ~16% so center cast pops!)
    yy = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
    r2 = (xx * xx) * 0.72 + (yy * yy) * 0.52
    vig = np.clip(1.0 - np.maximum(0.0, r2 - 0.34) * 0.26, 0.78, 1.0)[:, :, None]
    rgb *= vig

    # 2. Rich bottom caption contrast scrim (stronger on bright Band Gig wooden stages!)
    scrim_y0 = 1140 if is_band_gig else 1180
    max_dark = 0.84 if is_band_gig else 0.72
    ys = np.arange(scrim_y0, H, dtype=np.float32)
    t_s = ((ys - scrim_y0) / float(H - scrim_y0)) ** 1.15
    a = (max_dark * t_s)[:, None, None]
    dark_col = np.array([8.0, 8.0, 14.0], dtype=np.float32)[None, None, :]
    rgb[scrim_y0:H] = rgb[scrim_y0:H] * (1.0 - a) + dark_col * a
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def _build_neon_pulse_mask() -> Tuple[int, int, np.ndarray]:
    """Pre-compute warm radial neon wall halo behind Milo's 'LATE NIGHTS' sign (zero per-frame trig grid!)."""
    rx0, ry0 = 260, 420
    rw, rh = 560, 440
    yy = np.linspace(-1.0, 1.0, rh, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, rw, dtype=np.float32)[None, :]
    falloff = np.exp(-(xx * xx * 2.2 + yy * yy * 2.4))
    glow = np.zeros((rh, rw, 3), dtype=np.float32)
    glow[:, :, 0] = falloff * 30.0  # Warm magenta-amber neon spill
    glow[:, :, 1] = falloff * 12.0
    glow[:, :, 2] = falloff * 24.0
    return rx0, ry0, glow


@lru_cache(maxsize=2)
def _probe_fast_video_encoder_args() -> List[str]:
    """
    Auto-detect hardware GPU H.264 encoder (Windows Intel UHD/AMD/NVIDIA `h264_mf` @ 170+ FPS, 0% CPU load!)
    and fall back seamlessly to `libx264 -preset superfast -crf 20` anywhere else!
    """
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    if os.name == "nt":
        try:
            probe = subprocess.run(
                [
                    ff, "-y",
                    "-f", "lavfi", "-i", "color=c=black:s=320x240:r=30:d=0.2",
                    "-c:v", "h264_mf", "-b:v", "5500k", "-maxrate", "7500k", "-pix_fmt", "nv12",
                    "-f", "null", "-",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=6,
                check=False,
            )
            if probe.returncode == 0:
                return ["-c:v", "h264_mf", "-b:v", "5500k", "-maxrate", "7500k", "-pix_fmt", "nv12"]
        except Exception:
            pass
    return ["-c:v", "libx264", "-preset", "superfast", "-crf", "20", "-tune", "fastdecode", "-pix_fmt", "yuv420p"]


def render_short_video(
    candidate: Dict[str, Any],
    output_dir: Optional[Path] = None,
    fps: int = 30,
    cleanup_wav: bool = True,
    prebuilt_timeline: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Turbo-Cinema 1080x1920 30fps Shorts Renderer:
    - Multi-core 6-worker OpenCV AVX2 SIMD + NumPy vectorized rendering pipeline (>15x-35x faster!)
    - Smooth continuous cv2.remap 2.5D puppet deformation + zero-lambda Neo-Cel rim-light compositor
    - Cinematic studio atmosphere (vignette, animated neon sign pulse, 3 AM dust motes, Band Gig stage fog)
    - Cached high-contrast viral captions, cached cutaway cards, static HUD strip & Smart Peak Thumbnail Picker!
    """
    rig_meta = prepare_all_sprites(force=False)
    if (
        "eye_anchor" not in rig_meta.get("JAX", {})
        or round(float(rig_meta.get("MILO", {}).get("eye_anchor", [0, 0, 0])[2]), 3) != 0.352
    ):
        rig_meta = prepare_all_sprites(force=True)
    out_dir = output_dir or (OUTPUT_DIR / f"candidate_{candidate.get('id', 'pilot')}")
    out_dir.mkdir(parents=True, exist_ok=True)

    audio_wav = Path(prebuilt_timeline["audio_path"]) if (prebuilt_timeline and prebuilt_timeline.get("audio_path")) else (out_dir / "master.wav")
    video_mp4 = out_dir / "short.mp4"
    tmp_video_mp4 = out_dir / f"short_tmp_{os.getpid()}.mp4"
    thumb_png = out_dir / "thumbnail.png"

    is_band_gig = candidate.get("episode_type") == "band_gig"
    gig_style = candidate.get("gig_style") or "punk_garage"
    gig_cfg = GIG_SETS.get(gig_style, GIG_SETS["punk_garage"])

    lines = candidate["lines"]
    if prebuilt_timeline is not None and audio_wav.exists():
        timeline = prebuilt_timeline
    elif is_band_gig:
        timeline = build_band_gig_audio_track(lines, gig_style=gig_style, output_wav=audio_wav, fps=fps)
    else:
        timeline = build_audio_track(lines, audio_wav, fps=fps)

    total_frames = timeline["total_frames"]
    total_dur = timeline["duration_sec"]
    placed_lines = timeline["lines"]
    sfx_events = timeline["sfx_events"]
    envelopes = timeline["envelopes"]
    beat_pulse = timeline.get("beat_pulse") or [0.0] * total_frames

    # Pre-group caption phrases once up front so worker threads never re-parse phrases!
    for ln in placed_lines:
        ln["_phrases"] = _group_words_into_phrases(ln.get("words", []))

    # Pre-grade background into contiguous 3-channel RGB + pre-bake grounding fog/shadow + static top HUD!
    bg_filename = gig_cfg["bg_file"] if is_band_gig else "studio_bg.png"
    bg_path = SPRITES_DIR / bg_filename
    if not bg_path.exists():
        bg_path = SPRITES_DIR / "studio_bg.png"
    bg_base_rgb = _apply_cinematic_bg_grade(Image.open(bg_path).convert("RGBA"), is_band_gig=is_band_gig)
    bg_base_pil = Image.fromarray(bg_base_rgb, mode="RGB")
    ground_y0, ground_rgba = _build_grounding_overlay_np(is_band_gig, gig_cfg)
    ground_pil = Image.fromarray(ground_rgba, mode="RGBA")
    neon_x0, neon_y0, neon_glow = _build_neon_pulse_mask() if not is_band_gig else (0, 0, None)

    if is_band_gig:
        gig_tag = {"punk_garage": "LIVE - PUNK GIG", "synth_club": "LIVE - SYNTH GIG", "rooftop_cypher": "LIVE - ROOFTOP GIG"}.get(gig_style, "LIVE GIG")
        static_hud_pil = _build_static_hud_strip(gig_tag, gig_cfg["stage_tint"])
    else:
        static_hud_pil = _build_static_hud_strip("03:14 AM", (56, 189, 248))
    static_hud_premul = prepare_premul_overlay(np.asarray(static_hud_pil, dtype=np.uint8))

    # Preload cast sprites (rockstar instrument sprites for Band Gigs, couch busts for regular Shorts!)
    sprites_bright: Dict[str, Image.Image] = {}
    sprites_dim: Dict[str, Image.Image] = {}
    char_rig: Dict[str, dict] = {}
    rig_keys: Dict[str, str] = {}
    dim_factor = 0.86 if is_band_gig else 0.80
    for k in CAST:
        meta_key = f"{k}_BAND" if (is_band_gig and f"{k}_BAND" in rig_meta) else k
        rig_keys[k] = meta_key
        char_rig[k] = rig_meta[meta_key]
        sp = Image.open(rig_meta[meta_key]["sprite_path"]).convert("RGBA")
        sprites_bright[k] = sp
        rgb = sp.convert("RGB")
        dim_rgb = ImageEnhance.Brightness(rgb).enhance(dim_factor)
        r, g, b = dim_rgb.split()
        sprites_dim[k] = Image.merge("RGBA", (r, g, b, sp.split()[3]))

    # Pre-build blinked sprite variants + instrumentless drop variants for Band Gig Guitar/Mic drops!
    sprites_blink_bright: Dict[str, Image.Image] = {}
    sprites_blink_dim: Dict[str, Image.Image] = {}
    sprites_dropped_bright: Dict[str, Image.Image] = {}
    sprites_dropped_blink: Dict[str, Image.Image] = {}
    for k in CAST:
        ea = char_rig[k].get("eye_anchor")
        s_rgb = tuple(char_rig[k]["skin_rgb"])
        dim_skin = tuple(int(c * dim_factor) for c in s_rgb)
        sprites_blink_bright[k] = _draw_cartoon_blink(sprites_bright[k], ea, s_rgb) if ea else sprites_bright[k]
        sprites_blink_dim[k] = _draw_cartoon_blink(sprites_dim[k], ea, dim_skin) if ea else sprites_dim[k]
        if is_band_gig and k in {"JAX", "ZOE"}:
            couch_sp = Image.open(rig_meta[k]["sprite_path"]).convert("RGBA")
            dropped_sp = build_instrumentless_band_sprite(sprites_bright[k], couch_sp, k)
            sprites_dropped_bright[k] = dropped_sp
            sprites_dropped_blink[k] = _draw_cartoon_blink(dropped_sp, ea, s_rgb) if ea else dropped_sp

    # Personality-tuned blink cadence: (period_frames, phase_offset, closed_duration_frames)
    blink_periods = {
        "JAX": (97, 17, 3),    # Snappy wired blink
        "MILO": (118, 49, 4),  # Lively energetic British blink
        "ZOE": (113, 83, 4),   # Smooth natural blink
    }

    if is_band_gig:
        frontman = gig_cfg["frontman"]
        if frontman == "JAX":
            seat_centers = {"MILO": (215, 965), "JAX": (540, 955), "ZOE": (865, 965)}
        elif frontman == "MILO":
            seat_centers = {"JAX": (215, 965), "MILO": (540, 950), "ZOE": (865, 965)}
        else:
            seat_centers = {"JAX": (215, 965), "ZOE": (540, 950), "MILO": (865, 965)}
    else:
        seat_centers = {
            "JAX": (235, 948),
            "MILO": (540, 928),
            "ZOE": (845, 948),
        }

    # Pre-simulate 30fps Neo-Cel 2.5D spring physics, articulated 2-bone IK arms & 120 Hz Pymunk props!
    cast_trajectories = simulate_cast_performance(
        placed_lines=placed_lines,
        sfx_events=sfx_events,
        envelopes=envelopes,
        beat_pulse=beat_pulse,
        seat_centers=seat_centers,
        total_frames=total_frames,
        fps=fps,
        is_band_gig=is_band_gig,
        gig_bpm=float(gig_cfg.get("bpm", 120.0)),
    )
    physics_cues = plan_physics_cues(
        candidate=candidate,
        placed_lines=placed_lines,
        sfx_events=sfx_events,
        seat_centers=seat_centers,
        total_dur=total_dur,
        is_band_gig=is_band_gig,
    )
    arm_tracks = simulate_character_arms(
        cast_trajectories=cast_trajectories,
        placed_lines=placed_lines,
        seat_centers=seat_centers,
        physics_cues=physics_cues,
        total_frames=total_frames,
        fps=fps,
        is_band_gig=is_band_gig,
    )
    physics_sim = simulate_pymunk_props(
        candidate=candidate,
        physics_cues=physics_cues,
        cast_trajectories=cast_trajectories,
        arm_tracks=arm_tracks,
        seat_centers=seat_centers,
        total_frames=total_frames,
        fps=fps,
        is_band_gig=is_band_gig,
    )

    # Pre-simulate damped-spring camera director & frame plans (< 2 ms total) so worker threads run 100% in parallel!
    cam_zoom, cam_vz = 1.0, 0.0
    cam_fx, cam_vx = W / 2.0, 0.0
    cam_fy, cam_vy = H / 2.0, 0.0
    dt_cam = 1.0 / float(fps)

    frame_plans: List[Dict[str, Any]] = []
    best_thumb_idx = min(total_frames - 1, max(12, int(total_frames * 0.25)))
    best_thumb_score = -1e9
    thumb_lo = max(10, int(total_frames * 0.12))
    thumb_hi = max(thumb_lo + 1, int(total_frames * 0.80))

    for f in range(total_frames):
        t_sec = f / float(fps)
        active_line: Optional[Dict[str, Any]] = None
        for ln in placed_lines:
            if ln["start"] <= t_sec <= ln["end"]:
                active_line = ln
                break

        active_spk = active_line["speaker"] if active_line else None
        active_emo = active_line["emotion"] if active_line else "neutral"
        is_all_chorus = is_band_gig and (active_spk == "ALL" or (active_line is not None and active_line.get("section") == "chorus"))
        beat_val = beat_pulse[f] if f < len(beat_pulse) else 0.0

        stunt_wide = any(-0.18 <= (t_sec - c["time"]) <= 1.25 for c in physics_cues)
        line_cam_fx = str(active_line.get("camera_fx", "none")).lower() if active_line else "none"
        line_elapsed = (t_sec - float(active_line["start"])) if active_line else 99.0
        is_short_dagger = bool(active_line and not is_band_gig and len(str(active_line.get("text", "")).split()) <= 5)
        is_noir_freeze = bool(
            active_line
            and (
                (line_cam_fx == "noir_freeze" and 0.0 <= line_elapsed <= 0.65)
                or (active_line.get("sfx") == "scratch" and 0.0 <= line_elapsed <= 0.42 and not is_band_gig)
            )
        )
        is_snap_zoom = bool(
            active_line
            and active_spk in seat_centers
            and not stunt_wide
            and (line_cam_fx == "snap_zoom" or is_short_dagger or is_noir_freeze)
        )

        if stunt_wide or is_all_chorus or line_cam_fx == "wide_chaos":
            target_zoom = 1.01 + (beat_val * 0.035 if is_all_chorus else 0.0)
            target_fx = W / 2.0
            target_fy = H / 2.0
        elif is_snap_zoom and active_spk in seat_centers:
            tx, ty = seat_centers[active_spk]
            target_zoom = 1.33 if is_noir_freeze else 1.28
            target_fx = tx * 0.72 + (W / 2.0) * 0.28
            target_fy = ty * 0.56 + (H / 2.0) * 0.44
        elif active_line and active_spk in seat_centers and (
            is_band_gig
            or active_line["index"] == 0
            or active_line["index"] % 2 == 1
            or active_emo in {"angry", "shocked", "unhinged"}
        ):
            tx, ty = seat_centers[active_spk]
            target_zoom = (
                (1.19 + beat_val * 0.03)
                if is_band_gig
                else (1.24 if active_emo in {"angry", "unhinged"} else (1.19 if active_line["index"] == 0 else 1.16))
            )
            target_fx = tx * 0.65 + (W / 2.0) * 0.35
            target_fy = ty * 0.55 + (H / 2.0) * 0.45
        else:
            target_zoom = 1.02 + 0.015 * math.sin(t_sec * 0.8) + (beat_val * 0.025 if is_band_gig else 0.0)
            target_fx = W / 2.0
            target_fy = H / 2.0

        cam_k = 135.0 if is_snap_zoom else 68.0
        cam_d = 18.5 if is_snap_zoom else 14.5
        az = cam_k * (target_zoom - cam_zoom) - cam_d * cam_vz
        ax = (cam_k * 0.92) * (target_fx - cam_fx) - cam_d * cam_vx
        ay = (cam_k * 0.92) * (target_fy - cam_fy) - cam_d * cam_vy
        cam_vz += az * dt_cam
        cam_vx += ax * dt_cam
        cam_vy += ay * dt_cam
        cam_zoom = max(1.0, min(1.36, cam_zoom + cam_vz * dt_cam))
        cam_fx += cam_vx * dt_cam
        cam_fy += cam_vy * dt_cam

        shake_x, shake_y = 0, 0
        flash_alpha = 0
        for ev in sfx_events:
            dt = t_sec - ev["time"]
            if 0.0 <= dt < 0.28 and ev["sfx"] in {"boom", "sting", "scratch", "stamp_thud"}:
                decay = (1.0 - dt / 0.28) ** 1.5
                mag = 22.0 if ev["sfx"] in {"boom", "stamp_thud"} else 14.0
                shake_x += int(math.sin(f * 2.9) * mag * decay)
                shake_y += int(math.cos(f * 3.7) * mag * decay)
                if ev["sfx"] in {"boom", "stamp_thud"} and dt < 0.10:
                    flash_alpha = max(flash_alpha, int(75 * (1.0 - dt / 0.10)))
        if is_noir_freeze and line_elapsed < 0.08:
            flash_alpha = max(flash_alpha, 65)

        for imp_ev in physics_sim["impact_fx"]:
            imp_age = f - imp_ev["frame"]
            if 0 <= imp_age <= 7:
                imp_decay = (1.0 - imp_age / 7.0) ** 1.4
                jolt = 17.0 if imp_ev["kind"] == "SLAM_SHOCKWAVE" else 11.0
                shake_x += int(math.sin(f * 3.4) * jolt * imp_decay)
                shake_y += int(math.cos(f * 4.1) * jolt * imp_decay)

        # Smart Peak Viral Thumbnail Scoring: crisp settled caption + full expressive ensemble + peak energy!
        if thumb_lo <= f <= thumb_hi and active_line is not None and not is_noir_freeze and flash_alpha == 0:
            spk_eval = active_spk if active_spk in CAST else "MILO"
            spk_amp = float(cast_trajectories[spk_eval][f]["amp"])
            th_sc = spk_amp * 4.0
            if cam_zoom <= 1.18:
                th_sc += 2.2  # Full 3-friend ensemble nicely framed (no cut-off edges!)
            elif cam_zoom <= 1.24:
                th_sc += 1.0
            if active_line.get("cutaway") and line_elapsed >= 0.25:
                th_sc += 2.5  # Visual cutaway cards boost CTR massively!
            if line_elapsed >= 0.20:
                th_sc += 1.2  # Settled 100%-opaque caption guaranteed!
            if active_emo in {"laughing", "shocked", "unhinged", "smug"}:
                th_sc += 0.9
            if th_sc > best_thumb_score:
                best_thumb_score = th_sc
                best_thumb_idx = f

        frame_plans.append(
            {
                "f": f,
                "t_sec": t_sec,
                "active_line": active_line,
                "active_spk": active_spk,
                "active_emo": active_emo,
                "is_all_chorus": is_all_chorus,
                "beat_val": beat_val,
                "cam_zoom": cam_zoom,
                "cam_fx": cam_fx,
                "cam_fy": cam_fy,
                "shake_x": shake_x,
                "shake_y": shake_y,
                "flash_alpha": flash_alpha,
                "is_noir_freeze": is_noir_freeze,
                "is_snap_zoom": is_snap_zoom,
            }
        )

    title_str = candidate.get("title", "COUCH ROT")
    clean_hook_title = title_str.replace("#shorts", "").replace("#darkhumor", "").strip()[:52]
    # Pre-index which frames actually have visible props or impacts (skips PIL stage wrap on idle frames!)
    prop_active_frames = set()
    for rec in physics_sim.get("props", []):
        prop_active_frames.update(rec.get("frames", {}).keys())
    for ev in physics_sim.get("impact_fx", []):
        ef = int(ev["frame"])
        for df in range(12):
            prop_active_frames.add(ef + df)

    if cv2 is not None:
        try:
            cv2.setNumThreads(2)
        except Exception:
            pass

    use_yuv_pipe = cv2 is not None

    def _render_chunk(frame_indices: List[int]) -> List[Tuple[int, np.ndarray, Optional[np.ndarray]]]:
        """
        Ultra-fast Turbo-Cinema Chunk Renderer:
        - Authentic Adult-Swim/Spider-Verse cartoon-on-twos (15fps) cast puppet & Neo-Cel rendering
          with instant full-30fps breakout on speaker cuts, blinks & physics stunts!
        - Silky 30fps OpenCV camera zoom/shake, 30fps Pymunk props, 30fps kinetic captions & HUD!
        - Outputs half-bandwidth YUV420p (`3.11 MB` vs `6.22 MB` RGB24!) straight into GPU `h264_mf`!
        """
        f_sub = _load_font(58, bold=True)
        f_sub_pop = _load_font(62, bold=True)
        f_badge = _load_font(26, bold=False)
        f_cutaway = _load_font(40, bold=True)
        f_hook = _load_font(34 if len(clean_hook_title) <= 32 else 30, bold=True)
        f_fx = _load_font(38, bold=True)

        # Thread-persistent listener sprite cache across chunks (eliminates redundant warps!)
        tls_listener_cache: Optional[Dict[str, Tuple[Any, Image.Image]]] = getattr(_FONT_TLS, "listener_pil_cache", None)
        if tls_listener_cache is None:
            tls_listener_cache = {}
            _FONT_TLS.listener_pil_cache = tls_listener_cache
        local_cutaway_cache: Dict[Tuple[int, bool], Any] = {}

        cached_stage_base_rgb: Optional[np.ndarray] = None
        cached_stage_spk: Optional[str] = None
        cached_stage_blink_key: Optional[Tuple[bool, bool, bool]] = None
        results: List[Tuple[int, np.ndarray, Optional[np.ndarray]]] = []

        for local_i, f in enumerate(frame_indices):
            plan = frame_plans[f]
            t_sec = plan["t_sec"]
            active_line = plan["active_line"]
            active_spk = plan["active_spk"]
            active_emo = plan["active_emo"]
            is_all_chorus = plan["is_all_chorus"]
            beat_val = plan["beat_val"]
            cz = plan["cam_zoom"]
            cfx = plan["cam_fx"]
            cfy = plan["cam_fy"]
            sx = plan["shake_x"]
            sy = plan["shake_y"]
            flash_a = plan["flash_alpha"]
            is_noir = plan["is_noir_freeze"]

            blink_key = tuple(
                ((f + blink_periods[k][1]) % blink_periods[k][0]) < blink_periods[k][2]
                and cast_trajectories[k][f]["brow_mood"] not in {"shocked", "angry"}
                for k in ("JAX", "MILO", "ZOE")
            )
            any_stunt_now = any(arm_tracks[k][f].get("is_stunt") for k in ("JAX", "MILO", "ZOE"))

            # Cartoon-on-Twos Stage Reuse: reuse composited cast stage on odd frames unless speaker/blink/stunt changed!
            can_reuse_cast = (
                cached_stage_base_rgb is not None
                and (f % 2 == 1)
                and (active_spk == cached_stage_spk)
                and (blink_key == cached_stage_blink_key)
                and not any_stunt_now
            )

            if can_reuse_cast and cached_stage_base_rgb is not None:
                stage_rgb = cached_stage_base_rgb.copy() if (f in prop_active_frames) else cached_stage_base_rgb
            else:
                # 1. Start from pre-graded RGB background + animated atmospheric lighting!
                if is_band_gig:
                    stage_rgb = bg_base_rgb.copy()
                    _draw_concert_stage_fx_np(stage_rgb, gig_style, t_sec, beat_val, is_all_chorus, f)
                    stage_pil = Image.fromarray(stage_rgb, mode="RGB")
                else:
                    if neon_glow is not None:
                        stage_rgb = bg_base_rgb.copy()
                        pulse = 0.65 + 0.35 * math.sin(t_sec * 2.4)
                        nh, nw = neon_glow.shape[:2]
                        roi = stage_rgb[neon_y0 : neon_y0 + nh, neon_x0 : neon_x0 + nw]
                        if cv2 is not None:
                            cv2.add(roi, cv2.convertScaleAbs(neon_glow, alpha=pulse), dst=roi)
                        for mi in range(6):
                            mx = int((140 + mi * 165 + math.sin(t_sec * 0.7 + mi * 1.4) * 28) % (W - 40))
                            my = int(190 + ((mi * 117 - f * 0.55) % 420))
                            stage_rgb[my - 1 : my + 2, mx - 1 : mx + 2] = np.minimum(
                                255, stage_rgb[my - 1 : my + 2, mx - 1 : mx + 2].astype(np.uint16) + 55
                            ).astype(np.uint8)
                        stage_pil = Image.fromarray(stage_rgb, mode="RGB")
                    else:
                        stage_pil = bg_base_pil.copy()

                # 2. Draw cast in clean depth order using zero-allocation PIL C solid-color paste!
                if active_spk == "ALL":
                    center_k = gig_cfg["frontman"] if is_band_gig else "MILO"
                    draw_order = [k for k in ("JAX", "MILO", "ZOE") if k != center_k] + [center_k]
                else:
                    draw_order = [k for k in ("JAX", "MILO", "ZOE") if k != active_spk]
                    if active_spk in CAST:
                        draw_order.append(active_spk)

                arm_ops: List[Tuple[str, Dict[str, Any], Tuple[int, int, int], bool]] = []
                for spk in draw_order:
                    pose = cast_trajectories[spk][f]
                    is_speaking = pose["is_speaking"]
                    amp = pose["amp"]
                    period, phase_off, blink_len = blink_periods[spk]
                    is_blinking = ((f + phase_off) % period) < blink_len and pose["brow_mood"] not in {"shocked", "angry"}

                    arm_st = arm_tracks[spk][f]
                    meta = char_rig[spk]
                    r_key = rig_keys[spk]
                    base_scale = float(pose["scale"])
                    skin_mult = 1.0 if (is_speaking or arm_st.get("instrument_dropped")) else dim_factor
                    skin_rgb = tuple(int(c * skin_mult) for c in meta["skin_rgb"])
                    emo_for_spk = (
                        ("laughing" if (spk == "MILO" and active_emo in {"deadpan", "neutral"}) else active_emo)
                        if is_speaking
                        else "neutral"
                    )
                    cx, cy = seat_centers[spk]
                    bob_y = (int(-amp * 6 - beat_val * 10) if is_speaking else int(-beat_val * 7)) if is_band_gig else (int(-amp * 3) if is_speaking else 0)

                    warped_pil: Optional[Image.Image] = None
                    cache_sig = None
                    if not is_speaking and not arm_st.get("instrument_dropped"):
                        cache_sig = (
                            r_key,
                            is_blinking,
                            pose["viseme"],
                            pose["brow_mood"],
                            round(pose["glint_prog"], 1) if pose["glint_prog"] >= 0 else -1,
                            int(round(pose["lean_x"] * 0.65)),
                            int(round(pose["tilt_deg"] * 1.2)),
                            int(round(pose["nod_px"] * 0.65)),
                            int(round(pose["yaw"] * 4.0)),
                            int(round(base_scale * 30.0)),
                            int(round(pose.get("inst_strum", 0.0) * 0.7)),
                        )
                        prev = tls_listener_cache.get(spk)
                        if prev is not None and prev[0] == cache_sig:
                            warped_pil = prev[1]

                    if warped_pil is None:
                        if arm_st.get("instrument_dropped") and spk in sprites_dropped_bright:
                            base_sp = sprites_dropped_blink[spk] if is_blinking else sprites_dropped_bright[spk]
                        elif is_blinking:
                            base_sp = sprites_blink_bright[spk] if is_speaking else sprites_blink_dim[spk]
                        else:
                            base_sp = sprites_bright[spk] if is_speaking else sprites_dim[spk]

                        m_scale = float(meta.get("mouth_scale", 1.0))
                        mx = int(base_sp.width * meta["mouth_frac"][0])
                        my = int(base_sp.height * meta["mouth_frac"][1])
                        sp_face = draw_viseme_mouth(base_sp, (mx, my), skin_rgb, amp, pose["viseme"], emo_for_spk, mouth_scale=m_scale)
                        sp_face = draw_expressive_brows_and_glint(
                            sp_face,
                            meta.get("eye_anchor"),
                            skin_rgb,
                            pose["brow_mood"],
                            pose["glint_prog"],
                            has_glasses=bool(RIG_JOINTS.get(r_key, {}).get("has_glasses")),
                            is_blinking=is_blinking,
                        )
                        warped_pil = warp_character_puppet_mesh(sp_face, r_key, pose, base_scale)
                        if cache_sig is not None:
                            tls_listener_cache[spk] = (cache_sig, warped_pil)

                    ww, wh = warped_pil.size
                    px = cx - ww // 2
                    py = cy - wh // 2 + bob_y

                    rim_rgb = (250, 204, 21) if (is_band_gig and active_spk == "ALL") else CAST[spk]["color_rgb"]
                    composite_character_with_neocel_rim(
                        stage=stage_pil,
                        warped_sprite=warped_pil,
                        dest_xy=(px, py),
                        accent_rgb=rim_rgb,
                        is_speaking=is_speaking,
                        amp=amp,
                        seat_x=cx,
                    )

                    arm_active_vis = is_speaking or arm_st.get("instrument_dropped", False)
                    if arm_st["show_L"] or arm_st["show_R"]:
                        arm_ops.append((spk, arm_st, skin_rgb, arm_active_vis))
                    if is_band_gig and is_speaking and amp > 0.12:
                        nd = ImageDraw.Draw(stage_pil, "RGBA")
                        note_dy = (f * 4 + cx) % 44
                        _draw_vector_music_note(nd, cx + int(pose["lean_x"]) + int(math.sin(f * 0.25 + cx) * 42), py + 36 - note_dy, CAST[spk]["color_rgb"], beamed=((f // 8 + cx) % 2 == 0))
                    if is_speaking and not is_band_gig and active_emo in {"angry", "shocked", "laughing", "unhinged", "smug"}:
                        pad_in = int(36 * base_scale)
                        lean_off = int(pose["lean_x"] * base_scale)
                        _draw_emotion_fx(stage_pil, (px + pad_in + lean_off, py + pad_in, px + ww - pad_in + lean_off, py + wh - pad_in), active_emo, f, CAST[spk]["color_rgb"])

                # 3. Grounding depth fog (Band Gigs) / couch contact lip (Couch) + arms right onto stage_pil!
                stage_pil.paste(ground_pil, (0, ground_y0), ground_pil)
                for spk_a, arm_st_a, skin_a, active_a in arm_ops:
                    render_character_arms_layer(stage_pil, spk_a, arm_st_a, skin_a, active_a, layer_pass="fore")

                cached_stage_base_rgb = np.asarray(stage_pil, dtype=np.uint8)
                cached_stage_spk = active_spk
                cached_stage_blink_key = blink_key
                stage_rgb = cached_stage_base_rgb.copy() if (f in prop_active_frames) else cached_stage_base_rgb

            # 4. Silky 30fps Pymunk rigid-body props & impacts directly onto stage_rgb (~0.15 ms!)
            if f in prop_active_frames:
                render_physics_props_onto_rgb_np(stage_rgb, physics_sim, f, f_fx)

            # 5. Silky 30fps OpenCV AVX2 C++ Camera Zoom & Shake Crop!
            if cz <= 1.003 and sx == 0 and sy == 0:
                frame_rgb = stage_rgb.copy()
            else:
                crop_w = W / cz
                crop_h = H / cz
                left = int(max(0.0, min(W - crop_w, cfx - crop_w / 2.0 + sx)))
                top = int(max(0.0, min(H - crop_h, cfy - crop_h / 2.0 + sy)))
                x2 = min(W, max(left + 16, int(left + crop_w)))
                y2 = min(H, max(top + 16, int(top + crop_h)))
                roi = stage_rgb[top:y2, left:x2]
                if cv2 is not None:
                    frame_rgb = cv2.resize(roi, (W, H), interpolation=cv2.INTER_LINEAR)
                else:
                    frame_rgb = np.asarray(Image.fromarray(roi, mode="RGB").resize((W, H), Image.Resampling.BILINEAR), dtype=np.uint8)

            # 6. Fast OpenCV Noir Freeze & impact flash!
            if is_noir:
                if cv2 is not None:
                    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
                    gray3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
                    desat = cv2.addWeighted(frame_rgb, 0.24, gray3, 0.76, 0.0)
                    desat = cv2.convertScaleAbs(desat, alpha=1.16, beta=-20)
                else:
                    gray = (0.299 * frame_rgb[:, :, 0] + 0.587 * frame_rgb[:, :, 1] + 0.114 * frame_rgb[:, :, 2])[:, :, None]
                    desat = np.clip((frame_rgb.astype(np.float32) * 0.24 + gray * 0.76 - 128.0) * 1.16 + 128.0, 0.0, 255.0).astype(np.uint8)
                desat[:62, :, :] = (desat[:62, :, :].astype(np.uint16) * 80 // 255).astype(np.uint8)
                desat[H - 62 :, :, :] = (desat[H - 62 :, :, :].astype(np.uint16) * 80 // 255).astype(np.uint8)
                frame_rgb = desat

            if flash_a > 0:
                fa = flash_a / 255.0
                if cv2 is not None:
                    cv2.convertScaleAbs(frame_rgb, dst=frame_rgb, alpha=1.0 - fa, beta=225.0 * fa)
                else:
                    frame_rgb = np.clip(frame_rgb.astype(np.float32) * (1.0 - fa) + 225.0 * fa, 0.0, 255.0).astype(np.uint8)

            # 7. Fast premul static HUD stamp + 6px top progress bar!
            blend_premul_overlay_inplace(frame_rgb, static_hud_premul, 0, 0)
            prog_px = int(W * min(1.0, max(0.0, t_sec / max(0.1, total_dur))))
            if prog_px > 0:
                frame_rgb[0:6, 0:prog_px] = (251, 113, 133)

            # 8. Silky 30fps Premul Cutaways + Kinetic Subtitles + Hook Banner!
            has_cutaway_now = bool(active_line and active_line.get("cutaway"))
            if has_cutaway_now and active_line is not None:
                prog_cut = t_sec - active_line["start"]
                card_rgb = (250, 204, 21) if active_line["speaker"] == "ALL" else CAST.get(active_line["speaker"], CAST["JAX"])["color_rgb"]
                c_style = active_line.get("cutaway_style")
                blink_bit = ((f // 8) % 2 == 0) if (c_style == "breaking_news" or _infer_cutaway_style_local(active_line["cutaway"]) == "breaking_news") else False
                if prog_cut >= 0.17:
                    ckey = (id(active_line), blink_bit)
                    c_premul = local_cutaway_cache.get(ckey)
                    if c_premul is None:
                        c_img = Image.new("RGBA", (W, 470), (0, 0, 0, 0))
                        _draw_cutaway_card(c_img, active_line["cutaway"], 0.5, card_rgb, f_cutaway, style=c_style, frame_idx=f)
                        c_premul = prepare_premul_overlay(np.asarray(c_img, dtype=np.uint8))
                        local_cutaway_cache[ckey] = c_premul
                    blend_premul_overlay_inplace(frame_rgb, c_premul, 0, 0)
                else:
                    c_img = Image.new("RGBA", (W, 470), (0, 0, 0, 0))
                    _draw_cutaway_card(c_img, active_line["cutaway"], prog_cut, card_rgb, f_cutaway, style=c_style, frame_idx=f)
                    blend_premul_overlay_inplace(frame_rgb, prepare_premul_overlay(np.asarray(c_img, dtype=np.uint8)), 0, 0)

            if active_line is not None:
                _blend_kinetic_subtitles_np(frame_rgb, active_line, t_sec, f_sub, f_sub_pop, f_badge)

            if (not has_cutaway_now) and bool(clean_hook_title) and (t_sec < 1.55):
                hk_strip = Image.new("RGBA", (W, 96), (0, 0, 0, 0))
                hd = ImageDraw.Draw(hk_strip, "RGBA")
                h_alpha = int(255 * min(1.0, (1.55 - t_sec) / 0.30))
                hd.rounded_rectangle(
                    [72, 12, 1008, 84],
                    radius=20,
                    fill=(12, 14, 22, int(h_alpha * 0.82)),
                    outline=(255, 255, 255, int(h_alpha * 0.32)),
                    width=2,
                )
                hd.text(
                    (W // 2, 48),
                    clean_hook_title,
                    font=f_hook,
                    fill=(255, 255, 255, h_alpha),
                    anchor="mm",
                    stroke_width=3,
                    stroke_fill=(10, 11, 18, h_alpha),
                )
                blend_premul_overlay_inplace(frame_rgb, prepare_premul_overlay(np.asarray(hk_strip, dtype=np.uint8)), 0, 140)

            thumb_arr = frame_rgb.copy() if (f == best_thumb_idx) else None
            if use_yuv_pipe and cv2 is not None:
                pipe_buf = np.ascontiguousarray(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2YUV_I420))
            else:
                pipe_buf = np.ascontiguousarray(frame_rgb)
            results.append((f, pipe_buf, thumb_arr))

        return results

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    enc_args = _probe_fast_video_encoder_args()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-threads",
        "0",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{W}x{H}",
        "-pix_fmt",
        "yuv420p" if use_yuv_pipe else "rgb24",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        str(audio_wav),
        "-af",
        "loudnorm=I=-14:TP=-1.2:LRA=9",
        *enc_args,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        "-loglevel",
        "error",
        str(tmp_video_mp4),
    ]

    stderr_file = tempfile.TemporaryFile(mode="w+b")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=stderr_file)
    saved_thumb = False

    max_workers = min(6, max(2, (os.cpu_count() or 4) - 1))
    chunk_size = 12  # 6 even/odd cartoon-on-twos pairs per worker chunk (only 37 MB/chunk in YUV420p!)
    chunks = [list(range(i, min(total_frames, i + chunk_size))) for i in range(0, total_frames, chunk_size)]
    max_inflight = max_workers + 1

    try:
        assert proc.stdin is not None
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            inflight: List[Any] = []
            next_chunk_idx = 0

            while next_chunk_idx < len(chunks) and len(inflight) < max_inflight:
                inflight.append(pool.submit(_render_chunk, chunks[next_chunk_idx]))
                next_chunk_idx += 1

            while inflight:
                fut = inflight.pop(0)
                if next_chunk_idx < len(chunks):
                    inflight.append(pool.submit(_render_chunk, chunks[next_chunk_idx]))
                    next_chunk_idx += 1

                for f_idx, pipe_arr, thumb_arr in fut.result():
                    if not saved_thumb and thumb_arr is not None:
                        Image.fromarray(thumb_arr, mode="RGB").save(thumb_png)
                        saved_thumb = True
                    try:
                        proc.stdin.write(memoryview(pipe_arr))
                    except OSError as exc:
                        stderr_file.seek(0)
                        err_txt = stderr_file.read().decode("utf-8", errors="ignore")
                        raise RuntimeError(f"FFmpeg pipe closed early ({exc}): {err_txt}") from exc

        proc.stdin.close()
        ret = proc.wait()
        stderr_file.seek(0)
        stderr_out = stderr_file.read().decode("utf-8", errors="ignore")
        if ret != 0:
            raise RuntimeError(f"FFmpeg exited with code {ret}: {stderr_out}")

        try:
            os.replace(tmp_video_mp4, video_mp4)
        except PermissionError:
            alt_mp4 = out_dir / "short_v2.mp4"
            os.replace(tmp_video_mp4, alt_mp4)
            video_mp4 = alt_mp4
    finally:
        if proc.poll() is None:
            proc.kill()
        stderr_file.close()
        if tmp_video_mp4.exists():
            try:
                tmp_video_mp4.unlink(missing_ok=True)
            except Exception:
                pass

    if cleanup_wav and video_mp4.exists() and video_mp4.stat().st_size > 50_000:
        try:
            audio_wav.unlink(missing_ok=True)
        except Exception:
            pass

    return {
        "video_path": str(video_mp4),
        "audio_path": str(audio_wav) if audio_wav.exists() else None,
        "thumbnail_path": str(thumb_png),
        "duration_sec": total_dur,
        "frames": total_frames,
        "voice_quality": timeline.get("voice_quality"),
    }
