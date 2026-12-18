"""Expressive 2D Animated Cast 1080x1920 30fps YouTube Shorts Renderer ($0 render cost via Pillow + FFmpeg)."""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from .arm_rig import render_character_arms_layer, simulate_character_arms
from .character_animator import (
    RIG_JOINTS,
    composite_character_with_neocel_rim,
    draw_expressive_brows_and_glint,
    draw_viseme_mouth,
    simulate_cast_performance,
    warp_character_puppet_mesh,
)
from .config import ASSETS_DIR, CAST, OUTPUT_DIR, SPRITES_DIR
from .music_engine import GIG_SETS, build_band_gig_audio_track
from .physics_props import (
    build_instrumentless_band_sprite,
    plan_physics_cues,
    render_physics_props_and_impacts,
    simulate_pymunk_props,
)
from .sprite_prep import prepare_all_sprites
from .tts_engine import build_audio_track

W, H = 1080, 1920


FONTS_DIR = ASSETS_DIR / "fonts"


@lru_cache(maxsize=64)
def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    """Load modern rounded-geometric creator fonts (Rubik / Montserrat) instead of 2012 Impact."""
    if bold:
        candidates = [
            FONTS_DIR / "Rubik-ExtraBold.ttf",
            FONTS_DIR / "Montserrat-ExtraBold.ttf",
            FONTS_DIR / "Rubik-Bold.ttf",
            Path("C:/Windows/Fonts/segoeuib.ttf"),
            Path("C:/Windows/Fonts/arialbd.ttf"),
        ]
    else:
        candidates = [
            FONTS_DIR / "Rubik-Bold.ttf",
            FONTS_DIR / "Rubik-SemiBold.ttf",
            FONTS_DIR / "Montserrat-ExtraBold.ttf",
            Path("C:/Windows/Fonts/segoeui.ttf"),
            Path("C:/Windows/Fonts/arial.ttf"),
        ]
    for path in candidates:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size)
            except Exception:
                continue
    return ImageFont.load_default()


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
    d = ImageDraw.Draw(canvas)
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
        canvas.alpha_composite(rot, dest=((W - rot.width) // 2, 248 - rot.height // 2 + 85))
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
        canvas.alpha_composite(rot, dest=((W - rot.width) // 2, 248 - rot.height // 2 + 80))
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

    phrases = _group_words_into_phrases(words)
    if not phrases:
        return

    active_phrase = phrases[-1]
    for ph in phrases:
        if any(gi == cur_idx for gi, _ in ph):
            active_phrase = ph
            break

    # Smooth 85ms cubic ease-out phrase entrance (gentle 14px upward float + opacity fade)
    phrase_start = float(active_phrase[0][1]["start"])
    p_prog = max(0.0, min(1.0, (t_sec - phrase_start) / 0.085))
    p_ease = 1.0 - (1.0 - p_prog) ** 3
    glide_y = int(round((1.0 - p_ease) * 14.0))
    alpha_scale = 0.25 + 0.75 * p_ease

    # Render captions cleanly into a compact cropped strip (y: 1275..1565) for ultra-fast feathered shadow blur!
    strip_y0 = 1275
    strip_h = 290
    shadow_layer = Image.new("RGBA", (W, strip_h), (0, 0, 0, 0))
    fg_layer = Image.new("RGBA", (W, strip_h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow_layer)
    fd = ImageDraw.Draw(fg_layer)

    base_size = getattr(font_sub, "size", 58)
    space_w = fd.textlength(" ", font=font_sub) * 1.48
    rows = _split_phrase_into_rows(active_phrase, fd, font_sub, space_w, max_row_w=830.0)

    if len(rows) == 1:
        row_ys = [1418 - strip_y0 + glide_y]
    else:
        row_ys = [1378 - strip_y0 + glide_y, 1462 - strip_y0 + glide_y]

    outline_alpha = int(round(238 * alpha_scale))
    shadow_alpha = int(round(165 * alpha_scale))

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
                # Smooth 110ms damped micro-pop (1.00 -> 1.08 -> 1.035)
                w_age = max(0.0, t_sec - float(w_obj["start"]))
                if w_age < 0.045:
                    pop = 1.0 + 0.08 * (w_age / 0.045)
                elif w_age < 0.115:
                    pop = 1.08 - 0.045 * ((w_age - 0.045) / 0.070)
                else:
                    pop = 1.035
                pop_sz = int(round(base_size * pop))
                fnt = _load_font(pop_sz, bold=True)
                y_off = -3

                # Subtle translucent rounded highlight backdrop behind ONLY the active word
                tb = fd.textbbox((cx, y_center + y_off), txt, font=fnt, anchor="mm")
                pad_x, pad_y = 10, 7
                pill_rect = [tb[0] - pad_x, tb[1] - pad_y, tb[2] + pad_x, tb[3] + pad_y]
                sd.rounded_rectangle(
                    [pill_rect[0], pill_rect[1] + 5, pill_rect[2], pill_rect[3] + 5],
                    radius=18,
                    fill=(0, 0, 0, int(round(115 * alpha_scale))),
                )
                fd.rounded_rectangle(
                    pill_rect,
                    radius=18,
                    fill=(*pill_rgb, int(round(212 * alpha_scale))),
                )
                txt_fill = (255, 255, 255, int(round(255 * alpha_scale)))
            else:
                fnt = font_sub
                y_off = 0
                # Soft subtle contrast distinction: crisp white for active/upcoming, gentle warm ivory for spoken
                a_txt = int(round((232 if global_i < cur_idx else 255) * alpha_scale))
                txt_fill = (245, 247, 252, a_txt)

            # Soft feathered drop shadow behind text
            sd.text(
                (cx, y_center + y_off + 5),
                txt,
                font=fnt,
                fill=(0, 0, 0, shadow_alpha),
                anchor="mm",
                stroke_width=3,
                stroke_fill=(0, 0, 0, shadow_alpha),
            )
            # Crisp thin 3px dark outline + clean modern Rubik fill (NO clunky 9px black wall!)
            fd.text(
                (cx, y_center + y_off),
                txt,
                font=fnt,
                fill=txt_fill,
                anchor="mm",
                stroke_width=3,
                stroke_fill=(10, 11, 18, outline_alpha),
            )
            x_cursor += ww + space_w

    shadow_blurred = shadow_layer.filter(ImageFilter.GaussianBlur(radius=4.5))
    canvas.alpha_composite(shadow_blurred, dest=(0, strip_y0))
    canvas.alpha_composite(fg_layer, dest=(0, strip_y0))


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

    # Live bouncing neon concert equalizer strip across bottom edge (y: 1850..1910)
    n_bars = 28
    bw = W // n_bars
    for bi in range(n_bars):
        wave_h = 16 + int((0.5 + 0.5 * math.sin(frame_idx * 0.35 + bi * 0.65)) * (58 if is_chorus else 32) * (0.45 + 0.55 * beat_val))
        bx0 = bi * bw + 4
        bx1 = bx0 + bw - 8
        bcol = c1 if bi % 2 == 0 else c2
        d.rounded_rectangle([bx0, H - 18 - wave_h, bx1, H - 18], radius=4, fill=(*bcol, 175))

    stage.alpha_composite(overlay)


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


def render_short_video(
    candidate: Dict[str, Any],
    output_dir: Optional[Path] = None,
    fps: int = 30,
    cleanup_wav: bool = True,
    prebuilt_timeline: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Render a complete 1080x1920 30fps animated YouTube/TikTok Short MP4 + Thumbnail (-14 LUFS broadcast audio)."""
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

    # Load stage or couch background + bottom gradient scrim for crisp captions
    bg_filename = gig_cfg["bg_file"] if is_band_gig else "studio_bg.png"
    bg_path = SPRITES_DIR / bg_filename
    if not bg_path.exists():
        bg_path = SPRITES_DIR / "studio_bg.png"
    bg_base = Image.open(bg_path).convert("RGBA")
    scrim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(scrim)
    for y in range(1180, H):
        a = int(175 * ((y - 1180) / (H - 1180)) ** 1.2)
        sd.line([(0, y), (W, y)], fill=(8, 8, 14, a))
    bg_base = Image.alpha_composite(bg_base, scrim)

    # Preload cast sprites (rockstar instrument sprites for Band Gigs, couch busts for regular Shorts!)
    sprites_bright: Dict[str, Image.Image] = {}
    sprites_dim: Dict[str, Image.Image] = {}
    char_rig: Dict[str, dict] = {}
    rig_keys: Dict[str, str] = {}
    for k in CAST:
        meta_key = f"{k}_BAND" if (is_band_gig and f"{k}_BAND" in rig_meta) else k
        rig_keys[k] = meta_key
        char_rig[k] = rig_meta[meta_key]
        sp = Image.open(rig_meta[meta_key]["sprite_path"]).convert("RGBA")
        sprites_bright[k] = sp
        rgb = sp.convert("RGB")
        dim_rgb = ImageEnhance.Brightness(rgb).enhance(0.86 if is_band_gig else 0.80)
        r, g, b = dim_rgb.split()
        sprites_dim[k] = Image.merge("RGBA", (r, g, b, sp.split()[3]))

    # Pre-build blinked sprite variants + instrumentless drop variants for Band Gig Guitar/Mic drops!
    sprites_blink_bright: Dict[str, Image.Image] = {}
    sprites_blink_dim: Dict[str, Image.Image] = {}
    sprites_dropped_bright: Dict[str, Image.Image] = {}
    sprites_dropped_blink: Dict[str, Image.Image] = {}
    dim_factor = 0.86 if is_band_gig else 0.80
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
        "MILO": (139, 49, 5),  # Slow deadpan unimpressed blink
        "ZOE": (113, 83, 4),   # Smooth natural blink
    }

    # Stage positions: put the set's frontman center-stage on Band Gigs; seat grounded into cushions on Couch!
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

    # Pre-simulate 30fps Neo-Cel 2.5D spring physics, unique personalities, listener reactions & 6-viseme lip-sync!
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

    # Plan & simulate 2-bone IK articulated arms/hands + 120 Hz Pymunk 2D rigid-body slapstick props!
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

    # Fonts (modern rounded-geometric Rubik typography)
    font_sub = _load_font(58, bold=True)
    font_sub_pop = _load_font(62, bold=True)
    font_badge = _load_font(26, bold=False)
    font_cutaway = _load_font(40, bold=True)
    font_brand = _load_font(25, bold=False)
    font_hook = _load_font(34, bold=True)
    font_fx = _load_font(38, bold=True)

    # Damped spring camera director state: (pos, vel)
    cam_zoom, cam_vz = 1.0, 0.0
    cam_fx, cam_vx = W / 2.0, 0.0
    cam_fy, cam_vy = H / 2.0, 0.0
    dt_cam = 1.0 / float(fps)

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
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
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        str(audio_wav),
        "-af",
        "loudnorm=I=-14:TP=-1.2:LRA=9",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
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

    # Redirect stderr to temp file instead of OS pipe to prevent any Windows 4KB pipe deadlock
    stderr_file = tempfile.TemporaryFile(mode="w+b")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=stderr_file)
    thumb_frame_idx = min(total_frames - 1, max(12, int(total_frames * 0.25)))
    saved_thumb = False

    try:
        for f in range(total_frames):
            t_sec = f / fps

            # Determine active dialogue line
            active_line: Optional[Dict[str, Any]] = None
            for ln in placed_lines:
                if ln["start"] <= t_sec <= ln["end"]:
                    active_line = ln
                    break

            active_spk = active_line["speaker"] if active_line else None
            active_emo = active_line["emotion"] if active_line else "neutral"
            is_all_chorus = is_band_gig and (active_spk == "ALL" or (active_line and active_line.get("section") == "chorus"))
            beat_val = beat_pulse[f] if f < len(beat_pulse) else 0.0

            # Pull out to wide ensemble action shot whenever a physical stunt (throw / slam / guitar drop) is in flight!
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

            # Camera target: dynamic cold-open punch-in, razor-sharp reaction close-ups, noir freezes & wide stunts!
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

            # Second-order damped spring camera interpolation (snappier on reaction daggers & noir freeze!)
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

            # Impact camera shake on boom / sting / scratch / stamp_thud SFX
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

            # Additional physical camera jolt on Pymunk couch-slam, head-bonk & guitar-drop floor impacts!
            for imp_ev in physics_sim["impact_fx"]:
                imp_age = f - imp_ev["frame"]
                if 0 <= imp_age <= 7:
                    imp_decay = (1.0 - imp_age / 7.0) ** 1.4
                    jolt = 17.0 if imp_ev["kind"] == "SLAM_SHOCKWAVE" else 11.0
                    shake_x += int(math.sin(f * 3.4) * jolt * imp_decay)
                    shake_y += int(math.cos(f * 4.1) * jolt * imp_decay)

            # Build world stage (background + concert lights + 3 animated cast members)
            stage = bg_base.copy()
            if is_band_gig:
                _draw_concert_stage_fx(stage, gig_style, t_sec, beat_val, is_all_chorus, f)

            # Draw side bandmates first, then center/active singer on top so instruments & vocals layer cleanly
            if active_spk == "ALL":
                center_k = gig_cfg["frontman"] if is_band_gig else "MILO"
                draw_order = [k for k in ("JAX", "MILO", "ZOE") if k != center_k] + [center_k]
            else:
                draw_order = [k for k in ("JAX", "MILO", "ZOE") if k != active_spk]
                if active_spk in CAST:
                    draw_order.append(active_spk)

            for spk in draw_order:
                pose = cast_trajectories[spk][f]
                is_speaking = pose["is_speaking"]
                amp = pose["amp"]
                period, phase_off, blink_len = blink_periods[spk]
                is_blinking = ((f + phase_off) % period) < blink_len and pose["brow_mood"] not in {"shocked", "angry"}

                arm_st = arm_tracks[spk][f]
                if arm_st.get("instrument_dropped") and spk in sprites_dropped_bright:
                    base_sp = sprites_dropped_blink[spk] if is_blinking else sprites_dropped_bright[spk]
                elif is_blinking:
                    base_sp = sprites_blink_bright[spk] if is_speaking else sprites_blink_dim[spk]
                else:
                    base_sp = sprites_bright[spk] if is_speaking else sprites_dim[spk]

                meta = char_rig[spk]
                r_key = rig_keys[spk]
                m_scale = float(meta.get("mouth_scale", 1.0))
                # Match skin_rgb brightness strictly to dimmed listener sprite so Milo/friends NEVER get bright chin blotches!
                skin_mult = 1.0 if (is_speaking or arm_st.get("instrument_dropped")) else dim_factor
                skin_rgb = tuple(int(c * skin_mult) for c in meta["skin_rgb"])

                # 1. 6-Viseme Phoneme Lip-Sync + Active Listener Smirk/Gasp Micro-Expressions
                mx = int(base_sp.width * meta["mouth_frac"][0])
                my = int(base_sp.height * meta["mouth_frac"][1])
                emo_for_spk = (
                    ("laughing" if (spk == "MILO" and active_emo in {"deadpan", "neutral"}) else active_emo)
                    if is_speaking
                    else "neutral"
                )
                sp_face = draw_viseme_mouth(
                    base_sp,
                    (mx, my),
                    skin_rgb,
                    amp,
                    pose["viseme"],
                    emo_for_spk,
                    mouth_scale=m_scale,
                )

                # 2. Dynamic Cel-Shaded Eyebrows, Eyelids & Milo's Signature Comic Glasses Glint
                sp_face = draw_expressive_brows_and_glint(
                    sp_face,
                    meta.get("eye_anchor"),
                    skin_rgb,
                    pose["brow_mood"],
                    pose["glint_prog"],
                    has_glasses=bool(RIG_JOINTS.get(r_key, {}).get("has_glasses")),
                    is_blinking=is_blinking,
                )

                # 3. 48-Quad (6x8) 2.5D Puppet Mesh Deformation (planted hips, breathing chest,
                #    independent neck-hinged head tilt/nod/yaw, hair whip & Band Gig instrument strumming!)
                base_scale = float(pose["scale"])
                warped = warp_character_puppet_mesh(sp_face, r_key, pose, base_scale)

                cx, cy = seat_centers[spk]
                if is_band_gig:
                    bob_y = int(-amp * 6 - beat_val * 10) if is_speaking else int(-beat_val * 7)
                else:
                    # Hips stay grounded into the couch cushions (no floating cut-off torsos!)
                    bob_y = int(-amp * 3) if is_speaking else 0

                px = cx - warped.width // 2
                py = cy - warped.height // 2 + bob_y

                # 4a. Articulated Upper-Arm Sleeve Layer BEHIND torso shoulder (seamless 2.5D socket!)
                arm_active_vis = is_speaking or arm_st.get("instrument_dropped", False)
                render_character_arms_layer(
                    stage=stage,
                    spk=spk,
                    arm_state=arm_st,
                    skin_rgb=skin_rgb,
                    is_speaking=arm_active_vis,
                    layer_pass="upper",
                )

                # 4b. Neo-Cel Audio-Reactive Colored Rim-Light Halo + Character Puppet Torso/Head
                rim_rgb = (250, 204, 21) if (is_band_gig and active_spk == "ALL") else CAST[spk]["color_rgb"]
                composite_character_with_neocel_rim(
                    stage=stage,
                    warped_sprite=warped,
                    dest_xy=(px, py),
                    accent_rgb=rim_rgb,
                    is_speaking=is_speaking,
                    amp=amp,
                    seat_x=cx,
                )

                # 5. Articulated Forearm + Bold Expressive Cartoon Hand Layer IN FRONT of chest!
                render_character_arms_layer(
                    stage=stage,
                    spk=spk,
                    arm_state=arm_st,
                    skin_rgb=skin_rgb,
                    is_speaking=arm_active_vis,
                    layer_pass="fore",
                )

                # Floating vector musical notes above active singers during Band Gigs (zero tofu glyph boxes!)
                if is_band_gig and is_speaking and amp > 0.12:
                    nd = ImageDraw.Draw(stage, "RGBA")
                    note_dy = (f * 4 + cx) % 44
                    lean_off = int(pose["lean_x"])
                    _draw_vector_music_note(
                        nd,
                        cx + lean_off + int(math.sin(f * 0.25 + cx) * 42),
                        py + 36 - note_dy,
                        CAST[spk]["color_rgb"],
                        beamed=((f // 8 + cx) % 2 == 0),
                    )

                if is_speaking and not is_band_gig and active_emo in {"angry", "shocked", "laughing", "unhinged", "smug"}:
                    pad_in = int(36 * base_scale)
                    lean_off = int(pose["lean_x"] * base_scale)
                    _draw_emotion_fx(
                        stage,
                        (
                            px + pad_in + lean_off,
                            py + pad_in,
                            px + warped.width - pad_in + lean_off,
                            py + warped.height - pad_in,
                        ),
                        active_emo,
                        f,
                        CAST[spk]["color_rgb"],
                    )

            # Render live Pymunk 2D rigid-body bouncing props, throw whoosh trails, couch-slam shockwaves & BONK bursts!
            render_physics_props_and_impacts(stage, physics_sim, f, font_fx)

            # Apply dynamic camera zoom + shake crop onto stage
            crop_w = W / cam_zoom
            crop_h = H / cam_zoom
            left = max(0.0, min(W - crop_w, cam_fx - crop_w / 2.0 + shake_x))
            top = max(0.0, min(H - crop_h, cam_fy - crop_h / 2.0 + shake_y))
            frame = stage.crop((int(left), int(top), int(left + crop_w), int(top + crop_h))).resize(
                (W, H), Image.Resampling.BILINEAR
            )

            # Dramatic Noir Freeze cinema pattern-interrupt (desaturated contrast + dark cinematic bars!)
            if is_noir_freeze:
                desat = ImageEnhance.Color(frame.convert("RGB")).enhance(0.24)
                desat = ImageEnhance.Contrast(desat).enhance(1.16)
                frame = desat.convert("RGBA")
                vd = ImageDraw.Draw(frame, "RGBA")
                vd.rectangle([0, 0, W, 62], fill=(0, 0, 0, 175))
                vd.rectangle([0, H - 62, W, H], fill=(0, 0, 0, 175))

            # Subtle dramatic impact flash on boom / stamp / noir-freeze hit
            if flash_alpha > 0:
                overlay = Image.new("RGBA", (W, H), (255, 225, 195, flash_alpha))
                frame = Image.alpha_composite(frame, overlay)

            # Typed Visual Pattern-Interrupt Cutaway (phone_notif, breaking_news, price_receipt, comic_stamp, meme_card)
            has_cutaway_now = bool(active_line and active_line.get("cutaway"))
            if has_cutaway_now and active_line is not None:
                card_rgb = (250, 204, 21) if active_line["speaker"] == "ALL" else CAST.get(active_line["speaker"], CAST["JAX"])["color_rgb"]
                _draw_cutaway_card(
                    frame,
                    active_line["cutaway"],
                    t_sec - active_line["start"],
                    card_rgb,
                    font_cutaway,
                    style=active_line.get("cutaway_style"),
                    frame_idx=f,
                )

            # Kinetic word-by-word captions
            _draw_kinetic_subtitles(frame, active_line, t_sec, font_sub, font_sub_pop, font_badge)

            # Top channel HUD & cold-open hook title (hide hook banner cleanly if a Line 0 cutaway is active!)
            if is_band_gig:
                gig_tag = {"punk_garage": "LIVE - PUNK GIG", "synth_club": "LIVE - SYNTH GIG", "rooftop_cypher": "LIVE - ROOFTOP GIG"}.get(gig_style, "LIVE GIG")
                _draw_hud_overlay(frame, candidate.get("title", "COUCH ROT"), t_sec, total_dur, font_brand, font_hook, gig_tag, gig_cfg["stage_tint"], show_hook=not has_cutaway_now)
            else:
                _draw_hud_overlay(frame, candidate.get("title", "COUCH ROT"), t_sec, total_dur, font_brand, font_hook, show_hook=not has_cutaway_now)

            rgb_frame = frame.convert("RGB")
            if not saved_thumb and f == thumb_frame_idx:
                rgb_frame.save(thumb_png)
                saved_thumb = True

            assert proc.stdin is not None
            try:
                proc.stdin.write(rgb_frame.tobytes())
            except OSError as exc:
                stderr_file.seek(0)
                err_txt = stderr_file.read().decode("utf-8", errors="ignore")
                raise RuntimeError(f"FFmpeg pipe closed early ({exc}): {err_txt}") from exc

        assert proc.stdin is not None
        proc.stdin.close()
        ret = proc.wait()
        stderr_file.seek(0)
        stderr_out = stderr_file.read().decode("utf-8", errors="ignore")
        if ret != 0:
            raise RuntimeError(f"FFmpeg exited with code {ret}: {stderr_out}")

        try:
            os.replace(tmp_video_mp4, video_mp4)
        except PermissionError:
            # Windows open-handle fallback: keep side-by-side fresh MP4 so live browser stream never blocks!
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
