"""Expressive 2D Animated Cast 1080x1920 30fps YouTube Shorts Renderer ($0 render cost via Pillow + FFmpeg)."""

from __future__ import annotations

import math
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from .config import CAST, OUTPUT_DIR, SPRITES_DIR
from .music_engine import GIG_SETS, build_band_gig_audio_track
from .sprite_prep import prepare_all_sprites
from .tts_engine import build_audio_track

W, H = 1080, 1920


@lru_cache(maxsize=32)
def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    candidates = [
        "C:/Windows/Fonts/impact.ttf",
        "C:/Windows/Fonts/ariblk.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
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


def _draw_cutaway_card(
    canvas: Image.Image,
    text: str,
    progress: float,
    accent_rgb: Tuple[int, int, int],
    font_cutaway: ImageFont.FreeTypeFont,
) -> None:
    """Render a high-retention Adult-Swim / Neo-Brutalist cutaway graphic card in the upper safe zone."""
    # Spring scale pop-in over first 0.15s
    scale = 1.0 if progress > 0.14 else 0.72 + 0.34 * math.sin((progress / 0.14) * (math.pi / 2))
    card_w = int(860 * min(1.04, scale))
    card_h = int(165 * min(1.04, scale))
    x0 = (W - card_w) // 2
    y0 = 265 - (card_h - 165) // 2
    x1 = x0 + card_w
    y1 = y0 + card_h

    d = ImageDraw.Draw(canvas, "RGBA")
    # Hard brutalist offset shadow
    d.rounded_rectangle([x0 + 12, y0 + 14, x1 + 12, y1 + 14], radius=22, fill=(0, 0, 0, 210))
    # Card fill
    d.rounded_rectangle([x0, y0, x1, y1], radius=22, fill=(18, 18, 28, 245), outline=(255, 255, 255, 255), width=6)
    # Top neon accent strip
    d.rounded_rectangle([x0 + 6, y0 + 6, x1 - 6, y0 + 28], radius=12, fill=(*accent_rgb, 255))

    # Wrap text into max 2 lines cleanly
    words = text.upper().split()
    lines: List[str] = []
    cur = ""
    for w in words:
        trial = (cur + " " + w).strip()
        if len(trial) <= 24:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    lines = lines[:2]

    if len(lines) == 1:
        _draw_outlined_text(d, (W // 2, y0 + card_h // 2 + 12), lines[0], font_cutaway, (255, 255, 255), stroke=5)
    else:
        _draw_outlined_text(d, (W // 2, y0 + 72), lines[0], font_cutaway, (255, 255, 255), stroke=5)
        _draw_outlined_text(d, (W // 2, y0 + 125), lines[1], font_cutaway, accent_rgb, stroke=5)


def _draw_kinetic_subtitles(
    canvas: Image.Image,
    active_line: Optional[Dict[str, Any]],
    t_sec: float,
    font_sub: ImageFont.FreeTypeFont,
    font_sub_pop: ImageFont.FreeTypeFont,
    font_badge: ImageFont.FreeTypeFont,
) -> None:
    """Render viral Gen-Z word-by-word kinetic captions in the YouTube Shorts safe center-lower zone."""
    if not active_line:
        return
    words = active_line.get("words", [])
    if not words:
        return

    spk = active_line["speaker"]
    if spk == "ALL":
        accent = (250, 204, 21)  # Bright gold anthem chorus color!
        pill_label = "♫ ALL THREE ♫"
        pill_w = 248
    else:
        char_info = CAST.get(spk, CAST["JAX"])
        accent = char_info["color_rgb"]
        pill_label = f"♫ {spk}" if active_line.get("section") else spk
        pill_w = 198 if active_line.get("section") else 186

    # Find currently spoken word index
    cur_idx = 0
    for idx, w in enumerate(words):
        if w["start"] <= t_sec <= w["end"]:
            cur_idx = idx
            break
        elif t_sec > w["end"]:
            cur_idx = idx

    # Chunk words into punchy 4-word kinetic pages
    chunk_size = 4
    page = cur_idx // chunk_size
    chunk = words[page * chunk_size : (page + 1) * chunk_size]

    d = ImageDraw.Draw(canvas, "RGBA")

    # Speaker name pill right above subtitles (safe zone: y ~ 1300-1520, well above YT bottom UI!)
    pill_y = 1310
    pill_h = 48
    d.rounded_rectangle(
        [W // 2 - pill_w // 2, pill_y - pill_h // 2, W // 2 + pill_w // 2, pill_y + pill_h // 2],
        radius=24,
        fill=(14, 14, 22, 235),
        outline=(*accent, 255),
        width=4,
    )
    d.text((W // 2, pill_y), pill_label, font=font_badge, fill=accent, anchor="mm")

    # Measure total width of the 4-word kinetic line (split into 2 rows if wide)
    def render_row(row_words: List[Tuple[int, Dict[str, Any]]], y_center: int) -> None:
        widths = []
        for global_i, w_obj in row_words:
            txt = w_obj["word"].upper()
            fnt = font_sub_pop if global_i == cur_idx else font_sub
            bbox = d.textbbox((0, 0), txt, font=fnt, stroke_width=8)
            widths.append(bbox[2] - bbox[0])
        gap = 22
        total_w = sum(widths) + gap * max(0, len(widths) - 1)
        x_cursor = (W - total_w) // 2

        for (global_i, w_obj), ww in zip(row_words, widths):
            txt = w_obj["word"].upper()
            is_active = global_i == cur_idx
            fnt = font_sub_pop if is_active else font_sub
            fill = accent if is_active else (255, 255, 255)
            y_off = -8 if is_active else 0
            # Subtle black backing shadow
            _draw_outlined_text(
                d,
                (x_cursor + ww // 2, y_center + y_off),
                txt,
                fnt,
                fill=fill,
                outline=(8, 8, 12),
                stroke=9 if is_active else 7,
                anchor="mm",
            )
            x_cursor += ww + gap

    indexed_chunk = [(page * chunk_size + j, w) for j, w in enumerate(chunk)]
    if len(indexed_chunk) <= 2:
        render_row(indexed_chunk, 1415)
    else:
        mid = (len(indexed_chunk) + 1) // 2
        render_row(indexed_chunk[:mid], 1395)
        render_row(indexed_chunk[mid:], 1485)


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


def _draw_hud_overlay(
    canvas: Image.Image,
    title: str,
    t_sec: float,
    total_dur: float,
    font_brand: ImageFont.FreeTypeFont,
    font_hook: ImageFont.FreeTypeFont,
    right_badge_text: str = "03:14 AM",
    right_badge_rgb: Tuple[int, int, int] = (56, 189, 248),
) -> None:
    """Subtle top-left COUCH ROT channel stamp, right mode badge, cold-open hook banner, and progress bar."""
    d = ImageDraw.Draw(canvas, "RGBA")

    # Channel pill top-left
    d.rounded_rectangle([42, 72, 295, 126], radius=16, fill=(14, 14, 24, 210), outline=(255, 176, 32, 220), width=3)
    d.ellipse([60, 89, 80, 109], fill=(255, 59, 92, 255))
    d.text((92, 99), "COUCH ROT", font=font_brand, fill=(255, 255, 255, 245), anchor="lm")

    # Right pill (03:14 AM for couch OR LIVE GIG badge for band songs!)
    rw = max(210, 42 + len(right_badge_text) * 16)
    rx0 = 1038 - rw
    d.rounded_rectangle([rx0, 72, 1038, 126], radius=16, fill=(14, 14, 24, 215), outline=(*right_badge_rgb, 210), width=3)
    d.text(((rx0 + 1038) // 2, 99), right_badge_text, font=font_brand, fill=(*right_badge_rgb, 245), anchor="mm")

    # Opening hook banner (visible 0.0s to 2.4s to grab scrollers immediately)
    if t_sec < 2.4:
        alpha = int(255 * min(1.0, (2.4 - t_sec) / 0.4))
        clean_title = title.replace("#shorts", "").replace("#darkhumor", "").strip()[:52].upper()
        # Auto-fit font size so title never clips off the banner
        hook_f = font_hook if len(clean_title) <= 32 else _load_font(31, bold=True)
        d.rounded_rectangle([65, 165, 1015, 245], radius=18, fill=(15, 15, 24, int(alpha * 0.88)), outline=(251, 113, 133, alpha), width=4)
        _draw_outlined_text(d, (W // 2, 205), clean_title, hook_f, (255, 255, 255), stroke=4)

    # Sleek top retention progress bar
    prog = min(1.0, max(0.0, t_sec / max(0.1, total_dur)))
    d.rectangle([0, 0, int(W * prog), 10], fill=(251, 113, 133, 240))


def render_short_video(
    candidate: Dict[str, Any],
    output_dir: Optional[Path] = None,
    fps: int = 30,
    cleanup_wav: bool = True,
    prebuilt_timeline: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Render a complete 1080x1920 30fps animated YouTube/TikTok Short MP4 + Thumbnail (-14 LUFS broadcast audio)."""
    rig_meta = prepare_all_sprites(force=False)
    if "eye_anchor" not in rig_meta.get("JAX", {}):
        rig_meta = prepare_all_sprites(force=True)
    out_dir = output_dir or (OUTPUT_DIR / f"candidate_{candidate.get('id', 'pilot')}")
    out_dir.mkdir(parents=True, exist_ok=True)

    audio_wav = Path(prebuilt_timeline["audio_path"]) if (prebuilt_timeline and prebuilt_timeline.get("audio_path")) else (out_dir / "master.wav")
    video_mp4 = out_dir / "short.mp4"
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
    for k in CAST:
        meta_key = f"{k}_BAND" if (is_band_gig and f"{k}_BAND" in rig_meta) else k
        char_rig[k] = rig_meta[meta_key]
        sp = Image.open(rig_meta[meta_key]["sprite_path"]).convert("RGBA")
        sprites_bright[k] = sp
        rgb = sp.convert("RGB")
        dim_rgb = ImageEnhance.Brightness(rgb).enhance(0.84 if is_band_gig else 0.76)
        r, g, b = dim_rgb.split()
        sprites_dim[k] = Image.merge("RGBA", (r, g, b, sp.split()[3]))

    # Pre-build blinked sprite variants + idle scaled cache for 2x+ faster frame compositing!
    sprites_blink_bright: Dict[str, Image.Image] = {}
    sprites_blink_dim: Dict[str, Image.Image] = {}
    idle_scaled_cache: Dict[str, Image.Image] = {}
    for k in CAST:
        ea = char_rig[k].get("eye_anchor")
        s_rgb = tuple(char_rig[k]["skin_rgb"])
        sprites_blink_bright[k] = _draw_cartoon_blink(sprites_bright[k], ea, s_rgb) if ea else sprites_bright[k]
        sprites_blink_dim[k] = _draw_cartoon_blink(sprites_dim[k], ea, s_rgb) if ea else sprites_dim[k]
        if not is_band_gig:
            sp0 = sprites_dim[k]
            idle_scaled_cache[k] = sp0.resize((int(sp0.width * 0.84), int(sp0.height * 0.84)), Image.Resampling.BILINEAR)

    blink_periods = {"JAX": (103, 17), "MILO": (127, 49), "ZOE": (113, 83)}

    # Stage positions: put the set's frontman center-stage on Band Gigs so each gig feels unique!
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
            "JAX": (235, 935),
            "MILO": (540, 915),
            "ZOE": (845, 935),
        }

    # Fonts
    font_sub = _load_font(62, bold=True)
    font_sub_pop = _load_font(74, bold=True)
    font_badge = _load_font(28, bold=True)
    font_cutaway = _load_font(44, bold=True)
    font_brand = _load_font(28, bold=True)
    font_hook = _load_font(38, bold=True)

    # Pre-plan camera director shots per line (alternate wide couch & speaker punch-in close-ups!)
    # Returns (zoom, focus_x, focus_y)
    cam_zoom = 1.0
    cam_fx = W / 2.0
    cam_fy = H / 2.0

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
        str(video_mp4),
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

            # Camera target: wide stadium shot with kick-drum zoom pump during ALL choruses; punch-in on soloists!
            if is_all_chorus:
                target_zoom = 1.03 + beat_val * 0.045
                target_fx = W / 2.0
                target_fy = H / 2.0
            elif active_line and active_spk in seat_centers and (
                is_band_gig or active_line["index"] % 2 == 1 or active_emo in {"angry", "shocked", "unhinged"}
            ):
                tx, ty = seat_centers[active_spk]
                target_zoom = (1.19 + beat_val * 0.03) if is_band_gig else (1.24 if active_emo in {"angry", "unhinged"} else 1.16)
                target_fx = tx * 0.65 + (W / 2.0) * 0.35
                target_fy = ty * 0.55 + (H / 2.0) * 0.45
            else:
                target_zoom = 1.02 + 0.015 * math.sin(t_sec * 0.8) + (beat_val * 0.025 if is_band_gig else 0.0)
                target_fx = W / 2.0
                target_fy = H / 2.0

            # Smooth camera interpolation
            cam_zoom += (target_zoom - cam_zoom) * 0.18
            cam_fx += (target_fx - cam_fx) * 0.18
            cam_fy += (target_fy - cam_fy) * 0.18

            # Impact camera shake on boom / sting / scratch SFX
            shake_x, shake_y = 0, 0
            flash_alpha = 0
            for ev in sfx_events:
                dt = t_sec - ev["time"]
                if 0.0 <= dt < 0.28 and ev["sfx"] in {"boom", "sting", "scratch"}:
                    decay = (1.0 - dt / 0.28) ** 1.5
                    mag = 22.0 if ev["sfx"] == "boom" else 14.0
                    shake_x += int(math.sin(f * 2.9) * mag * decay)
                    shake_y += int(math.cos(f * 3.7) * mag * decay)
                    if ev["sfx"] == "boom" and dt < 0.10:
                        flash_alpha = max(flash_alpha, int(75 * (1.0 - dt / 0.10)))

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
                is_speaking = (active_spk == "ALL") or (spk == active_spk)
                amp = envelopes[spk][f] if f < len(envelopes[spk]) else 0.0
                period, phase_off = blink_periods[spk]
                is_blinking = ((f + phase_off) % period) < 3 and active_emo not in {"shocked", "angry"}

                if is_blinking:
                    base_sp = sprites_blink_bright[spk] if is_speaking else sprites_blink_dim[spk]
                else:
                    base_sp = sprites_bright[spk] if is_speaking else sprites_dim[spk]
                meta = char_rig[spk]
                m_scale = float(meta.get("mouth_scale", 1.0))

                if not is_band_gig and not is_speaking and not is_blinking and amp <= 0.07 and spk in idle_scaled_cache:
                    sp_resized = idle_scaled_cache[spk]
                else:
                    # Animated open mouth when talking or singing (all 3 sing together on ALL chorus!)
                    if amp > 0.07:
                        mx = int(base_sp.width * meta["mouth_frac"][0])
                        my = int(base_sp.height * meta["mouth_frac"][1])
                        emo_for_spk = active_emo if is_speaking else "neutral"
                        sp = _draw_cartoon_mouth(
                            base_sp, (mx, my), tuple(meta["skin_rgb"]), amp, emo_for_spk, mouth_scale=m_scale
                        )
                    else:
                        sp = base_sp

                    # Bounce + beat-locked rockstar headbang/groove on Band Gigs!
                    if is_band_gig:
                        base_scale = (0.93 + amp * 0.05 + beat_val * 0.025) if is_speaking else (0.86 + beat_val * 0.02)
                        stretch_y = 1.0 + amp * 0.035 + beat_val * 0.022
                    else:
                        base_scale = 0.84 if not is_speaking else (0.94 + amp * 0.055)
                        stretch_y = 1.0 + (amp * 0.045 if is_speaking else 0.01 * math.sin(t_sec * 2.3 + hash(spk) % 5))
                    stretch_x = 1.0 / (stretch_y ** 0.45)

                    sw = max(10, int(sp.width * base_scale * stretch_x))
                    sh = max(10, int(sp.height * base_scale * stretch_y))
                    sp_resized = sp.resize((sw, sh), Image.Resampling.BILINEAR)

                    # Energetic instrument rock sway on Band Gigs + speaking tilt
                    if is_band_gig:
                        rock_sway = math.sin(t_sec * (gig_cfg["bpm"] / 60.0) * math.pi + hash(spk) % 3) * (3.4 if is_all_chorus else 2.1)
                        sp_resized = sp_resized.rotate(rock_sway, resample=Image.Resampling.BILINEAR, expand=True)
                    elif is_speaking and amp > 0.15:
                        tilt = math.sin(f * 0.55) * (3.2 if active_emo in {"unhinged", "angry"} else 1.8) * amp
                        sp_resized = sp_resized.rotate(tilt, resample=Image.Resampling.BILINEAR, expand=True)

                cx, cy = seat_centers[spk]
                if is_band_gig:
                    bob_y = int(-amp * 20 - beat_val * 18) if is_speaking else int(-beat_val * 13)
                else:
                    bob_y = int(-amp * 24) if is_speaking else int(math.sin(t_sec * 2.1 + cx) * 4)
                px = cx - sp_resized.width // 2
                py = cy - sp_resized.height // 2 + bob_y

                stage.alpha_composite(sp_resized, dest=(px, py))

                # Floating musical notes above active singers during Band Gigs!
                if is_band_gig and is_speaking and amp > 0.12:
                    nd = ImageDraw.Draw(stage, "RGBA")
                    note_f = _load_font(42, bold=True)
                    note_dy = (f * 4 + cx) % 44
                    note_txt = "♫" if (f // 8 + cx) % 2 == 0 else "♪"
                    _draw_outlined_text(
                        nd,
                        (cx + int(math.sin(f * 0.25 + cx) * 45), py + 28 - note_dy),
                        note_txt,
                        note_f,
                        CAST[spk]["color_rgb"],
                        stroke=4,
                    )

                if is_speaking and not is_band_gig and active_emo in {"angry", "shocked", "laughing", "unhinged"}:
                    _draw_emotion_fx(
                        stage,
                        (px, py, px + sp_resized.width, py + sp_resized.height),
                        active_emo,
                        f,
                        CAST[spk]["color_rgb"],
                    )

            # Apply dynamic camera zoom + shake crop onto stage
            crop_w = W / cam_zoom
            crop_h = H / cam_zoom
            left = max(0.0, min(W - crop_w, cam_fx - crop_w / 2.0 + shake_x))
            top = max(0.0, min(H - crop_h, cam_fy - crop_h / 2.0 + shake_y))
            frame = stage.crop((int(left), int(top), int(left + crop_w), int(top + crop_h))).resize(
                (W, H), Image.Resampling.BILINEAR
            )

            # Subtle dramatic impact flash on boom SFX
            if flash_alpha > 0:
                overlay = Image.new("RGBA", (W, H), (255, 190, 120, flash_alpha))
                frame = Image.alpha_composite(frame, overlay)

            # Cutaway visual gag card (rendered cleanly in screen space above camera zoom)
            if active_line and active_line.get("cutaway"):
                card_rgb = (250, 204, 21) if active_line["speaker"] == "ALL" else CAST.get(active_line["speaker"], CAST["JAX"])["color_rgb"]
                _draw_cutaway_card(
                    frame,
                    active_line["cutaway"],
                    t_sec - active_line["start"],
                    card_rgb,
                    font_cutaway,
                )

            # Kinetic word-by-word captions
            _draw_kinetic_subtitles(frame, active_line, t_sec, font_sub, font_sub_pop, font_badge)

            # Top channel HUD & cold-open hook title
            if is_band_gig:
                gig_tag = {"punk_garage": "♫ PUNK GIG", "synth_club": "♫ SYNTH GIG", "rooftop_cypher": "♫ ROOFTOP GIG"}.get(gig_style, "♫ LIVE GIG")
                _draw_hud_overlay(frame, candidate.get("title", "COUCH ROT"), t_sec, total_dur, font_brand, font_hook, gig_tag, gig_cfg["stage_tint"])
            else:
                _draw_hud_overlay(frame, candidate.get("title", "COUCH ROT"), t_sec, total_dur, font_brand, font_hook)

            rgb_frame = frame.convert("RGB")
            if not saved_thumb and f == thumb_frame_idx:
                rgb_frame.save(thumb_png)
                saved_thumb = True

            assert proc.stdin is not None
            proc.stdin.write(rgb_frame.tobytes())

        assert proc.stdin is not None
        proc.stdin.close()
        ret = proc.wait()
        stderr_file.seek(0)
        stderr_out = stderr_file.read().decode("utf-8", errors="ignore")
        if ret != 0:
            raise RuntimeError(f"FFmpeg exited with code {ret}: {stderr_out}")
    finally:
        if proc.poll() is None:
            proc.kill()
        stderr_file.close()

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
