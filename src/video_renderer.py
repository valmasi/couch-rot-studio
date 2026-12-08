"""Expressive 2D Animated Cast 1080x1920 30fps YouTube Shorts Renderer ($0 render cost via Pillow + FFmpeg)."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from .config import CAST, OUTPUT_DIR, SPRITES_DIR
from .sprite_prep import prepare_all_sprites
from .tts_engine import build_audio_track

W, H = 1080, 1920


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
) -> Image.Image:
    """Paint a native cel-shaded talking mouth synced to real audio RMS amplitude."""
    if openness < 0.08:
        return sprite
    out = sprite.copy()
    d = ImageDraw.Draw(out)
    mx, my = mouth_px
    # Mask static closed mouth line underneath cleanly with sampled skin tone
    d.ellipse([mx - 42, my - 18, mx + 42, my + 20], fill=(*skin_rgb, 255))

    mw = int(17 + openness * 14)
    mh = int(6 + openness * 20)
    if emotion in {"shocked", "unhinged"}:
        mh = int(mh * 1.25)
    elif emotion == "deadpan":
        mh = max(5, int(mh * 0.65))
        mw = int(mw * 0.85)

    # Dark mouth interior + thick black ink outline
    d.ellipse([mx - mw, my - mh // 2, mx + mw, my + mh], fill=(38, 12, 18, 255), outline=(12, 12, 14, 255), width=4)

    # White upper teeth strip when open enough
    if mh >= 11:
        d.chord(
            [mx - mw + 4, my - mh // 2 + 2, mx + mw - 4, my + mh // 3 + 4],
            start=180,
            end=360,
            fill=(250, 248, 245, 255),
        )
    # Pink tongue hint on wide syllables
    if mh >= 16:
        d.ellipse(
            [mx - mw // 2, my + mh // 3, mx + mw // 2, my + mh - 3],
            fill=(215, 92, 112, 255),
        )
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
    char_info = CAST.get(spk, CAST["JAX"])
    accent = char_info["color_rgb"]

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
    pill_w = 186
    pill_h = 48
    d.rounded_rectangle(
        [W // 2 - pill_w // 2, pill_y - pill_h // 2, W // 2 + pill_w // 2, pill_y + pill_h // 2],
        radius=24,
        fill=(14, 14, 22, 235),
        outline=(*accent, 255),
        width=4,
    )
    d.text((W // 2, pill_y), spk, font=font_badge, fill=accent, anchor="mm")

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


def _draw_hud_overlay(
    canvas: Image.Image,
    title: str,
    t_sec: float,
    total_dur: float,
    font_brand: ImageFont.FreeTypeFont,
    font_hook: ImageFont.FreeTypeFont,
) -> None:
    """Subtle top-left COUCH ROT channel stamp, cold-open hook banner (first 2.2s), and bottom progress bar."""
    d = ImageDraw.Draw(canvas, "RGBA")

    # Channel pill top-left
    d.rounded_rectangle([42, 72, 295, 126], radius=16, fill=(14, 14, 24, 210), outline=(255, 176, 32, 220), width=3)
    d.ellipse([60, 89, 80, 109], fill=(255, 59, 92, 255))
    d.text((92, 99), "COUCH ROT", font=font_brand, fill=(255, 255, 255, 245), anchor="lm")

    # 3:00 AM timestamp top-right
    d.rounded_rectangle([830, 72, 1038, 126], radius=16, fill=(14, 14, 24, 200), outline=(56, 189, 248, 180), width=2)
    d.text((934, 99), "03:14 AM", font=font_brand, fill=(56, 189, 248, 240), anchor="mm")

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
) -> Dict[str, Any]:
    """Render a complete 1080x1920 30fps animated YouTube Short MP4 + WAV + Thumbnail."""
    rig_meta = prepare_all_sprites(force=False)
    out_dir = output_dir or (OUTPUT_DIR / f"candidate_{candidate.get('id', 'pilot')}")
    out_dir.mkdir(parents=True, exist_ok=True)

    audio_wav = out_dir / "master.wav"
    video_mp4 = out_dir / "short.mp4"
    thumb_png = out_dir / "thumbnail.png"

    lines = candidate["lines"]
    timeline = build_audio_track(lines, audio_wav, fps=fps)
    total_frames = timeline["total_frames"]
    total_dur = timeline["duration_sec"]
    placed_lines = timeline["lines"]
    sfx_events = timeline["sfx_events"]
    envelopes = timeline["envelopes"]

    # Load studio background + add bottom gradient scrim for crisp captions
    bg_base = Image.open(SPRITES_DIR / "studio_bg.png").convert("RGBA")
    scrim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(scrim)
    for y in range(1180, H):
        a = int(175 * ((y - 1180) / (H - 1180)) ** 1.2)
        sd.line([(0, y), (W, y)], fill=(8, 8, 14, a))
    bg_base = Image.alpha_composite(bg_base, scrim)

    # Preload cast sprites (normal + slightly dimmed for non-speakers)
    sprites_bright: Dict[str, Image.Image] = {}
    sprites_dim: Dict[str, Image.Image] = {}
    for k in CAST:
        sp = Image.open(rig_meta[k]["sprite_path"]).convert("RGBA")
        sprites_bright[k] = sp
        rgb = sp.convert("RGB")
        dim_rgb = ImageEnhance.Brightness(rgb).enhance(0.76)
        r, g, b = dim_rgb.split()
        sprites_dim[k] = Image.merge("RGBA", (r, g, b, sp.split()[3]))

    # Seat anchors directly over the 3 cushions of our Late-Nights couch (y ~ 905px)
    seat_centers: Dict[str, Tuple[int, int]] = {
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
        "-c:v",
        "libx264",
        "-preset",
        "fast",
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

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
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

            # Camera target: punch-in on odd lines or dramatic emotions, wide 3-shot on even lines
            if active_line and (active_line["index"] % 2 == 1 or active_emo in {"angry", "shocked", "unhinged"}):
                tx, ty = seat_centers[active_spk]  # type: ignore[index]
                target_zoom = 1.24 if active_emo in {"angry", "unhinged"} else 1.16
                target_fx = tx * 0.65 + (W / 2.0) * 0.35
                target_fy = ty * 0.55 + (H / 2.0) * 0.45
            else:
                target_zoom = 1.02 + 0.015 * math.sin(t_sec * 0.8)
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

            # Build world stage (background + 3 animated cast members)
            stage = bg_base.copy()

            # Draw non-speakers first, then active speaker on top so they visually pop forward
            draw_order = [k for k in ("JAX", "MILO", "ZOE") if k != active_spk]
            if active_spk:
                draw_order.append(active_spk)

            for spk in draw_order:
                is_speaking = spk == active_spk
                amp = envelopes[spk][f] if f < len(envelopes[spk]) else 0.0
                base_sp = sprites_bright[spk] if is_speaking else sprites_dim[spk]
                meta = rig_meta[spk]

                # Animated open mouth when talking
                if amp > 0.07:
                    mx = int(base_sp.width * meta["mouth_frac"][0])
                    my = int(base_sp.height * meta["mouth_frac"][1])
                    emo_for_spk = active_emo if is_speaking else "neutral"
                    sp = _draw_cartoon_mouth(base_sp, (mx, my), tuple(meta["skin_rgb"]), amp, emo_for_spk)
                else:
                    sp = base_sp

                # Bounce + squash/stretch when talking, subtle breathing when idle
                base_scale = 0.84 if not is_speaking else (0.94 + amp * 0.055)
                stretch_y = 1.0 + (amp * 0.045 if is_speaking else 0.01 * math.sin(t_sec * 2.3 + hash(spk) % 5))
                stretch_x = 1.0 / (stretch_y ** 0.45)

                sw = max(10, int(sp.width * base_scale * stretch_x))
                sh = max(10, int(sp.height * base_scale * stretch_y))
                sp_resized = sp.resize((sw, sh), Image.Resampling.BILINEAR)

                # Slight animated tilt when speaking energetically
                if is_speaking and amp > 0.15:
                    tilt = math.sin(f * 0.55) * (3.2 if active_emo in {"unhinged", "angry"} else 1.8) * amp
                    sp_resized = sp_resized.rotate(tilt, resample=Image.Resampling.BILINEAR, expand=True)

                cx, cy = seat_centers[spk]
                bob_y = int(-amp * 24) if is_speaking else int(math.sin(t_sec * 2.1 + cx) * 4)
                px = cx - sp_resized.width // 2
                py = cy - sp_resized.height // 2 + bob_y

                stage.alpha_composite(sp_resized, dest=(px, py))

                if is_speaking and active_emo in {"angry", "shocked", "laughing", "unhinged"}:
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
                _draw_cutaway_card(
                    frame,
                    active_line["cutaway"],
                    t_sec - active_line["start"],
                    CAST[active_line["speaker"]]["color_rgb"],
                    font_cutaway,
                )

            # Kinetic word-by-word captions
            _draw_kinetic_subtitles(frame, active_line, t_sec, font_sub, font_sub_pop, font_badge)

            # Top channel HUD & cold-open hook title
            _draw_hud_overlay(frame, candidate.get("title", "COUCH ROT"), t_sec, total_dur, font_brand, font_hook)

            rgb_frame = frame.convert("RGB")
            if not saved_thumb and f == thumb_frame_idx:
                rgb_frame.save(thumb_png)
                saved_thumb = True

            assert proc.stdin is not None
            proc.stdin.write(rgb_frame.tobytes())

        assert proc.stdin is not None
        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg exited with code {ret}: {stderr_out}")
    finally:
        if proc.poll() is None:
            proc.kill()

    return {
        "video_path": str(video_mp4),
        "audio_path": str(audio_wav),
        "thumbnail_path": str(thumb_png),
        "duration_sec": total_dur,
        "frames": total_frames,
    }
