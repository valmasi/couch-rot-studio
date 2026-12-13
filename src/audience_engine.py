"""
Subtle Comedy-Cellar & Live-Club Background Audience Laugh Engine.

Uses authentic open-license recorded human audience tracks (`assets/sfx/audience/`):
- `audience_short_chuckle.wav`: intimate small-room chuckle for mid-script roasts
- `audience_punchline_laugh.wav`: crisp comedy-cellar laugh burst for sharp punchlines
- `audience_big_laugh.wav`: warm rolling audience laugh for knockout closers
- `audience_clapter_cheer.wav`: live club laugh + applause/clapter for Band Gig choruses & finales

Acoustic Design Principles:
1. Tasteful & NEVER spammed (2-4 curated moments per Short, minimum 3.2s spacing).
2. Warm background-room EQ (180 Hz HPF + 3,800 Hz LPF) so laughs sit behind the front mics.
3. Real-time vocal sidechain ducking (-8.5 dB whenever the next friend talks) so every word stays 100% clear!
"""

from __future__ import annotations

import wave
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .config import ASSETS_DIR
from .sfx_engine import SR

AUDIENCE_DIR = ASSETS_DIR / "sfx" / "audience"


@lru_cache(maxsize=8)
def _load_audience_clip(filename: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load and warm-room-EQ a normalized stereo 44.1 kHz audience WAV clip."""
    path = AUDIENCE_DIR / filename
    if not path.exists():
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    with wave.open(str(path), "rb") as wf:
        n_ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_ch >= 2:
        stereo = pcm.reshape(-1, n_ch)
        left, right = stereo[:, 0].copy(), stereo[:, 1].copy()
    else:
        left, right = pcm.copy(), pcm.copy()

    # Warm comedy-room background EQ (cut sub rumble <180 Hz + soften harsh highs >3.8 kHz)
    try:
        from scipy.signal import butter, sosfilt

        sos = butter(2, [180.0, 3800.0], btype="bandpass", fs=SR, output="sos")
        left = sosfilt(sos, left).astype(np.float32)
        right = sosfilt(sos, right).astype(np.float32)
    except Exception:
        pass

    # Normalize active RMS cleanly to 0.14 so mix gains behave predictably across clips
    rms = float(np.sqrt(np.mean(0.5 * (left ** 2 + right ** 2)))) + 1e-6
    scale = 0.14 / rms
    return (left * scale).astype(np.float32), (right * scale).astype(np.float32)


def _extract_shaped_slice(
    filename: str,
    duration_sec: float,
    start_offset_sec: float = 0.0,
    flip_stereo: bool = False,
    gain: float = 0.24,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice a natural segment with smooth attack swell (120ms) and gentle room fade-out (450ms)."""
    left, right = _load_audience_clip(filename)
    if len(left) < int(0.4 * SR):
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    n_want = min(len(left), int(duration_sec * SR))
    max_off = max(0, len(left) - n_want)
    off = min(max_off, int(start_offset_sec * SR))
    seg_l = left[off : off + n_want].copy()
    seg_r = right[off : off + n_want].copy()

    if flip_stereo:
        seg_l, seg_r = seg_r, seg_l

    fade_in = min(int(0.11 * SR), n_want // 4)
    fade_out = min(int(0.48 * SR), n_want // 2)
    if fade_in > 4:
        env_in = np.linspace(0.0, 1.0, fade_in, dtype=np.float32) ** 0.8
        seg_l[:fade_in] *= env_in
        seg_r[:fade_in] *= env_in
    if fade_out > 4:
        env_out = np.linspace(1.0, 0.0, fade_out, dtype=np.float32) ** 1.3
        seg_l[-fade_out:] *= env_out
        seg_r[-fade_out:] *= env_out

    return seg_l * gain, seg_r * gain


def _score_line_funniness(ln: Dict[str, Any], idx: int, total_lines: int) -> float:
    """Estimate comedic punchline weight of a line to decide whether the background audience laughs."""
    score = 0.0
    sfx = str(ln.get("sfx") or "none").lower()
    emo = str(ln.get("emotion") or "neutral").lower()
    act = str(ln.get("action") or "none").lower()

    if idx == total_lines - 1:
        score += 3.2  # Closing knockout punchline ALWAYS earns a warm crowd reaction!
    if sfx in {"boom", "rimshot"}:
        score += 2.2
    elif sfx in {"sting", "scratch"}:
        score += 1.4
    elif sfx == "pop":
        score += 0.8
    if emo in {"laughing", "smug", "unhinged"}:
        score += 1.1
    elif emo == "deadpan" and idx >= 1:
        score += 0.9
    if ln.get("cutaway"):
        score += 1.0
    if act in {"slam_couch", "throw_at_jax", "throw_at_milo", "throw_at_zoe", "guitar_drop", "mic_drop"}:
        score += 1.2
    # Crisp 2-6 word deadpan reaction daggers often trigger a quick chuckle!
    if 2 <= len(str(ln.get("text", "")).split()) <= 6 and idx >= 1:
        score += 0.9
    return score


def build_audience_laugh_bed(
    placed_lines: List[Dict[str, Any]],
    total_samples: int,
    vocal_mono: np.ndarray,
    is_band_gig: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """
    Generate stereo (left, right) subtle background audience laugh tracks triggered right after
    funny punchlines, with smooth vocal sidechain ducking so spoken words stay 100% crystal clear.
    Returns (aud_left, aud_right, laugh_events).
    """
    aud_l = np.zeros(total_samples, dtype=np.float32)
    aud_r = np.zeros(total_samples, dtype=np.float32)
    events: List[Dict[str, Any]] = []
    if not placed_lines:
        return aud_l, aud_r, events

    n_lines = len(placed_lines)
    scored = [(i, _score_line_funniness(ln, i, n_lines), ln) for i, ln in enumerate(placed_lines)]

    # Select up to 3-4 well-spaced punchline moments (never on line 0 setup, always allow closer!)
    chosen: List[Tuple[int, float, Dict[str, Any]]] = []
    # Always consider final line first if >= 2 lines
    if n_lines >= 2:
        chosen.append(scored[-1])

    # Sort middle candidates by punchline weight descending and pick non-crowded beats (>= 3.4s apart)
    mid_sorted = sorted(scored[1:-1], key=lambda x: x[1], reverse=True)
    max_laughs = 3 if is_band_gig else 4
    for cand in mid_sorted:
        if len(chosen) >= max_laughs:
            break
        if cand[1] < 1.8:
            continue
        t_cand = float(cand[2]["end"])
        if all(abs(t_cand - float(c[2]["end"])) >= 3.4 for c in chosen):
            chosen.append(cand)

    chosen.sort(key=lambda x: x[0])

    for k_idx, (line_i, weight, ln) in enumerate(chosen):
        is_closer = line_i == n_lines - 1
        t_start = max(0.0, float(ln["end"]) - 0.10)  # Swells naturally right as the punchline finishes!

        if is_band_gig:
            if is_closer or ln.get("speaker") == "ALL":
                clip_name = "audience_clapter_cheer.wav"
                dur = 2.45 if is_closer else 1.70
                gain = 0.23 if is_closer else 0.17
                offset = 0.25 if not is_closer else 0.0
            else:
                clip_name = "audience_short_chuckle.wav" if (k_idx % 2 == 0) else "audience_punchline_laugh.wav"
                dur = 1.60
                gain = 0.18
                offset = 0.15
        else:
            if is_closer:
                clip_name = "audience_big_laugh.wav" if weight >= 4.0 else "audience_punchline_laugh.wav"
                dur = 2.15
                gain = 0.215
                offset = 0.12 if clip_name == "audience_big_laugh.wav" else 0.0
            elif k_idx % 2 == 0:
                clip_name = "audience_short_chuckle.wav"
                dur = 1.60
                gain = 0.17
                offset = 0.28 * (k_idx % 4)
            else:
                clip_name = "audience_punchline_laugh.wav"
                dur = 1.75
                gain = 0.19
                offset = 0.08 * (k_idx % 3)

        seg_l, seg_r = _extract_shaped_slice(
            clip_name,
            duration_sec=dur,
            start_offset_sec=offset,
            flip_stereo=(k_idx % 2 == 1),
            gain=gain,
        )
        if len(seg_l) == 0:
            continue

        s0 = int(t_start * SR)
        s1 = min(total_samples, s0 + len(seg_l))
        if s1 > s0:
            aud_l[s0:s1] += seg_l[: s1 - s0]
            aud_r[s0:s1] += seg_r[: s1 - s0]
            events.append(
                {
                    "line_idx": line_i,
                    "clip": clip_name,
                    "time": round(t_start, 3),
                    "duration": round((s1 - s0) / SR, 2),
                }
            )

    # Real-time smooth vocal sidechain ducking: when the next friend speaks, tuck trailing laugh -8.5 dB!
    if len(vocal_mono) >= total_samples:
        v_abs = np.abs(vocal_mono[:total_samples])
    else:
        v_abs = np.zeros(total_samples, dtype=np.float32)
        v_abs[: len(vocal_mono)] = np.abs(vocal_mono)
    win = int(0.055 * SR)
    vox_env = np.convolve(v_abs, np.ones(win, dtype=np.float32) / float(win), mode="same")
    duck = 1.0 - np.clip(vox_env * 3.8, 0.0, 0.64)
    aud_l *= duck
    aud_r *= duck

    return aud_l.astype(np.float32), aud_r.astype(np.float32), events
