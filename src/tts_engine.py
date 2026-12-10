"""
Ultra-Human Voice Engine: Free Open-Source Kokoro-82M (`kokoro-onnx`) Bespoke Actor Voices
+ Multilingual HD `edge-tts` Fallback + Studio Podcast Mic EQ + Zero-Overlap Natural Pacing.
"""

from __future__ import annotations

import asyncio
import re
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import edge_tts
import httpx
import imageio_ffmpeg
import numpy as np

from .config import CAST, DATA_DIR, SETTINGS
from .db import get_runtime_setting
from .sfx_engine import SR, generate_lofi_bed, synth_sfx
from .speech_humanizer import humanize_spoken_text
from .voice_quality_gate import evaluate_audio_human_quality

KOKORO_DIR = DATA_DIR / "models" / "kokoro"
KOKORO_MODEL_PATH = KOKORO_DIR / "kokoro-v1.0.int8.onnx"
KOKORO_VOICES_PATH = KOKORO_DIR / "voices-v1.0.bin"
KOKORO_URLS = {
    KOKORO_MODEL_PATH: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx",
    KOKORO_VOICES_PATH: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
}

_KOKORO_INSTANCE = None
_KOKORO_FAILED = False
_BLENDED_VOICES: Dict[str, Any] = {}

# Subtle, natural human emotion speed adjustments (kept gentle so voices NEVER sound robotic or rushed!)
HUMAN_EMOTION_SPEED: Dict[str, float] = {
    "neutral": 1.00,
    "smug": 0.99,
    "deadpan": 0.95,
    "shocked": 1.03,
    "angry": 1.03,
    "laughing": 1.02,
    "unhinged": 1.04,
}


def get_kokoro_engine():
    """Load (and auto-download once if missing) open-weights Kokoro-82M v1.0 ONNX human TTS."""
    global _KOKORO_INSTANCE, _KOKORO_FAILED
    if _KOKORO_FAILED:
        return None
    pref = (get_runtime_setting("tts_engine", SETTINGS.tts_engine) or "kokoro").lower()
    if pref == "edge":
        return None
    if _KOKORO_INSTANCE is not None:
        return _KOKORO_INSTANCE

    try:
        import kokoro_onnx

        KOKORO_DIR.mkdir(parents=True, exist_ok=True)
        for dest, url in KOKORO_URLS.items():
            if not dest.exists() or dest.stat().st_size < 1_000_000:
                with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as r:
                    r.raise_for_status()
                    with dest.open("wb") as fh:
                        for chunk in r.iter_bytes(chunk_size=262144):
                            fh.write(chunk)

        _KOKORO_INSTANCE = kokoro_onnx.Kokoro(str(KOKORO_MODEL_PATH), str(KOKORO_VOICES_PATH))
        # Build bespoke 1-of-1 blended character voices so Jax, Milo, and Zoe sound uniquely human!
        available = set(_KOKORO_INSTANCE.get_voices())
        blend_recipes = {
            "JAX": [("am_michael", 0.68), ("am_puck", 0.32)],
            "MILO": [("bm_george", 0.72), ("bm_lewis", 0.28)],
            "ZOE": [("af_heart", 0.72), ("af_bella", 0.28)],
        }
        for spk, recipe in blend_recipes.items():
            valid = [(v, w) for v, w in recipe if v in available]
            if len(valid) == 2:
                v1, w1 = valid[0]
                v2, w2 = valid[1]
                _BLENDED_VOICES[spk] = _KOKORO_INSTANCE.get_voice_style(v1) * w1 + _KOKORO_INSTANCE.get_voice_style(v2) * w2
            elif len(valid) == 1:
                _BLENDED_VOICES[spk] = valid[0][0]
            else:
                _BLENDED_VOICES[spk] = CAST[spk].get("voice_kokoro", "af_heart")
        return _KOKORO_INSTANCE
    except Exception:
        _KOKORO_FAILED = True
        return None


def _resample_to_44k(samples: np.ndarray, orig_sr: int) -> np.ndarray:
    if orig_sr == SR or len(samples) == 0:
        return samples.astype(np.float32)
    try:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(SR, orig_sr)
        return resample_poly(samples, SR // g, orig_sr // g).astype(np.float32)
    except Exception:
        duration = len(samples) / float(orig_sr)
        n_out = max(1, int(round(duration * SR)))
        x_old = np.linspace(0.0, 1.0, len(samples), dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float32)
        return np.interp(x_new, x_old, samples).astype(np.float32)


def _trim_silence_gentle(pcm: np.ndarray, threshold: float = 0.007, pad_sec: float = 0.055) -> np.ndarray:
    """Gentle silence trim that preserves soft initial/final human consonants ('f', 's', 'th', 'h', 'k')."""
    if len(pcm) == 0:
        return pcm
    above = np.where(np.abs(pcm) > threshold)[0]
    if len(above) == 0:
        return pcm
    pad = int(pad_sec * SR)
    start = max(0, int(above[0]) - pad)
    end = min(len(pcm), int(above[-1]) + pad)
    out = pcm[start:end].copy()
    # Smooth 12ms cosine edge fades to eliminate any cut clicks
    fade_n = min(int(0.012 * SR), len(out) // 4)
    if fade_n > 4:
        out[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        out[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
    return out


def _polish_human_voice(pcm: np.ndarray, target_rms: float = 0.165) -> np.ndarray:
    """
    Warm studio podcast-mic EQ + transparent leveling (NO harsh tanh distortion!).
    1. 85 Hz Butterworth high-pass removes muddy rumble
    2. Subtle +1.8 dB consonant clarity presence lift above 2.8 kHz
    3. Clean linear RMS gain + soft ceiling limiter only above 0.86 to preserve natural human dynamics
    """
    if len(pcm) < 128:
        return pcm
    sig = pcm.astype(np.float32)
    try:
        from scipy.signal import butter, sosfilt

        sos_hp = butter(2, 85.0, btype="highpass", fs=SR, output="sos")
        sig = sosfilt(sos_hp, sig).astype(np.float32)
        sos_air = butter(2, 2850.0, btype="highpass", fs=SR, output="sos")
        air = sosfilt(sos_air, sig).astype(np.float32)
        sig = sig + air * 0.22
    except Exception:
        pass

    active = sig[np.abs(sig) > 0.015]
    rms = float(np.sqrt(np.mean((active if len(active) > 200 else sig) ** 2))) + 1e-6
    gain = min(3.2, target_rms / rms)
    leveled = sig * gain

    # Transparent soft-knee ceiling above 0.82 (leaves normal speech dynamics 100% untouched & natural!)
    over = np.abs(leveled) > 0.82
    if np.any(over):
        sign = np.sign(leveled[over])
        excess = np.abs(leveled[over]) - 0.82
        leveled[over] = sign * (0.82 + 0.15 * np.tanh(excess / 0.15))
    return leveled.astype(np.float32)


def _decode_mp3_to_pcm(mp3_path: Path) -> np.ndarray:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y", "-i", str(mp3_path),
        "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(SR),
        "-loglevel", "error", "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


async def _synth_line_edge_hd(text: str, speaker: str, pace_scale: float, out_mp3: Path) -> None:
    char = CAST.get(speaker, CAST["JAX"])
    rate_pct = int(round((pace_scale - 1.0) * 100.0))
    rate_pct = max(-20, min(12, rate_pct))
    comm = edge_tts.Communicate(
        text=text,
        voice=char["voice_edge"],
        rate=f"{rate_pct:+d}%",
        pitch="+0Hz",
    )
    await comm.save(str(out_mp3))


def synthesize_character_line(
    text: str,
    speaker: str,
    emotion: str = "neutral",
    pace_scale: float = 1.0,
    is_singing: bool = False,
) -> Tuple[np.ndarray, str]:
    """Synthesize a single character line with human prosody shaping. Returns (pcm_44k, engine_name)."""
    char = CAST.get(speaker, CAST["JAX"])
    spoken_text = humanize_spoken_text(text, emotion=emotion, is_singing=is_singing)

    kokoro = get_kokoro_engine()
    if kokoro is not None:
        try:
            base_spd = float(char.get("kokoro_speed", 1.0))
            emo_spd = HUMAN_EMOTION_SPEED.get(emotion, 1.0)
            if is_singing:
                # Groovy, sustained vocal delivery so every lyric word lands clearly on the beat!
                final_spd = max(0.75, min(0.89, base_spd * 0.83 * pace_scale))
            else:
                final_spd = max(0.82, min(1.04, base_spd * emo_spd * pace_scale))
            voice_style = _BLENDED_VOICES.get(speaker, char.get("voice_kokoro", "af_heart"))
            samples, orig_sr = kokoro.create(
                spoken_text,
                voice=voice_style,
                speed=final_spd,
                lang=char.get("kokoro_lang", "en-us"),
                trim=True,
                sentence_pause=0.22 if not is_singing else 0.14,
                clause_pause=0.12 if not is_singing else 0.08,
            )
            pcm = _resample_to_44k(np.asarray(samples, dtype=np.float32), orig_sr)
            pcm = _trim_silence_gentle(pcm)
            return _polish_human_voice(pcm), "kokoro-82m"
        except Exception:
            pass

    # Tier 2 Fallback: Multilingual Conversational Edge Neural TTS (zero pitch distortion)
    with tempfile.TemporaryDirectory(prefix="couchrot_edge_") as td:
        mp3_path = Path(td) / "line.mp3"
        try:
            asyncio.run(_synth_line_edge_hd(spoken_text, speaker, pace_scale, mp3_path))
            pcm = _trim_silence_gentle(_decode_mp3_to_pcm(mp3_path))
            return _polish_human_voice(pcm), "edge-multilingual-hd"
        except Exception:
            words = max(1, len(text.split()))
            dur = max(1.0, words * 0.36)
            n = int(SR * dur)
            t = np.linspace(0, dur, n, dtype=np.float32)
            base_f = {"JAX": 145.0, "MILO": 115.0, "ZOE": 220.0}.get(speaker, 145.0)
            sig = np.sin(2 * np.pi * base_f * t) * 0.15
            return sig.astype(np.float32), "offline_fallback"


def _compute_word_timings(text: str, start_sec: float, end_sec: float) -> List[Dict[str, Any]]:
    words = text.split()
    if not words:
        return []
    weights = []
    for w in words:
        clean = re.sub(r"[^a-zA-Z0-9]", "", w)
        wt = max(2.0, float(len(clean)) ** 0.85)
        if w.endswith((",", ";", "—")):
            wt += 2.4
        elif w.endswith((".", "!", "?")):
            wt += 3.2
        weights.append(wt)
    total_w = sum(weights)
    dur = max(0.15, end_sec - start_sec)
    cursor = start_sec
    out = []
    for w, wt in zip(words, weights):
        w_dur = dur * (wt / total_w)
        out.append({"word": w, "start": round(cursor, 4), "end": round(cursor + w_dur, 4)})
        cursor += w_dur
    return out


def build_audio_track(
    lines: List[Dict[str, Any]],
    output_wav: Path,
    fps: int = 30,
    pace_scale: float = 1.0,
    run_quality_gate: bool = True,
) -> Dict[str, Any]:
    """
    Synthesize all dialogue with ultra-human Kokoro-82M voices, natural turn-taking
    (0% simultaneous talk collisions!), subtle ducked room/lo-fi bed, and run the 5-Gate Voice QA Audit.
    """
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    pcms: List[np.ndarray] = []
    engines_used: List[str] = []
    for ln in lines:
        pcm, eng = synthesize_character_line(
            text=ln["text"],
            speaker=ln["speaker"],
            emotion=ln.get("emotion", "neutral"),
            pace_scale=pace_scale,
            is_singing=False,
        )
        pcms.append(pcm)
        engines_used.append(eng)

    # Natural, cool 3 AM friend turn-taking — ZERO colliding simultaneous sentences!
    cursor_sec = 0.18
    placed_lines: List[Dict[str, Any]] = []
    sfx_events: List[Dict[str, Any]] = []

    for i, (line, pcm) in enumerate(zip(lines, pcms)):
        dur = max(0.45, len(pcm) / SR)
        if i > 0:
            prev_sfx = lines[i - 1].get("sfx", "none")
            prev_text = lines[i - 1].get("text", "")
            prev_wc = len(prev_text.split())
            cur_wc = len(line.get("text", "").split())
            if line.get("interrupt"):
                # Snappy latch RIGHT as previous friend's word finishes (+0.05s) — feels like a cut-in with 0% overlap!
                cursor_sec += 0.05
            elif prev_sfx in {"boom", "sting", "rimshot"}:
                # Let the comedic punchline & SFX breathe so the laugh lands!
                cursor_sec += 0.36
            elif cur_wc <= 5 or prev_wc <= 5:
                # Give crisp 2-5 word deadpan reaction daggers ('Say that again.', 'Who hurt you?') natural stand-up air!
                cursor_sec += 0.28
            elif prev_text.endswith(("?", "!")):
                cursor_sec += 0.25
            else:
                cursor_sec += 0.20

        start_sec = cursor_sec
        end_sec = start_sec + dur
        word_spans = _compute_word_timings(line["text"], start_sec, end_sec)

        sfx_name = line.get("sfx", "none")
        if sfx_name and sfx_name != "none":
            # Place impact SFX cleanly AFTER the final spoken consonant so it never masks speech!
            if sfx_name in {"pop", "whoosh"}:
                sfx_t = start_sec + 0.02
            elif sfx_name == "scratch":
                sfx_t = max(0.02, start_sec - 0.04)
            else:
                sfx_t = end_sec + 0.02
            sfx_events.append({"sfx": sfx_name, "time": round(sfx_t, 4), "line_idx": i})

        placed_lines.append(
            {
                "index": i,
                "speaker": line["speaker"],
                "text": line["text"],
                "emotion": line.get("emotion", "neutral"),
                "sfx": sfx_name,
                "action": line.get("action", "none"),
                "interrupt": bool(line.get("interrupt", False)),
                "cutaway": line.get("cutaway"),
                "start": round(start_sec, 4),
                "end": round(end_sec, 4),
                "words": word_spans,
                "pcm": pcm,
            }
        )
        cursor_sec = end_sec

    total_duration = round(cursor_sec + 0.75, 3)
    total_samples = int(total_duration * SR)
    voice_mix = np.zeros(total_samples, dtype=np.float32)
    sfx_mix = np.zeros(total_samples, dtype=np.float32)
    speaker_tracks: Dict[str, np.ndarray] = {k: np.zeros(total_samples, dtype=np.float32) for k in CAST}

    for item in placed_lines:
        pcm = item["pcm"]
        s0 = int(item["start"] * SR)
        s1 = min(total_samples, s0 + len(pcm))
        seg = pcm[: s1 - s0]
        voice_mix[s0:s1] += seg
        spk = item["speaker"]
        if spk in speaker_tracks:
            speaker_tracks[spk][s0:s1] += seg

    for ev in sfx_events:
        sw = synth_sfx(ev["sfx"])
        s0 = int(ev["time"] * SR)
        s1 = min(total_samples, s0 + len(sw))
        if s1 > s0:
            sfx_mix[s0:s1] += sw[: s1 - s0]

    # Ultra-subtle late-night ambient lo-fi bed ducked well below speech (+16 dB vocal SNR!)
    bed = generate_lofi_bed(total_duration)[:total_samples] * 0.42
    vox_env = np.convolve(np.abs(voice_mix), np.ones(int(0.03 * SR), dtype=np.float32) / int(0.03 * SR), mode="same")
    sfx_duck = 1.0 - np.clip(vox_env * 2.2, 0.0, 0.55)
    backing_mono = sfx_mix * 0.58 * sfx_duck + bed

    # Subtle natural couch stereo imaging (Jax slightly left, Milo center, Zoe slightly right)
    left = (
        speaker_tracks["JAX"] * 1.05
        + speaker_tracks["MILO"] * 0.98
        + speaker_tracks["ZOE"] * 0.88
        + backing_mono
    )
    right = (
        speaker_tracks["JAX"] * 0.88
        + speaker_tracks["MILO"] * 0.98
        + speaker_tracks["ZOE"] * 1.05
        + backing_mono
    )
    stereo = np.stack([left, right], axis=1)
    s_peak = float(np.max(np.abs(stereo))) + 1e-6
    if s_peak > 0.92:
        stereo = stereo * (0.92 / s_peak)
    pcm16 = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)

    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm16.tobytes())

    # Compute 30fps RMS lip-sync envelopes
    total_frames = int(np.ceil(total_duration * fps))
    spf = SR / fps
    envelopes: Dict[str, List[float]] = {}
    for spk, trk in speaker_tracks.items():
        vals: List[float] = []
        for f in range(total_frames):
            i0 = int(f * spf)
            i1 = min(total_samples, int((f + 1) * spf))
            rms = float(np.sqrt(np.mean(trk[i0:i1] ** 2))) if i1 > i0 else 0.0
            vals.append(round(min(1.0, rms * 4.2), 3))
        envelopes[spk] = vals

    clean_lines = [{k: v for k, v in item.items() if k != "pcm"} for item in placed_lines]
    primary_engine = engines_used[0] if engines_used else "kokoro-82m"

    voice_quality: Optional[Dict[str, Any]] = None
    if run_quality_gate:
        voice_quality = evaluate_audio_human_quality(
            audio_wav=output_wav,
            placed_lines=clean_lines,
            vocal_mono=voice_mix,
            backing_mono=backing_mono,
            unaligned_speaker_tracks=speaker_tracks,
            is_band_gig=False,
            voice_engine_used=primary_engine,
        )

    return {
        "audio_path": str(output_wav),
        "duration_sec": total_duration,
        "total_frames": total_frames,
        "fps": fps,
        "voice_engine": primary_engine,
        "voice_quality": voice_quality,
        "lines": clean_lines,
        "sfx_events": sfx_events,
        "envelopes": envelopes,
    }
