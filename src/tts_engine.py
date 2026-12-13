"""
High-Energy Human Voice Engine: Microsoft Multilingual v2 HD Neural Actors (`edge-tts` $0/mo)
+ Lively Kokoro-82M Offline Fallback + Broadcast Podcast Mic EQ + Subtle Audience Laugh Layer.
"""

from __future__ import annotations

import asyncio
import re
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import edge_tts
import httpx
import imageio_ffmpeg
import numpy as np

from .audience_engine import build_audience_laugh_bed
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

# Expressive human actor delivery profiles (rate % & vocal energy volume % — +0Hz preserves zero-artifact Multilingual HD!)
EDGE_EMOTION_ACTING: Dict[str, Tuple[int, int]] = {
    "unhinged": (9, 14),
    "angry": (8, 15),
    "shocked": (7, 12),
    "laughing": (7, 10),
    "smug": (4, 5),
    "neutral": (4, 3),
    "deadpan": (0, 1),
}

KOKORO_EMOTION_SPEED: Dict[str, float] = {
    "unhinged": 1.13,
    "angry": 1.11,
    "shocked": 1.10,
    "laughing": 1.09,
    "smug": 1.05,
    "neutral": 1.05,
    "deadpan": 1.01,
}


def get_kokoro_engine():
    """Lazy loader for offline backup Kokoro-82M v1.0 ONNX engine."""
    global _KOKORO_INSTANCE, _KOKORO_FAILED
    if _KOKORO_FAILED:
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


def _trim_silence_gentle(pcm: np.ndarray, threshold: float = 0.007, pad_sec: float = 0.048) -> np.ndarray:
    """Gentle silence trim preserving soft initial/final human consonants ('f', 's', 'th', 'h', 'k')."""
    if len(pcm) == 0:
        return pcm
    above = np.where(np.abs(pcm) > threshold)[0]
    if len(above) == 0:
        return pcm
    pad = int(pad_sec * SR)
    start = max(0, int(above[0]) - pad)
    end = min(len(pcm), int(above[-1]) + pad)
    out = pcm[start:end].copy()
    fade_n = min(int(0.010 * SR), len(out) // 4)
    if fade_n > 4:
        out[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        out[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
    return out


def _polish_human_voice(pcm: np.ndarray, target_rms: float = 0.185, hype_boost: float = 1.0) -> np.ndarray:
    """
    Warm Adult-Swim / Broadcast Podcast Booth EQ + transparent energy dynamics (ZERO metallic distortion!):
    1. 80 Hz Butterworth high-pass removes sub rumble
    2. Subtle warm chest presence (165-340 Hz) so young voices sound rich & punchy on phone speakers
    3. Crisp +2.1 dB air & consonant sparkle (>3.0 kHz)
    4. Clean linear RMS gain + transparent soft ceiling only above 0.84
    """
    if len(pcm) < 128:
        return pcm
    sig = pcm.astype(np.float32)
    try:
        from scipy.signal import butter, sosfilt

        sos_hp = butter(2, 80.0, btype="highpass", fs=SR, output="sos")
        sig = sosfilt(sos_hp, sig).astype(np.float32)

        sos_warm = butter(2, [160.0, 340.0], btype="bandpass", fs=SR, output="sos")
        warm = sosfilt(sos_warm, sig).astype(np.float32)

        sos_air = butter(2, 3000.0, btype="highpass", fs=SR, output="sos")
        air = sosfilt(sos_air, sig).astype(np.float32)

        sig = sig + warm * 0.16 + air * 0.24
    except Exception:
        pass

    active = sig[np.abs(sig) > 0.015]
    rms = float(np.sqrt(np.mean((active if len(active) > 200 else sig) ** 2))) + 1e-6
    gain = min(3.4, (target_rms * hype_boost) / rms)
    leveled = sig * gain

    over = np.abs(leveled) > 0.84
    if np.any(over):
        sign = np.sign(leveled[over])
        excess = np.abs(leveled[over]) - 0.84
        leveled[over] = sign * (0.84 + 0.13 * np.tanh(excess / 0.13))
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


async def _synth_line_edge_hd(
    text: str,
    speaker: str,
    emotion: str,
    pace_scale: float,
    is_singing: bool,
    out_mp3: Path,
) -> None:
    char = CAST.get(speaker, CAST["JAX"])
    emo_rate, emo_vol = EDGE_EMOTION_ACTING.get(emotion, (6, 2))
    # Character base charisma offset (Jax slightly punchier, Milo crisply measured)
    char_rate_bias = {"JAX": 3, "MILO": 0, "ZOE": 2}.get(speaker, 0)
    if is_singing:
        # Punchy live-concert cadence (energetic & loud, yet crisp enough for every comedy lyric to land!)
        raw_rate = -1 + char_rate_bias + int(round((pace_scale - 1.0) * 100.0))
        vol_pct = min(20, max(8, emo_vol + 6))
    else:
        raw_rate = emo_rate + char_rate_bias + int(round((pace_scale - 1.0) * 100.0))
        vol_pct = emo_vol

    rate_pct = max(-14, min(20, raw_rate))
    comm = edge_tts.Communicate(
        text=text,
        voice=char["voice_edge"],
        rate=f"{rate_pct:+d}%",
        volume=f"{vol_pct:+d}%",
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
    """
    Synthesize an energetic, expressive human character line.
    Primary: Microsoft Multilingual v2 HD Neural Actors ($0/mo, zero INT8 metallic buzz).
    Offline Fallback: Lively Kokoro-82M (`am_puck`, `bm_fable`, `af_bella`).
    """
    char = CAST.get(speaker, CAST["JAX"])
    spoken_text = humanize_spoken_text(text, emotion=emotion, is_singing=is_singing)
    pref = (get_runtime_setting("tts_engine", SETTINGS.tts_engine) or "edge_hd").lower()
    hype = 1.08 if (is_singing or emotion in {"unhinged", "angry", "shocked"}) else 1.0

    # Tier 1: High-Energy Multilingual v2 HD Neural Actors (unless user explicitly forces local kokoro)
    if pref != "kokoro":
        with tempfile.TemporaryDirectory(prefix="couchrot_edge_") as td:
            mp3_path = Path(td) / "line.mp3"
            for attempt in range(3):
                try:
                    asyncio.run(_synth_line_edge_hd(spoken_text, speaker, emotion, pace_scale, is_singing, mp3_path))
                    if mp3_path.exists() and mp3_path.stat().st_size > 800:
                        pcm = _trim_silence_gentle(_decode_mp3_to_pcm(mp3_path))
                        return _polish_human_voice(pcm, hype_boost=hype), "edge-multilingual-hd"
                except Exception:
                    if attempt < 2:
                        time.sleep(0.45 * (attempt + 1))

    # Tier 2: Offline Lively Kokoro-82M Actor Fallback (am_puck / bm_fable / af_bella)
    kokoro = get_kokoro_engine()
    if kokoro is not None:
        try:
            base_spd = float(char.get("kokoro_speed", 1.08))
            emo_spd = KOKORO_EMOTION_SPEED.get(emotion, 1.06)
            final_spd = max(0.95, min(1.18, (base_spd * 0.5 + emo_spd * 0.5) * pace_scale))
            samples, orig_sr = kokoro.create(
                spoken_text,
                voice=char.get("voice_kokoro", "am_puck"),
                speed=final_spd,
                lang=char.get("kokoro_lang", "en-us"),
                trim=True,
                sentence_pause=0.16 if not is_singing else 0.08,
                clause_pause=0.09 if not is_singing else 0.05,
            )
            pcm = _resample_to_44k(np.asarray(samples, dtype=np.float32), orig_sr)
            pcm = _trim_silence_gentle(pcm)
            return _polish_human_voice(pcm, hype_boost=hype), "kokoro-82m"
        except Exception:
            pass

    # Emergency Offline Sine Fallback (will be rejected by Voice Quality Gate)
    words = max(1, len(text.split()))
    dur = max(1.0, words * 0.34)
    n = int(SR * dur)
    t = np.linspace(0, dur, n, dtype=np.float32)
    base_f = {"JAX": 145.0, "MILO": 115.0, "ZOE": 220.0}.get(speaker, 145.0)
    return (np.sin(2 * np.pi * base_f * t) * 0.15).astype(np.float32), "offline_fallback"


def synthesize_lines_batch(
    specs: List[Tuple[str, str, str]],
    pace_scale: float = 1.0,
    is_singing: bool = False,
) -> List[Tuple[np.ndarray, str]]:
    """
    Fast concurrent synthesis of all lines in an episode via asyncio.Semaphore(4).
    Cuts Edge Multilingual HD synthesis time ~3.5x while preserving automatic per-line retry & Kokoro fallback.
    """
    pref = (get_runtime_setting("tts_engine", SETTINGS.tts_engine) or "edge_hd").lower()
    if pref == "kokoro" or not specs:
        return [
            synthesize_character_line(t, spk, emo, pace_scale=pace_scale, is_singing=is_singing)
            for t, spk, emo in specs
        ]

    with tempfile.TemporaryDirectory(prefix="couchrot_batch_") as td:
        td_path = Path(td)

        async def _run_all() -> List[Optional[Path]]:
            sem = asyncio.Semaphore(4)

            async def _one(idx: int, raw_text: str, spk: str, emo: str) -> Optional[Path]:
                spoken = humanize_spoken_text(raw_text, emotion=emo, is_singing=is_singing)
                mp3_p = td_path / f"ln_{idx}.mp3"
                async with sem:
                    for attempt in range(3):
                        try:
                            await _synth_line_edge_hd(spoken, spk, emo, pace_scale, is_singing, mp3_p)
                            if mp3_p.exists() and mp3_p.stat().st_size > 800:
                                return mp3_p
                        except Exception:
                            if attempt < 2:
                                await asyncio.sleep(0.45 * (attempt + 1))
                return None

            return await asyncio.gather(
                *[_one(i, t, spk, emo) for i, (t, spk, emo) in enumerate(specs)]
            )

        mp3_paths = asyncio.run(_run_all())
        results: List[Tuple[np.ndarray, str]] = []
        for (raw_text, spk, emo), mp3_p in zip(specs, mp3_paths):
            hype = 1.08 if (is_singing or emo in {"unhinged", "angry", "shocked"}) else 1.0
            if mp3_p is not None:
                try:
                    pcm = _trim_silence_gentle(_decode_mp3_to_pcm(mp3_p))
                    results.append((_polish_human_voice(pcm, hype_boost=hype), "edge-multilingual-hd"))
                    continue
                except Exception:
                    pass
            # Clean fallback for any single failed line
            results.append(synthesize_character_line(raw_text, spk, emo, pace_scale=pace_scale, is_singing=is_singing))
        return results


def _compute_word_timings(text: str, start_sec: float, end_sec: float) -> List[Dict[str, Any]]:
    words = text.split()
    if not words:
        return []
    weights = []
    for w in words:
        clean = re.sub(r"[^a-zA-Z0-9]", "", w)
        wt = max(2.0, float(len(clean)) ** 0.85)
        if w.endswith((",", ";", "—")):
            wt += 2.2
        elif w.endswith((".", "!", "?")):
            wt += 3.0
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
    Synthesize energetic human dialogue, zero-overlap comedic turn-taking, subtle ducked
    comedy-cellar audience laughs on punchlines, warm room bed, and run the 5-Gate Voice QA Audit.
    """
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    batch_specs = [(ln["text"], ln["speaker"], ln.get("emotion", "neutral")) for ln in lines]
    synth_res = synthesize_lines_batch(batch_specs, pace_scale=pace_scale, is_singing=False)
    pcms: List[np.ndarray] = [r[0] for r in synth_res]
    engines_used: List[str] = [r[1] for r in synth_res]

    # Snappy, energetic 3 AM friend turn-taking — ZERO colliding simultaneous sentences!
    cursor_sec = 0.16
    placed_lines: List[Dict[str, Any]] = []
    sfx_events: List[Dict[str, Any]] = []

    for i, (line, pcm) in enumerate(zip(lines, pcms)):
        dur = max(0.42, len(pcm) / SR)
        if i > 0:
            prev_sfx = lines[i - 1].get("sfx", "none")
            prev_text = lines[i - 1].get("text", "")
            prev_wc = len(prev_text.split())
            cur_wc = len(line.get("text", "").split())
            if line.get("interrupt"):
                cursor_sec += 0.05
            elif prev_sfx in {"boom", "sting", "rimshot"}:
                # Let punchline SFX & subtle background audience chuckle breathe!
                cursor_sec += 0.44
            elif cur_wc <= 5 or prev_wc <= 5:
                cursor_sec += 0.26
            elif prev_text.endswith(("?", "!")):
                cursor_sec += 0.22
            else:
                cursor_sec += 0.17

        start_sec = cursor_sec
        end_sec = start_sec + dur
        word_spans = _compute_word_timings(line["text"], start_sec, end_sec)

        sfx_name = line.get("sfx", "none")
        if sfx_name and sfx_name != "none":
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

    # Extra 1.35s tail so the closing knockout punchline's subtle audience laugh breathes naturally!
    total_duration = round(cursor_sec + 1.35, 3)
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

    # Subtle ambient lo-fi bed + warm ducked background comedy-club audience laughs on funny punchlines!
    bed = generate_lofi_bed(total_duration)[:total_samples] * 0.38
    vox_env = np.convolve(np.abs(voice_mix), np.ones(int(0.03 * SR), dtype=np.float32) / int(0.03 * SR), mode="same")
    sfx_duck = 1.0 - np.clip(vox_env * 2.2, 0.0, 0.55)
    sfx_bed = sfx_mix * 0.56 * sfx_duck + bed

    clean_lines = [{k: v for k, v in item.items() if k != "pcm"} for item in placed_lines]
    aud_l, aud_r, laugh_events = build_audience_laugh_bed(clean_lines, total_samples, voice_mix, is_band_gig=False)
    backing_mono = sfx_bed + 0.5 * (aud_l + aud_r)

    # Natural couch stereo imaging (Jax slightly left, Milo center, Zoe slightly right)
    left = (
        speaker_tracks["JAX"] * 1.06
        + speaker_tracks["MILO"] * 0.99
        + speaker_tracks["ZOE"] * 0.89
        + sfx_bed
        + aud_l
    )
    right = (
        speaker_tracks["JAX"] * 0.89
        + speaker_tracks["MILO"] * 0.99
        + speaker_tracks["ZOE"] * 1.06
        + sfx_bed
        + aud_r
    )
    stereo = np.nan_to_num(np.stack([left, right], axis=1), nan=0.0, posinf=0.92, neginf=-0.92)
    s_peak = float(np.max(np.abs(stereo))) + 1e-6
    if s_peak > 0.92:
        stereo = stereo * (0.92 / s_peak)
    pcm16 = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)

    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm16.tobytes())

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

    primary_engine = engines_used[0] if engines_used else "edge-multilingual-hd"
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
        "audience_laughs": laugh_events,
        "envelopes": envelopes,
    }
