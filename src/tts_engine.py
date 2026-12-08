"""Free Expressive Neural TTS (edge-tts) + Snappy Banter Audio Mixer & Lip-Sync Envelope Builder."""

from __future__ import annotations

import asyncio
import re
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple

import edge_tts
import imageio_ffmpeg
import numpy as np

from .config import CAST
from .sfx_engine import SR, generate_lofi_bed, synth_sfx

# Emotion-driven voice expression modulation for edge-tts
EMOTION_MODS: Dict[str, Tuple[int, int]] = {
    # (rate_delta_pct, pitch_delta_hz)
    "neutral": (0, 0),
    "smug": (2, 1),
    "deadpan": (-4, -3),
    "shocked": (7, 5),
    "angry": (10, 4),
    "laughing": (6, 4),
    "unhinged": (11, 6),
}


def _parse_signed_int(val: str) -> int:
    m = re.search(r"([+-]?\d+)", val or "0")
    return int(m.group(1)) if m else 0


def _decode_mp3_to_pcm(mp3_path: Path) -> np.ndarray:
    """Decode MP3 bytes to 44.1kHz float32 mono PCM using bundled imageio-ffmpeg."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(mp3_path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(SR),
        "-loglevel",
        "error",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _trim_silence(pcm: np.ndarray, threshold: float = 0.015, pad_sec: float = 0.03) -> np.ndarray:
    if len(pcm) == 0:
        return pcm
    above = np.where(np.abs(pcm) > threshold)[0]
    if len(above) == 0:
        return pcm
    pad = int(pad_sec * SR)
    start = max(0, int(above[0]) - pad)
    end = min(len(pcm), int(above[-1]) + pad)
    return pcm[start:end]


def _normalize_voice(pcm: np.ndarray, target_rms: float = 0.19) -> np.ndarray:
    if len(pcm) == 0:
        return pcm
    rms = float(np.sqrt(np.mean(pcm ** 2))) + 1e-6
    gain = min(4.0, target_rms / rms)
    # Soft saturation compressor so voices sound warm and punchy like a podcast mic
    boosted = pcm * gain
    return np.tanh(boosted * 1.15) * 0.82


async def _synth_line_edge(text: str, speaker: str, emotion: str, out_mp3: Path) -> None:
    char = CAST.get(speaker, CAST["JAX"])
    base_rate = _parse_signed_int(char["voice_rate"])
    base_pitch = _parse_signed_int(char["voice_pitch"])
    dr, dp = EMOTION_MODS.get(emotion, (0, 0))

    rate_val = max(-25, min(35, base_rate + dr))
    pitch_val = max(-15, min(15, base_pitch + dp))
    rate_str = f"{rate_val:+d}%"
    pitch_str = f"{pitch_val:+d}Hz"

    comm = edge_tts.Communicate(
        text=text,
        voice=char["voice_edge"],
        rate=rate_str,
        pitch=pitch_str,
    )
    await comm.save(str(out_mp3))


def _offline_fallback_voice(text: str, speaker: str) -> np.ndarray:
    """Emergency zero-network speech-rhythm synth if edge-tts is completely offline."""
    words = max(1, len(text.split()))
    dur = max(0.8, words * 0.28)
    n = int(SR * dur)
    t = np.linspace(0, dur, n, dtype=np.float32)
    base_f = {"JAX": 155.0, "MILO": 118.0, "ZOE": 235.0}.get(speaker, 150.0)
    syllables = 0.5 + 0.5 * np.sin(2 * np.pi * 4.5 * t)
    wave_sig = (np.sin(2 * np.pi * base_f * t) + 0.4 * np.sin(4 * np.pi * base_f * t)) * syllables * 0.18
    return wave_sig.astype(np.float32)


def _compute_word_timings(text: str, start_sec: float, end_sec: float) -> List[Dict[str, Any]]:
    """Estimate accurate word-by-word spans weighted by spoken character/punctuation duration."""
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


async def _synthesize_all_lines(lines: List[Dict[str, Any]], tmp_dir: Path) -> List[np.ndarray]:
    async def one(idx: int, line: Dict[str, Any]) -> np.ndarray:
        mp3_path = tmp_dir / f"line_{idx:02d}.mp3"
        try:
            await _synth_line_edge(line["text"], line["speaker"], line.get("emotion", "neutral"), mp3_path)
            pcm = _decode_mp3_to_pcm(mp3_path)
            pcm = _trim_silence(pcm)
            return _normalize_voice(pcm)
        except Exception:
            return _offline_fallback_voice(line["text"], line["speaker"])

    tasks = [one(i, line) for i, line in enumerate(lines)]
    return await asyncio.gather(*tasks)


def build_audio_track(
    lines: List[Dict[str, Any]],
    output_wav: Path,
    fps: int = 30,
) -> Dict[str, Any]:
    """Synthesize all dialogue, tighten banter gaps, mix SFX & lo-fi bed, and return rich animation timeline."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="couchrot_tts_") as td:
        tmp_dir = Path(td)
        pcms = asyncio.run(_synthesize_all_lines(lines, tmp_dir))

    # Place lines on master timeline with snappy real-friend banter pacing
    cursor_sec = 0.14  # Instant cold open!
    placed_lines: List[Dict[str, Any]] = []
    sfx_events: List[Dict[str, Any]] = []

    for i, (line, pcm) in enumerate(zip(lines, pcms)):
        dur = max(0.35, len(pcm) / SR)
        if i > 0:
            if line.get("interrupt"):
                # Snappy overlap when a friend cuts in!
                cursor_sec = max(0.2, cursor_sec - 0.08)
            else:
                # Tight conversational pause (0.11s normal, 0.22s if previous had a dramatic boom/sting)
                prev_sfx = lines[i - 1].get("sfx", "none")
                gap = 0.24 if prev_sfx in {"boom", "sting", "rimshot"} else 0.10
                cursor_sec += gap

        start_sec = cursor_sec
        end_sec = start_sec + dur
        word_spans = _compute_word_timings(line["text"], start_sec, end_sec)

        sfx_name = line.get("sfx", "none")
        if sfx_name and sfx_name != "none":
            # Place comedic impact SFX right at punchline end (or start for scratch/pop/whoosh)
            if sfx_name in {"scratch", "pop", "whoosh"}:
                sfx_t = start_sec + 0.03
            else:
                sfx_t = max(start_sec + 0.15, end_sec - 0.12)
            sfx_events.append({"sfx": sfx_name, "time": round(sfx_t, 4), "line_idx": i})

        placed_lines.append(
            {
                "index": i,
                "speaker": line["speaker"],
                "text": line["text"],
                "emotion": line.get("emotion", "neutral"),
                "sfx": sfx_name,
                "interrupt": bool(line.get("interrupt", False)),
                "cutaway": line.get("cutaway"),
                "start": round(start_sec, 4),
                "end": round(end_sec, 4),
                "words": word_spans,
                "pcm": pcm,
            }
        )
        cursor_sec = end_sec

    total_duration = round(cursor_sec + 0.65, 3)
    total_samples = int(total_duration * SR)
    voice_mix = np.zeros(total_samples, dtype=np.float32)
    sfx_mix = np.zeros(total_samples, dtype=np.float32)

    # Track per-speaker isolated audio so lip-sync RMS is 100% accurate even during overlaps
    speaker_tracks: Dict[str, np.ndarray] = {
        k: np.zeros(total_samples, dtype=np.float32) for k in CAST
    }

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

    # Subtle late-night lo-fi bed ducked underneath voices
    bed = generate_lofi_bed(total_duration)[:total_samples]
    master = voice_mix * 0.94 + sfx_mix * 0.72 + bed * 0.65
    # Gentle mastering limiter
    peak = float(np.max(np.abs(master))) + 1e-6
    if peak > 0.94:
        master = np.tanh(master * (0.94 / peak) * 1.1) * 0.94

    # Write 16-bit stereo WAV (subtle stereo placement: Jax slightly left, Milo center, Zoe slightly right!)
    left = (
        speaker_tracks["JAX"] * 1.06
        + speaker_tracks["MILO"] * 0.94
        + speaker_tracks["ZOE"] * 0.84
        + sfx_mix * 0.72
        + bed * 0.65
    )
    right = (
        speaker_tracks["JAX"] * 0.84
        + speaker_tracks["MILO"] * 0.94
        + speaker_tracks["ZOE"] * 1.06
        + sfx_mix * 0.72
        + bed * 0.65
    )
    stereo = np.stack([left, right], axis=1)
    s_peak = float(np.max(np.abs(stereo))) + 1e-6
    if s_peak > 0.95:
        stereo = stereo * (0.95 / s_peak)
    pcm16 = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)

    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm16.tobytes())

    # Compute per-frame (30fps) RMS lip-sync envelope for each character (0.0 to 1.0)
    total_frames = int(np.ceil(total_duration * fps))
    spf = SR / fps
    envelopes: Dict[str, List[float]] = {}
    for spk, trk in speaker_tracks.items():
        vals: List[float] = []
        for f in range(total_frames):
            i0 = int(f * spf)
            i1 = min(total_samples, int((f + 1) * spf))
            if i1 <= i0:
                vals.append(0.0)
            else:
                rms = float(np.sqrt(np.mean(trk[i0:i1] ** 2)))
                vals.append(round(min(1.0, rms * 3.8), 3))
        envelopes[spk] = vals

    # Strip heavy PCM arrays from returned timeline metadata
    clean_lines = [{k: v for k, v in item.items() if k != "pcm"} for item in placed_lines]

    return {
        "audio_path": str(output_wav),
        "duration_sec": total_duration,
        "total_frames": total_frames,
        "fps": fps,
        "lines": clean_lines,
        "sfx_events": sfx_events,
        "envelopes": envelopes,
    }
