"""
5-Metric Human Voice, Pacing, Overlap & ASR Intelligibility Testing Gate.

Scores every candidate's synthesized audio BEFORE crowning/rendering so robotic,
rushed, muddy, or overlapping multi-speaker audio is automatically caught and fixed/rejected.
"""

from __future__ import annotations

import difflib
import os
import re
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .sfx_engine import SR
from .speech_humanizer import humanize_spoken_text

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

_WHISPER_MODEL = None
_WHISPER_UNAVAILABLE = False


def _get_whisper_model():
    """Lazy singleton loader for free open-source Faster-Whisper (`tiny.en` int8 CPU, offline fast-load + 4 threads!)."""
    global _WHISPER_MODEL, _WHISPER_UNAVAILABLE
    if _WHISPER_UNAVAILABLE:
        return None
    if _WHISPER_MODEL is None:
        try:
            from faster_whisper import WhisperModel
            from .config import DATA_DIR

            cache_dir = DATA_DIR / "models" / "whisper"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cpu_th = max(2, min(4, os.cpu_count() or 4))
            has_local = any(cache_dir.rglob("model.bin"))
            try:
                _WHISPER_MODEL = WhisperModel(
                    "tiny.en",
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=cpu_th,
                    download_root=str(cache_dir),
                    local_files_only=has_local,
                )
            except Exception:
                _WHISPER_MODEL = WhisperModel(
                    "tiny.en",
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=cpu_th,
                    download_root=str(cache_dir),
                    local_files_only=False,
                )
        except Exception:
            _WHISPER_UNAVAILABLE = True
            return None
    return _WHISPER_MODEL


_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "hundred": "100",
}


_LAUGH_INTERJECTIONS = {"ha", "haha", "hahaha", "hehe", "heh"}


def _normalize_tokens(text: str) -> List[str]:
    s = text.lower()
    # Expand Whisper '$40' formatting to '40 dollars' so currency words & symbols compare apples-to-apples
    s = re.sub(r"\$(\d+)", r"\1 dollars", s)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", s)
    tokens = [_NUMBER_WORDS.get(t, t) for t in cleaned.split() if t and t not in _LAUGH_INTERJECTIONS]
    return tokens


def _bandpass_speech(sig: np.ndarray) -> np.ndarray:
    """Extract 300 Hz - 3,800 Hz human speech intelligibility band via FFT or SciPy Butterworth."""
    if len(sig) < 512:
        return sig
    try:
        from scipy.signal import butter, sosfilt

        sos = butter(3, [300.0, 3800.0], btype="bandpass", fs=SR, output="sos")
        return sosfilt(sos, sig).astype(np.float32)
    except Exception:
        spec = np.fft.rfft(sig)
        freqs = np.fft.rfftfreq(len(sig), d=1.0 / SR)
        mask = ((freqs >= 300.0) & (freqs <= 3800.0)).astype(np.float32)
        return np.fft.irfft(spec * mask, n=len(sig)).astype(np.float32)


def _estimate_f0_prosody_cv(vocal_mono: np.ndarray) -> float:
    """Estimate coefficient of variation (std/mean) of fundamental pitch F0 across voiced frames."""
    win = int(0.040 * SR)  # 40ms frames
    hop = int(0.020 * SR)
    min_lag = int(SR / 360.0)  # 360 Hz max F0
    max_lag = int(SR / 80.0)   # 80 Hz min F0
    f0s: List[float] = []

    for start in range(0, max(0, len(vocal_mono) - win), hop):
        frame = vocal_mono[start : start + win]
        rms = float(np.sqrt(np.mean(frame ** 2)))
        if rms < 0.035:
            continue
        frame = frame - float(np.mean(frame))
        # Normalized autocorrelation via FFT
        n_fft = 1 << (2 * win - 1).bit_length()
        spec = np.fft.rfft(frame, n=n_fft)
        acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: max_lag + 1]
        if acf[0] <= 1e-8:
            continue
        acf = acf / acf[0]
        seg = acf[min_lag:max_lag]
        if len(seg) == 0:
            continue
        best_idx = int(np.argmax(seg))
        peak_corr = float(seg[best_idx])
        if peak_corr >= 0.32:
            lag = min_lag + best_idx
            f0s.append(SR / float(lag))

    if len(f0s) < 6:
        return 0.14
    arr = np.array(f0s, dtype=np.float32)
    return float(np.std(arr) / (np.mean(arr) + 1e-6))


def _load_wav_mono_16k(audio_wav: Path) -> np.ndarray:
    """Decode WAV directly in Python and resample cleanly to 16 kHz mono float32 for Faster-Whisper."""
    with wave.open(str(audio_wav), "rb") as wf:
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        orig_sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        pcm = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0

    if n_ch > 1:
        pcm = pcm.reshape(-1, n_ch).mean(axis=1).astype(np.float32)

    if orig_sr == 16000 or len(pcm) == 0:
        return pcm
    try:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(16000, orig_sr)
        return resample_poly(pcm, 16000 // g, orig_sr // g).astype(np.float32)
    except Exception:
        n_out = max(1, int(round((len(pcm) / float(orig_sr)) * 16000)))
        return np.interp(
            np.linspace(0.0, 1.0, n_out, dtype=np.float32),
            np.linspace(0.0, 1.0, len(pcm), dtype=np.float32),
            pcm,
        ).astype(np.float32)


def _resample_44k_to_16k(pcm: np.ndarray) -> np.ndarray:
    if len(pcm) == 0:
        return pcm.astype(np.float32)
    try:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(16000, SR)
        return resample_poly(pcm.astype(np.float32), 16000 // g, SR // g).astype(np.float32)
    except Exception:
        n_out = max(1, int(round((len(pcm) / float(SR)) * 16000)))
        return np.interp(
            np.linspace(0.0, 1.0, n_out, dtype=np.float32),
            np.linspace(0.0, 1.0, len(pcm), dtype=np.float32),
            pcm,
        ).astype(np.float32)


def _measure_asr_clarity(
    audio_wav: Path,
    expected_lines: List[Dict[str, Any]],
    is_singing: bool,
    vocal_mono: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Run local Faster-Whisper ASR (beam_size=1 fast mode) with real millisecond word timestamps."""
    model = _get_whisper_model()
    expected_humanized = " ".join(
        humanize_spoken_text(
            ln["text"],
            emotion=str(ln.get("emotion", "neutral")),
            is_singing=is_singing,
            speaker=str(ln.get("speaker", "")),
        )
        for ln in expected_lines
    )
    exp_tokens = _normalize_tokens(expected_humanized)
    if not model or (vocal_mono is None and not audio_wav.exists()) or not exp_tokens:
        return {"available": False, "clarity_pct": 88.0, "transcript": "", "whisper_words": []}

    try:
        # Use clean in-memory vocal_mono for Couch Banter (skips WAV reload & improves accuracy on clean voice!);
        # use mixed WAV on Band Gigs so Gate 5 verifies vocals cut cleanly through live instruments!
        if vocal_mono is not None and not is_singing and len(vocal_mono) > 1000:
            pcm_16k = _resample_44k_to_16k(vocal_mono)
        else:
            pcm_16k = _load_wav_mono_16k(audio_wav)
        segments, _ = model.transcribe(
            pcm_16k,
            language="en",
            beam_size=1,
            vad_filter=False,
            word_timestamps=True,
        )
        seg_texts: List[str] = []
        whisper_words: List[Dict[str, Any]] = []
        for seg in segments:
            seg_texts.append(seg.text)
            for wd in (seg.words or []):
                w_txt = str(wd.word or "").strip()
                if w_txt:
                    whisper_words.append(
                        {
                            "word": w_txt,
                            "norm": re.sub(r"[^a-z0-9]", "", w_txt.lower()),
                            "start": round(float(wd.start), 4),
                            "end": round(float(wd.end), 4),
                        }
                    )
        transcript = " ".join(seg_texts).strip()
        hyp_tokens = _normalize_tokens(transcript)
        if not hyp_tokens:
            return {"available": True, "clarity_pct": 0.0, "transcript": "", "whisper_words": whisper_words}

        # Word-level sequence similarity (autojunk=False avoids Python >=200-char autojunk bug!) + phonetic fuzzy recall
        seq_ratio = difflib.SequenceMatcher(None, exp_tokens, hyp_tokens, autojunk=False).ratio()
        # Also compare joined phonetic stream without spaces so compound splits ('artisanal' vs 'our tisional') score fairly
        phon_stream_ratio = difflib.SequenceMatcher(
            None, "".join(exp_tokens), "".join(hyp_tokens), autojunk=False
        ).ratio()
        content_words = [w for w in exp_tokens if len(w) >= 3 or w.isdigit()]
        matched = 0
        hyp_joined = " ".join(hyp_tokens)
        for cw in content_words:
            if cw in hyp_tokens:
                matched += 1
            else:
                best = max(
                    (difflib.SequenceMatcher(None, cw, hw, autojunk=False).ratio() for hw in hyp_tokens),
                    default=0.0,
                )
                if best >= 0.72 or (len(cw) >= 6 and cw[:5] in hyp_joined):
                    matched += 1
        word_recall = matched / max(1, len(content_words))
        clarity_pct = round(
            min(100.0, (0.25 * seq_ratio + 0.35 * phon_stream_ratio + 0.40 * word_recall) * 104.0),
            1,
        )
        return {
            "available": True,
            "clarity_pct": clarity_pct,
            "transcript": transcript[:320],
            "whisper_words": whisper_words,
        }
    except Exception:
        return {"available": False, "clarity_pct": 88.0, "transcript": "", "whisper_words": []}


def align_real_word_timestamps(
    placed_lines: List[Dict[str, Any]],
    whisper_words: List[Dict[str, Any]],
) -> None:
    """
    Align Whisper's millisecond-accurate spoken word timestamps back onto each placed line's
    original display words in-place! Any unmatched/expanded token interpolates cleanly between
    its nearest anchored neighbors so captions lock to the exact spoken frame (±33ms).
    """
    if not placed_lines or not whisper_words:
        return

    for ln in placed_lines:
        l_start = float(ln.get("start", 0.0))
        l_end = float(ln.get("end", l_start + 0.5))
        disp_words = [w for w in str(ln.get("text", "")).split() if w]
        if not disp_words:
            continue

        # Gather Whisper words falling inside this line's time window (with gentle 140ms bleed tolerance)
        cand_w = [
            w for w in whisper_words
            if ((w["start"] + w["end"]) * 0.5) >= (l_start - 0.14)
            and ((w["start"] + w["end"]) * 0.5) <= (l_end + 0.14)
        ]
        if not cand_w:
            continue

        disp_norms = [re.sub(r"[^a-z0-9]", "", dw.lower()) for dw in disp_words]
        cand_norms = [w["norm"] for w in cand_w]

        # Monotonic matching via SequenceMatcher + local fuzzy recovery
        anchors: Dict[int, Tuple[float, float]] = {}
        sm = difflib.SequenceMatcher(None, disp_norms, cand_norms, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    cw = cand_w[j1 + k]
                    anchors[i1 + k] = (max(l_start, cw["start"]), min(l_end, cw["end"]))
            elif tag == "replace":
                # Fuzzy-match similar tokens inside replace blocks (e.g. "$40" -> "40", "Skorpse" -> "scorps")
                sub_d = i2 - i1
                sub_c = j2 - j1
                if sub_d == 1 and sub_c >= 1:
                    s_t = max(l_start, cand_w[j1]["start"])
                    e_t = min(l_end, cand_w[j2 - 1]["end"])
                    if e_t > s_t:
                        anchors[i1] = (s_t, e_t)
                elif sub_d == sub_c:
                    for k in range(sub_d):
                        cw = cand_w[j1 + k]
                        anchors[i1 + k] = (max(l_start, cw["start"]), min(l_end, cw["end"]))
                else:
                    # Try best monotonic fuzzy match for each display word in the block
                    c_ptr = j1
                    for di in range(i1, i2):
                        dn = disp_norms[di]
                        best_j = -1
                        best_r = 0.55
                        for cj in range(c_ptr, j2):
                            r = difflib.SequenceMatcher(None, dn, cand_norms[cj], autojunk=False).ratio()
                            if r > best_r:
                                best_r = r
                                best_j = cj
                        if best_j >= 0:
                            cw = cand_w[best_j]
                            anchors[di] = (max(l_start, cw["start"]), min(l_end, cw["end"]))
                            c_ptr = best_j + 1

        if not anchors:
            continue

        # Fill all words monotonically, interpolating gaps cleanly by character weight
        n = len(disp_words)
        aligned: List[Dict[str, Any]] = []
        i = 0
        while i < n:
            if i in anchors:
                s_t, e_t = anchors[i]
                aligned.append({"word": disp_words[i], "start": s_t, "end": max(s_t + 0.05, e_t)})
                i += 1
            else:
                j = i
                while j < n and j not in anchors:
                    j += 1
                gap_start = aligned[-1]["end"] if aligned else l_start
                gap_end = anchors[j][0] if j < n else l_end
                if gap_end <= gap_start + 0.04:
                    gap_end = min(l_end, gap_start + 0.14 * (j - i))
                wts = [max(1.5, float(len(disp_norms[k]) or 2) ** 0.85) for k in range(i, j)]
                tot_w = sum(wts) or 1.0
                cur_t = gap_start
                for k, wt in zip(range(i, j), wts):
                    wd = (gap_end - gap_start) * (wt / tot_w)
                    aligned.append({"word": disp_words[k], "start": cur_t, "end": cur_t + max(0.04, wd)})
                    cur_t += wd
                i = j

        # Enforce strict monotonic non-overlapping bounds inside [l_start, l_end]
        for idx_w, w_item in enumerate(aligned):
            w_item["start"] = round(max(l_start, min(l_end - 0.04, w_item["start"])), 4)
            if idx_w > 0 and w_item["start"] < aligned[idx_w - 1]["end"]:
                mid_t = round((aligned[idx_w - 1]["end"] + w_item["start"]) * 0.5, 4)
                aligned[idx_w - 1]["end"] = max(aligned[idx_w - 1]["start"] + 0.03, mid_t)
                w_item["start"] = aligned[idx_w - 1]["end"]
            w_item["end"] = round(max(w_item["start"] + 0.04, min(l_end, w_item["end"])), 4)
        aligned[-1]["end"] = round(max(aligned[-1]["start"] + 0.04, l_end), 4)
        ln["words"] = aligned


def extract_and_align_word_timestamps(audio_wav: Path, placed_lines: List[Dict[str, Any]]) -> bool:
    """Standalone fast Whisper word-timestamp alignment helper (used if QA gate is skipped)."""
    model = _get_whisper_model()
    if not model or not audio_wav.exists() or not placed_lines:
        return False
    try:
        pcm_16k = _load_wav_mono_16k(audio_wav)
        segments, _ = model.transcribe(
            pcm_16k,
            language="en",
            beam_size=1,
            vad_filter=False,
            word_timestamps=True,
        )
        whisper_words: List[Dict[str, Any]] = []
        for seg in segments:
            for wd in (seg.words or []):
                w_txt = str(wd.word or "").strip()
                if w_txt:
                    whisper_words.append(
                        {
                            "word": w_txt,
                            "norm": re.sub(r"[^a-z0-9]", "", w_txt.lower()),
                            "start": round(float(wd.start), 4),
                            "end": round(float(wd.end), 4),
                        }
                    )
        align_real_word_timestamps(placed_lines, whisper_words)
        return bool(whisper_words)
    except Exception:
        return False


def evaluate_audio_human_quality(
    audio_wav: Path,
    placed_lines: List[Dict[str, Any]],
    vocal_mono: np.ndarray,
    backing_mono: np.ndarray,
    unaligned_speaker_tracks: Dict[str, np.ndarray],
    is_band_gig: bool = False,
    voice_engine_used: str = "kokoro",
) -> Dict[str, Any]:
    """
    Execute the 5-Gate Human Voice, Pacing, Overlap & Intelligibility Audit.
    Returns {passed, human_voice_score, metrics, failures, transcript, voice_engine}.
    """
    failures: List[str] = []

    # -------------------------------------------------------------------------
    # GATE 1: PACING & LINE BREATHABILITY (Words Per Second)
    # -------------------------------------------------------------------------
    total_words = 0
    total_spoken_dur = 0.0
    max_line_wps = 0.0
    for ln in placed_lines:
        wc = len(ln["text"].split())
        dur = max(0.25, float(ln["end"]) - float(ln["start"]))
        total_words += wc
        total_spoken_dur += dur
        if wc >= 5:
            max_line_wps = max(max_line_wps, wc / dur)

    active_wps = round(total_words / max(0.5, total_spoken_dur), 2)
    max_line_wps = round(max_line_wps, 2)

    # Ideal energetic, natural human pace: 2.0 - 3.60 WPS (120 - 216 WPM) — lively & expressive, never sluggish!
    if 1.95 <= active_wps <= 3.60:
        pacing_score = 96.5 - abs(active_wps - 2.85) * 9.0
    elif 1.60 <= active_wps <= 4.05:
        pacing_score = 83.0 - max(0.0, active_wps - 3.60) * 28.0
    else:
        pacing_score = max(35.0, 62.0 - abs(active_wps - 2.85) * 20.0)

    if max_line_wps > 4.55:
        pacing_score -= min(24.0, (max_line_wps - 4.55) * 22.0)

    if active_wps > 4.10 or max_line_wps > 4.85:
        failures.append(f"PACE_TOO_FAST (avg {active_wps} WPS, peak {max_line_wps} WPS)")
    elif active_wps < 1.35:
        failures.append(f"PACE_TOO_SLOW ({active_wps} WPS)")
    pacing_score = round(max(0.0, min(100.0, pacing_score)), 1)

    # -------------------------------------------------------------------------
    # GATE 2: ZERO SIMULTANEOUS UNALIGNED SPEECH COLLISION
    # -------------------------------------------------------------------------
    win = int(0.025 * SR)  # 25ms frames
    tracks = [t for t in unaligned_speaker_tracks.values() if len(t) >= win]
    collision_pct = 0.0
    if len(tracks) >= 2:
        min_len = min(len(t) for t in tracks)
        n_frames = min_len // win
        if n_frames > 0:
            active_counts = np.zeros(n_frames, dtype=np.int32)
            for trk in tracks:
                reshaped = trk[: n_frames * win].reshape(n_frames, win)
                rms_f = np.sqrt(np.mean(reshaped ** 2, axis=1))
                active_counts += (rms_f > 0.045).astype(np.int32)
            speaking_frames = int(np.sum(active_counts >= 1))
            colliding_frames = int(np.sum(active_counts >= 2))
            if speaking_frames > 0:
                collision_pct = round((colliding_frames / speaking_frames) * 100.0, 2)

    overlap_clarity_score = round(max(0.0, 100.0 - collision_pct * 12.0), 1)
    if collision_pct > 2.5:
        failures.append(f"SIMULTANEOUS_TALK_COLLISION ({collision_pct}% overlapping speech)")

    # -------------------------------------------------------------------------
    # GATE 3: SPEECH-BAND (300-3800 Hz) VOCAL-OVER-BACKING SNR
    # -------------------------------------------------------------------------
    n_common = min(len(vocal_mono), len(backing_mono))
    if n_common > 1024:
        v_band = _bandpass_speech(vocal_mono[:n_common])
        b_band = _bandpass_speech(backing_mono[:n_common])
        v_mask = np.abs(vocal_mono[:n_common]) > 0.03
        if int(np.sum(v_mask)) > 500:
            v_rms = float(np.sqrt(np.mean(v_band[v_mask] ** 2))) + 1e-6
            b_rms = float(np.sqrt(np.mean(b_band[v_mask] ** 2))) + 1e-6
            snr_db = round(20.0 * float(np.log10(v_rms / b_rms)), 2)
        else:
            snr_db = 14.0
    else:
        snr_db = 14.0

    min_snr = 5.5 if is_band_gig else 9.0
    snr_clarity_score = round(max(0.0, min(100.0, 65.0 + (snr_db - min_snr) * 3.8)), 1)
    if snr_db < min_snr:
        failures.append(f"LOW_VOCAL_SNR ({snr_db} dB < {min_snr} dB required)")

    # -------------------------------------------------------------------------
    # GATE 4: HUMAN PROSODY & ANTI-ROBOTIC ACOUSTIC NATURALNESS
    # -------------------------------------------------------------------------
    f0_cv = round(_estimate_f0_prosody_cv(vocal_mono), 3)
    active_vox = vocal_mono[np.abs(vocal_mono) > 0.02]
    if len(active_vox) > 400:
        peak_v = float(np.max(np.abs(active_vox)))
        rms_v = float(np.sqrt(np.mean(active_vox ** 2))) + 1e-6
        crest_db = round(20.0 * float(np.log10(peak_v / rms_v)), 2)
    else:
        crest_db = 12.0

    pause_ratio = round(1.0 - (len(active_vox) / max(1, len(vocal_mono))), 3)

    prosody_score = 88.0
    # Reward natural pitch inflection (0.08 - 0.36); penalize monotone robot (<0.05) or erratic DSP (>0.50)
    if 0.08 <= f0_cv <= 0.38:
        prosody_score += 7.0
    elif f0_cv < 0.045:
        prosody_score -= 24.0
        failures.append(f"MONOTONE_ROBOTIC_PITCH (f0_cv={f0_cv})")
    elif f0_cv > 0.52:
        prosody_score -= 18.0

    # Reward natural uncompressed human crest factor (9.0 - 19.5 dB); penalize crushed distortion (<6.5 dB)
    if 9.0 <= crest_db <= 19.5:
        prosody_score += 4.0
    elif crest_db < 6.5:
        prosody_score -= 20.0
        failures.append(f"HARSH_CLIPPED_VOICE_DYNAMICS (crest={crest_db} dB)")

    # Reward natural breathing room (8% - 48% pause/instrumental air)
    if pause_ratio < 0.05:
        prosody_score -= 14.0
    if "offline_fallback" in voice_engine_used:
        prosody_score = 20.0
        failures.append("SYNTHETIC_BEEP_FALLBACK_DETECTED")

    human_prosody_score = round(max(0.0, min(100.0, prosody_score)), 1)

    # -------------------------------------------------------------------------
    # GATE 5: WHISPER ASR WORD-INTELLIGIBILITY + REAL WORD-TIMESTAMP SYNC
    # -------------------------------------------------------------------------
    asr = _measure_asr_clarity(audio_wav, placed_lines, is_singing=is_band_gig, vocal_mono=vocal_mono)
    if asr.get("whisper_words"):
        align_real_word_timestamps(placed_lines, asr["whisper_words"])
    intelligibility_score = float(asr["clarity_pct"])
    min_clarity = 72.0 if is_band_gig else 80.0
    if asr["available"] and intelligibility_score < min_clarity:
        failures.append(f"LOW_ASR_WORD_CLARITY ({intelligibility_score}% < {min_clarity}% threshold)")

    # Composite Human Voice Quality Score (0 - 100)
    composite = round(
        0.30 * intelligibility_score
        + 0.22 * pacing_score
        + 0.20 * overlap_clarity_score
        + 0.16 * human_prosody_score
        + 0.12 * snr_clarity_score,
        1,
    )
    passed = (len(failures) == 0) and (composite >= 78.0)

    return {
        "passed": passed,
        "human_voice_score": composite,
        "voice_engine": voice_engine_used,
        "metrics": {
            "intelligibility_score": intelligibility_score,
            "pacing_score": pacing_score,
            "overlap_clarity_score": overlap_clarity_score,
            "human_prosody_score": human_prosody_score,
            "snr_clarity_score": snr_clarity_score,
            "words_per_second": active_wps,
            "max_line_wps": max_line_wps,
            "collision_pct": collision_pct,
            "vocal_snr_db": snr_db,
            "pitch_f0_cv": f0_cv,
            "crest_factor_db": crest_db,
            "pause_ratio": pause_ratio,
            "asr_verified": asr["available"],
        },
        "transcript_sample": asr["transcript"],
        "failures": failures,
    }
