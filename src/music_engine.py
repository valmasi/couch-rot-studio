"""Multi-Genre Procedural Band Backing Track & Melodic Singing DSP Engine for COUCH ROT Live Gigs."""

from __future__ import annotations

import asyncio
import math
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple

import edge_tts
import imageio_ffmpeg
import numpy as np

from .config import CAST
from .sfx_engine import SR, synth_sfx

# =============================================================================
# 3 UNIQUE BAND GIG SETS & MUSICAL STYLES
# =============================================================================
GIG_SETS: Dict[str, Dict[str, Any]] = {
    "punk_garage": {
        "label": "The Rotten Basement (Pop-Punk Rock Gig)",
        "bg_file": "gig_punk_bg.png",
        "bpm": 144,
        "frontman": "JAX",
        "stage_tint": (255, 110, 48),
        "laser_colors": [(255, 176, 32), (255, 65, 95)],
        # C5 - G5 - Am - F (root MIDI notes: C2=36, G1=31, A1=33, F1=29)
        "bass_midi": [36, 31, 33, 29],
        "chord_midis": [
            [48, 55, 60, 64],  # C
            [43, 50, 55, 59],  # G
            [45, 52, 57, 60],  # Am
            [41, 48, 53, 57],  # F
        ],
        "lead_midis": [72, 71, 69, 65],
    },
    "synth_club": {
        "label": "Club Nihilism (80s Neon Synth-Pop Gig)",
        "bg_file": "gig_synth_bg.png",
        "bpm": 126,
        "frontman": "MILO",
        "stage_tint": (56, 189, 248),
        "laser_colors": [(56, 189, 248), (232, 121, 249)],
        # Fm - Db - Ab - Eb (F1=29, Db2=37, Ab1=32, Eb2=39)
        "bass_midi": [29, 37, 32, 39],
        "chord_midis": [
            [53, 56, 60, 65],  # Fm
            [49, 53, 56, 61],  # Db
            [44, 51, 56, 60],  # Ab
            [51, 55, 58, 63],  # Eb
        ],
        "lead_midis": [65, 68, 72, 70],
    },
    "rooftop_cypher": {
        "label": "3AM Rooftop Live (Funk-Rap Party Gig)",
        "bg_file": "gig_rooftop_bg.png",
        "bpm": 110,
        "frontman": "ZOE",
        "stage_tint": (251, 113, 133),
        "laser_colors": [(251, 113, 133), (250, 204, 21)],
        # Gm - Cm - Eb - D7 (G1=31, C2=36, Eb2=39, D2=38)
        "bass_midi": [31, 36, 39, 38],
        "chord_midis": [
            [55, 58, 62, 67],  # Gm
            [48, 55, 60, 63],  # Cm
            [51, 55, 58, 63],  # Eb
            [50, 54, 57, 62],  # D7
        ],
        "lead_midis": [67, 70, 74, 72],
    },
}


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


# =============================================================================
# PROCEDURAL DRUMS, GUITAR, SYNTHS & BASS (44.1 kHz STEREO)
# =============================================================================
def _drum_kick(length_sec: float = 0.24, punch: float = 1.0) -> np.ndarray:
    n = int(SR * length_sec)
    t = np.linspace(0, length_sec, n, dtype=np.float32)
    freq = 145.0 * np.exp(-t * 28.0) + 46.0
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-t * 9.5)
    click = np.sin(2.0 * np.pi * 1400.0 * t) * np.exp(-t * 95.0) * 0.35
    return np.tanh((body + click) * 1.6 * punch).astype(np.float32)


def _drum_snare(length_sec: float = 0.22) -> np.ndarray:
    n = int(SR * length_sec)
    t = np.linspace(0, length_sec, n, dtype=np.float32)
    tone = np.sin(2.0 * np.pi * (210.0 * np.exp(-t * 14.0) + 125.0) * t) * np.exp(-t * 22.0) * 0.55
    noise = np.random.randn(n).astype(np.float32)
    # Bright crisp snare wire filter
    noise_hp = noise - np.convolve(noise, np.ones(10, dtype=np.float32) / 10.0, mode="same")
    snap = noise_hp * np.exp(-t * 14.5) * 0.68
    return np.tanh((tone + snap) * 1.4).astype(np.float32)


def _drum_hat(open_hat: bool = False) -> np.ndarray:
    dur = 0.24 if open_hat else 0.065
    n = int(SR * dur)
    t = np.linspace(0, dur, n, dtype=np.float32)
    noise = np.random.randn(n).astype(np.float32)
    hp = noise - np.convolve(noise, np.ones(6, dtype=np.float32) / 6.0, mode="same")
    decay = 9.0 if open_hat else 48.0
    return (hp * np.exp(-t * decay) * (0.34 if open_hat else 0.26)).astype(np.float32)


def _drum_crash(dur: float = 1.1) -> np.ndarray:
    n = int(SR * dur)
    t = np.linspace(0, dur, n, dtype=np.float32)
    noise = np.random.randn(n).astype(np.float32)
    hp = noise - np.convolve(noise, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    shimmer = (0.75 + 0.25 * np.sin(2 * np.pi * 19.0 * t))
    return (hp * shimmer * np.exp(-t * 3.1) * 0.36).astype(np.float32)


def _place(buf: np.ndarray, pos: int, clip: np.ndarray, gain: float = 1.0) -> None:
    if pos < 0 or pos >= len(buf):
        return
    end = min(len(buf), pos + len(clip))
    buf[pos:end] += clip[: end - pos] * gain


def _supersaw_wave(freq: float, dur: float, detune_cents: float = 14.0) -> np.ndarray:
    n = max(1, int(SR * dur))
    t = np.linspace(0, dur, n, dtype=np.float32)
    out = np.zeros(n, dtype=np.float32)
    for cents in (-detune_cents, -detune_cents * 0.4, 0.0, detune_cents * 0.4, detune_cents):
        f = freq * (2.0 ** (cents / 1200.0))
        ph = (t * f + (cents * 0.013)) % 1.0
        saw = 2.0 * ph - 1.0
        out += saw
    return (out / 5.0).astype(np.float32)


def _power_chord_guitar(root_hz: float, dur: float, palm_mute: bool = False) -> np.ndarray:
    """Synthesize a crunchy overdriven rock electric guitar power chord (root + 5th + octave)."""
    n = max(1, int(SR * dur))
    t = np.linspace(0, dur, n, dtype=np.float32)
    sig = np.zeros(n, dtype=np.float32)
    for ratio, wt in [(1.0, 1.0), (1.4983, 0.85), (2.0, 0.65)]:
        f = root_hz * ratio
        saw = 2.0 * ((t * f) % 1.0) - 1.0
        sq = np.sign(np.sin(2.0 * np.pi * f * t))
        sig += (0.6 * saw + 0.4 * sq) * wt
    decay = 13.0 if palm_mute else 2.8
    env = np.exp(-t * decay)
    env[: min(n, 80)] *= np.linspace(0, 1, min(n, 80))
    # Tube amp overdrive waveshaper + cabinet warmth lowpass
    driven = np.tanh(sig * env * (2.8 if not palm_mute else 2.1))
    cab = np.convolve(driven, np.ones(11, dtype=np.float32) / 11.0, mode="same")
    return cab.astype(np.float32)


def synthesize_band_backing_track(
    gig_style: str,
    total_bars: int,
    chorus_bar_mask: List[bool],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Generate a high-energy stereo (left, right) instrumental band track for `total_bars`."""
    cfg = GIG_SETS.get(gig_style, GIG_SETS["punk_garage"])
    bpm = float(cfg["bpm"])
    beat_sec = 60.0 / bpm
    bar_sec = 4.0 * beat_sec
    total_sec = total_bars * bar_sec + 1.0
    total_n = int(SR * total_sec)

    left = np.zeros(total_n, dtype=np.float32)
    right = np.zeros(total_n, dtype=np.float32)

    kick = _drum_kick(punch=1.15)
    snare = _drum_snare()
    hat_c = _drum_hat(open_hat=False)
    hat_o = _drum_hat(open_hat=True)
    crash = _drum_crash()

    bass_prog = cfg["bass_midi"]
    chord_prog = cfg["chord_midis"]
    lead_prog = cfg["lead_midis"]

    for bar in range(total_bars):
        b_start = bar * bar_sec
        b_idx = int(b_start * SR)
        is_chorus = chorus_bar_mask[bar] if bar < len(chorus_bar_mask) else False
        prog_step = bar % 4

        bass_hz = midi_to_hz(bass_prog[prog_step])
        chord_notes = [midi_to_hz(m) for m in chord_prog[prog_step]]
        lead_hz = midi_to_hz(lead_prog[prog_step])

        # Crash cymbal on chorus entrances & bar 0!
        if bar == 0 or (is_chorus and (bar == 0 or not chorus_bar_mask[bar - 1])):
            _place(left, b_idx, crash, 0.55)
            _place(right, b_idx, crash, 0.62)

        # ---- DRUM PATTERN PER GENRE ----
        for beat in range(4):
            bt_pos = int((b_start + beat * beat_sec) * SR)
            half_pos = int((b_start + (beat + 0.5) * beat_sec) * SR)
            q16_pos = int((b_start + (beat + 0.75) * beat_sec) * SR)

            if gig_style == "punk_garage":
                # Fast driving punk beat: kick on 1, 2.5, 3; snare on 2 & 4; 8th hats/open chorus hats
                if beat in (0, 2):
                    _place(left, bt_pos, kick, 0.78)
                    _place(right, bt_pos, kick, 0.78)
                if beat == 1:
                    _place(left, half_pos, kick, 0.66)
                    _place(right, half_pos, kick, 0.66)
                if beat in (1, 3):
                    _place(left, bt_pos, snare, 0.74)
                    _place(right, bt_pos, snare, 0.74)
                h_clip = hat_o if is_chorus else hat_c
                _place(left, bt_pos, h_clip, 0.55)
                _place(right, half_pos, h_clip, 0.52)

            elif gig_style == "synth_club":
                # Four-on-the-floor club kick + clap/snare on 2 & 4 + off-beat open disco hat
                _place(left, bt_pos, kick, 0.82)
                _place(right, bt_pos, kick, 0.82)
                if beat in (1, 3):
                    _place(left, bt_pos, snare, 0.70)
                    _place(right, bt_pos, snare, 0.72)
                _place(left, half_pos, hat_o if is_chorus else hat_c, 0.58)
                _place(right, half_pos, hat_o if is_chorus else hat_c, 0.50)

            else:
                # Rooftop funk-rap bounce: syncopated boom-bap kick + crisp snare + 16th hat rolls
                if beat == 0:
                    _place(left, bt_pos, kick, 0.85)
                    _place(right, bt_pos, kick, 0.85)
                elif beat == 1:
                    _place(left, q16_pos, kick, 0.65)
                    _place(right, q16_pos, kick, 0.65)
                elif beat == 2:
                    _place(left, half_pos, kick, 0.76)
                    _place(right, half_pos, kick, 0.76)
                if beat in (1, 3):
                    _place(left, bt_pos, snare, 0.76)
                    _place(right, bt_pos, snare, 0.76)
                _place(left, bt_pos, hat_c, 0.48)
                _place(right, half_pos, hat_o if (is_chorus and beat == 3) else hat_c, 0.48)
                if is_chorus:
                    _place(left, q16_pos, hat_c, 0.36)

        # Pre-chorus snare fill at end of bar right before chorus!
        if bar + 1 < len(chorus_bar_mask) and chorus_bar_mask[bar + 1] and not is_chorus:
            for sub in (3.0, 3.25, 3.5, 3.75):
                fp = int((b_start + sub * beat_sec) * SR)
                _place(left, fp, snare, 0.55 + (sub - 3.0) * 0.3)
                _place(right, fp, snare, 0.55 + (sub - 3.0) * 0.3)

        # ---- BASSLINE ----
        steps = 8
        step_dur = bar_sec / steps
        for s in range(steps):
            sp = int((b_start + s * step_dur) * SR)
            sn = int(SR * step_dur)
            st = np.linspace(0, step_dur, sn, dtype=np.float32)
            oct_mult = 2.0 if (gig_style != "punk_garage" and s % 2 == 1 and is_chorus) else 1.0
            bf = bass_hz * oct_mult
            sub_sin = np.sin(2.0 * np.pi * bf * st)
            harm_saw = 2.0 * ((st * bf) % 1.0) - 1.0
            b_env = np.exp(-st * (5.5 if gig_style == "rooftop_cypher" else 3.5))
            b_env[: min(sn, 60)] *= np.linspace(0, 1, min(sn, 60))
            b_wave = np.tanh((sub_sin * 0.75 + harm_saw * 0.42) * b_env * 1.5) * 0.44
            _place(left, sp, b_wave)
            _place(right, sp, b_wave)

        # ---- GUITARS / SYNTH CHORDS / LEAD HOOK ----
        if gig_style == "punk_garage":
            # 8th-note guitar strums (palm-muted in verse, wide open distorted wall in chorus!)
            for s in range(8):
                sp = int((b_start + s * step_dur) * SR)
                g_L = _power_chord_guitar(bass_hz * 2.0, step_dur * 1.05, palm_mute=not is_chorus)
                g_R = _power_chord_guitar(bass_hz * 2.003, step_dur * 1.05, palm_mute=not is_chorus)
                amp = 0.34 if is_chorus else 0.21
                _place(left, sp, g_L, amp)
                _place(right, sp, g_R, amp)
        elif gig_style == "synth_club":
            # 16th-note shimmering synth arpeggio + wide super-saw chorus pads
            arp_step = bar_sec / 16.0
            for a in range(16):
                ap = int((b_start + a * arp_step) * SR)
                af = chord_notes[a % len(chord_notes)] * (2.0 if a % 4 == 3 else 1.0)
                aw = _supersaw_wave(af, arp_step * 0.9, detune_cents=10.0)
                ae = np.exp(-np.linspace(0, arp_step * 0.9, len(aw), dtype=np.float32) * 14.0)
                pan_l = 0.24 if a % 2 == 0 else 0.14
                pan_r = 0.14 if a % 2 == 0 else 0.24
                _place(left, ap, aw * ae, pan_l)
                _place(right, ap, aw * ae, pan_r)
            if is_chorus:
                pad_l = sum(_supersaw_wave(f, bar_sec, 16.0) for f in chord_notes) / len(chord_notes)
                pad_r = sum(_supersaw_wave(f * 1.002, bar_sec, 18.0) for f in chord_notes) / len(chord_notes)
                # Sidechain pump envelope (ducks on every quarter-note kick!)
                pt = np.linspace(0, bar_sec, len(pad_l), dtype=np.float32)
                pump = 0.35 + 0.65 * ((pt % beat_sec) / beat_sec) ** 0.7
                _place(left, b_idx, pad_l * pump, 0.28)
                _place(right, b_idx, pad_r * pump, 0.28)
        else:
            # Funky off-beat brass/clavinet chord stabs + West-Coast lead whistle on chorus
            for beat in range(4):
                stab_pos = int((b_start + (beat + 0.5) * beat_sec) * SR)
                stab_dur = beat_sec * 0.42
                stab = sum(_supersaw_wave(f, stab_dur, 8.0) for f in chord_notes) / len(chord_notes)
                se = np.exp(-np.linspace(0, stab_dur, len(stab), dtype=np.float32) * 9.0)
                _place(left, stab_pos, stab * se, 0.26)
                _place(right, stab_pos, stab * se, 0.28)

        # Catchy top melodic hook motif on choruses (gives every chorus an instant earworm melody!)
        if is_chorus:
            motif = [1.0, 1.122, 1.259, 1.0]  # Root, 2nd, 3rd, Root
            for beat, mult in enumerate(motif):
                mp = int((b_start + beat * beat_sec) * SR)
                md = beat_sec * 0.85
                mw = _supersaw_wave(lead_hz * mult, md, detune_cents=12.0)
                me = np.exp(-np.linspace(0, md, len(mw), dtype=np.float32) * 4.2)
                _place(left, mp, mw * me, 0.16)
                _place(right, mp, mw * me, 0.19)

    return left, right, bar_sec


# =============================================================================
# MELODIC SINGING DSP — BEAT-LOCKED + MELODY PITCH CONTOUR + HARMONIC VOCODER
# =============================================================================
def _ffmpeg_decode_pcm(path: Path) -> np.ndarray:
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run(
        [ff, "-y", "-i", str(path), "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(SR), "-loglevel", "error", "pipe:1"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _trim_voice(pcm: np.ndarray, thresh: float = 0.015) -> np.ndarray:
    idx = np.where(np.abs(pcm) > thresh)[0]
    if len(idx) == 0:
        return pcm
    s = max(0, int(idx[0]) - int(0.02 * SR))
    e = min(len(pcm), int(idx[-1]) + int(0.03 * SR))
    return pcm[s:e]


def _pitch_and_time_sculpt_vocal(
    pcm: np.ndarray,
    target_dur_sec: float,
    melody_semitones: List[float],
    chord_freqs: List[float],
) -> np.ndarray:
    """
    Turn spoken neural TTS into rhythmic, melodic singing:
    1. Time-fit cleanly onto the musical bar via WSOLA/resample
    2. Apply 4-note melodic pitch contour across the phrase with smooth cosine crossfades
    3. Blend subtle envelope-locked harmonic synth carrier (talkbox/autotune musicality) + studio slapback
    """
    if len(pcm) < 200:
        return np.zeros(int(SR * target_dur_sec), dtype=np.float32)

    # Gentle time-stretch via FFmpeg atempo (clamped 0.80x - 1.38x so speech stays 100% crisp & funny)
    cur_dur = len(pcm) / SR
    tempo = max(0.80, min(1.38, cur_dur / max(0.35, target_dur_sec)))

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run(
        [
            ff, "-y",
            "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
            "-filter:a", f"atempo={tempo:.4f}",
            "-f", "f32le", "-ar", str(SR), "-ac", "1", "-loglevel", "error", "pipe:1",
        ],
        input=pcm.tobytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    stretched = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if len(stretched) < 200:
        stretched = pcm

    # Split into N melodic sub-segments and apply clean pitch contour
    n_seg = max(1, len(melody_semitones))
    seg_len = len(stretched) // n_seg
    xfade = min(int(0.018 * SR), seg_len // 4)
    pitched_parts: List[np.ndarray] = []

    for i, semi in enumerate(melody_semitones):
        i0 = i * seg_len
        i1 = len(stretched) if i == n_seg - 1 else (i + 1) * seg_len
        chunk = stretched[i0:i1]
        if abs(semi) < 0.05 or len(chunk) < 120:
            pitched_parts.append(chunk)
            continue
        ratio = 2.0 ** (semi / 12.0)
        # Pitch shift preserving duration via FFmpeg asetrate + aresample + atempo
        inv_tempo = max(0.55, min(1.85, 1.0 / ratio))
        new_rate = int(round(SR * ratio))
        p2 = subprocess.run(
            [
                ff, "-y",
                "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
                "-filter:a", f"asetrate={new_rate},aresample={SR},atempo={inv_tempo:.4f}",
                "-f", "f32le", "-ar", str(SR), "-ac", "1", "-loglevel", "error", "pipe:1",
            ],
            input=chunk.tobytes(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        out_c = np.frombuffer(p2.stdout, dtype=np.float32).copy() if p2.returncode == 0 else chunk
        if len(out_c) == 0:
            out_c = chunk
        pitched_parts.append(out_c)

    # Crossfade melodic segments seamlessly
    assembled = pitched_parts[0]
    for nxt in pitched_parts[1:]:
        if xfade > 8 and len(assembled) > xfade and len(nxt) > xfade:
            fade_out = np.linspace(1.0, 0.0, xfade, dtype=np.float32)
            fade_in = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
            overlap = assembled[-xfade:] * fade_out + nxt[:xfade] * fade_in
            assembled = np.concatenate([assembled[:-xfade], overlap, nxt[xfade:]])
        else:
            assembled = np.concatenate([assembled, nxt])

    # Normalize & add subtle harmonic talkbox/autotune shimmer locked to the syllable envelope
    rms = float(np.sqrt(np.mean(assembled ** 2))) + 1e-6
    assembled = np.tanh(assembled * (0.23 / rms) * 1.15) * 0.86

    # Envelope-locked musical chord shimmer (makes singing sit IN KEY with the band while keeping 100% clarity!)
    env = np.convolve(np.abs(assembled), np.ones(int(0.015 * SR), dtype=np.float32) / int(0.015 * SR), mode="same")
    t = np.linspace(0, len(assembled) / SR, len(assembled), dtype=np.float32)
    carrier = sum(np.sin(2 * np.pi * (f * 2.0) * t) + 0.35 * np.sin(2 * np.pi * (f * 4.0) * t) for f in chord_freqs[:3]) / 3.0
    musical_vocal = assembled * 0.90 + (carrier * env * 0.16)

    # Concert slapback vocal delay (48ms subtle double)
    d_samp = int(0.048 * SR)
    if len(musical_vocal) > d_samp:
        delayed = np.zeros_like(musical_vocal)
        delayed[d_samp:] = musical_vocal[:-d_samp] * 0.20
        musical_vocal = musical_vocal + delayed

    return musical_vocal.astype(np.float32)


async def _synth_tts_file(text: str, speaker: str, out_mp3: Path, is_chorus: bool) -> None:
    char = CAST.get(speaker, CAST["JAX"])
    rate = "+13%" if is_chorus else "+9%"
    pitch = "+5Hz" if is_chorus else "+2Hz"
    comm = edge_tts.Communicate(text=text, voice=char["voice_edge"], rate=rate, pitch=pitch)
    await comm.save(str(out_mp3))


async def _render_all_song_vocals(lines: List[Dict[str, Any]], tmp_dir: Path) -> Dict[Tuple[int, str], np.ndarray]:
    jobs = []
    keys: List[Tuple[int, str]] = []
    for idx, ln in enumerate(lines):
        spk = str(ln["speaker"]).upper()
        singers = ["JAX", "MILO", "ZOE"] if spk == "ALL" else [spk if spk in CAST else "JAX"]
        is_chorus = ln.get("section") == "chorus" or spk == "ALL"
        for s in singers:
            mp3 = tmp_dir / f"song_{idx:02d}_{s}.mp3"
            keys.append((idx, s))
            jobs.append(_synth_tts_file(ln["text"], s, mp3, is_chorus))

    await asyncio.gather(*jobs)
    out: Dict[Tuple[int, str], np.ndarray] = {}
    for (idx, s) in keys:
        mp3 = tmp_dir / f"song_{idx:02d}_{s}.mp3"
        try:
            pcm = _trim_voice(_ffmpeg_decode_pcm(mp3))
        except Exception:
            pcm = np.zeros(int(SR * 1.2), dtype=np.float32)
        out[(idx, s)] = pcm
    return out


def _compute_lyric_word_timings(text: str, start_sec: float, end_sec: float) -> List[Dict[str, Any]]:
    words = text.split()
    if not words:
        return []
    weights = [max(2.0, float(len(w)) ** 0.85) for w in words]
    tot = sum(weights)
    dur = max(0.2, end_sec - start_sec)
    cur = start_sec
    spans = []
    for w, wt in zip(words, weights):
        wd = dur * (wt / tot)
        spans.append({"word": w, "start": round(cur, 4), "end": round(cur + wd, 4)})
        cur += wd
    return spans


def build_band_gig_audio_track(
    lines: List[Dict[str, Any]],
    gig_style: str,
    output_wav: Path,
    fps: int = 30,
) -> Dict[str, Any]:
    """Build complete multi-track stereo Band Gig song WAV + per-character singing lip-sync & beat timeline."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cfg = GIG_SETS.get(gig_style, GIG_SETS["punk_garage"])
    bpm = float(cfg["bpm"])
    beat_sec = 60.0 / bpm
    bar_sec = 4.0 * beat_sec

    with tempfile.TemporaryDirectory(prefix="couchrot_gig_") as td:
        raw_vocals = asyncio.run(_render_all_song_vocals(lines, Path(td)))

    # Plan musical bar grid: 1-bar instrumental drum/guitar intro, then each lyric line spans 2 bars (or 1 bar if short)
    bar_cursor = 1
    chorus_bar_mask: List[bool] = [False]  # Bar 0 intro
    line_plans: List[Dict[str, Any]] = []

    for idx, ln in enumerate(lines):
        spk = str(ln["speaker"]).upper()
        is_chorus = ln.get("section") == "chorus" or spk == "ALL"
        word_cnt = len(ln["text"].split())
        bars = int(ln.get("bars") or (1 if word_cnt <= 5 else 2))
        start_bar = bar_cursor
        for _ in range(bars):
            chorus_bar_mask.append(is_chorus)
        bar_cursor += bars
        line_plans.append({"idx": idx, "line": ln, "spk": spk, "is_chorus": is_chorus, "start_bar": start_bar, "bars": bars})

    # Add 1 energetic outro bar
    chorus_bar_mask.append(True)
    total_bars = bar_cursor + 1

    inst_L, inst_R, _ = synthesize_band_backing_track(gig_style, total_bars, chorus_bar_mask)
    total_samples = len(inst_L)
    total_duration = round(total_samples / SR, 3)

    vox_L = np.zeros(total_samples, dtype=np.float32)
    vox_R = np.zeros(total_samples, dtype=np.float32)
    speaker_tracks: Dict[str, np.ndarray] = {k: np.zeros(total_samples, dtype=np.float32) for k in CAST}
    placed_lines: List[Dict[str, Any]] = []
    sfx_events: List[Dict[str, Any]] = []

    # Catchy melodic singing contours (in semitones)
    verse_contours = [
        [0.0, 2.0, 3.0, 0.0],
        [2.0, 3.0, 5.0, 2.0],
        [0.0, 3.0, 2.0, -2.0],
        [3.0, 2.0, 0.0, 2.0],
    ]
    chorus_lead_contour = [3.0, 3.0, 5.0, 3.0]
    chorus_high_contour = [5.0, 7.0, 8.0, 7.0]
    chorus_low_contour = [0.0, 0.0, 2.0, 0.0]

    for plan in line_plans:
        idx = plan["idx"]
        ln = plan["line"]
        spk = plan["spk"]
        is_chorus = plan["is_chorus"]
        start_sec = plan["start_bar"] * bar_sec
        slot_dur = plan["bars"] * bar_sec
        phrase_target = slot_dur * 0.88

        chord_hz = [midi_to_hz(m) for m in cfg["chord_midis"][plan["start_bar"] % 4]]
        s0 = int(start_sec * SR)
        actual_len = int(phrase_target * SR)

        if spk == "ALL":
            # 3-PART BAND HARMONY CHORUS — ALL THREE FRIENDS SING TOGETHER!
            for member, contour, pan_l, pan_r in [
                ("JAX", chorus_lead_contour, 0.72, 0.34),
                ("MILO", chorus_low_contour, 0.50, 0.50),
                ("ZOE", chorus_high_contour, 0.34, 0.76),
            ]:
                raw_pcm = raw_vocals.get((idx, member), np.zeros(400, dtype=np.float32))
                sung = _pitch_and_time_sculpt_vocal(raw_pcm, phrase_target, contour, chord_hz)
                s1 = min(total_samples, s0 + len(sung))
                seg = sung[: s1 - s0]
                vox_L[s0:s1] += seg * pan_l
                vox_R[s0:s1] += seg * pan_r
                speaker_tracks[member][s0:s1] += seg
                actual_len = max(actual_len, len(seg))
        else:
            singer = spk if spk in CAST else "JAX"
            raw_pcm = raw_vocals.get((idx, singer), np.zeros(400, dtype=np.float32))
            contour = chorus_lead_contour if is_chorus else verse_contours[idx % len(verse_contours)]
            sung = _pitch_and_time_sculpt_vocal(raw_pcm, phrase_target, contour, chord_hz)
            s1 = min(total_samples, s0 + len(sung))
            seg = sung[: s1 - s0]
            # Slight stereo stage placement matching their band positions
            pan = {"JAX": (1.05, 0.85), "MILO": (0.95, 0.95), "ZOE": (0.85, 1.05)}[singer]
            vox_L[s0:s1] += seg * pan[0]
            vox_R[s0:s1] += seg * pan[1]
            speaker_tracks[singer][s0:s1] += seg
            actual_len = len(seg)

        end_sec = min(total_duration - 0.1, start_sec + (actual_len / SR))
        sfx_name = ln.get("sfx", "none")
        if sfx_name and sfx_name != "none":
            sw = synth_sfx(sfx_name)
            sfx_t = max(start_sec + 0.1, end_sec - 0.08)
            _place(vox_L, int(sfx_t * SR), sw, 0.55)
            _place(vox_R, int(sfx_t * SR), sw, 0.55)
            sfx_events.append({"sfx": sfx_name, "time": round(sfx_t, 4), "line_idx": idx})

        placed_lines.append(
            {
                "index": idx,
                "speaker": spk,
                "section": "chorus" if is_chorus else ln.get("section", "verse"),
                "text": ln["text"],
                "emotion": ln.get("emotion", "unhinged" if is_chorus else "smug"),
                "sfx": sfx_name,
                "cutaway": ln.get("cutaway"),
                "start": round(start_sec, 4),
                "end": round(end_sec, 4),
                "words": _compute_lyric_word_timings(ln["text"], start_sec, end_sec),
            }
        )

    # Smart vocal-priority mix: keep lead/gang vocals loud & crystal-clear above the driving band!
    vox_env = np.convolve(
        0.5 * (np.abs(vox_L) + np.abs(vox_R)),
        np.ones(int(0.04 * SR), dtype=np.float32) / int(0.04 * SR),
        mode="same",
    )
    duck = 1.0 - np.clip(vox_env * 1.1, 0.0, 0.42)
    mix_L = vox_L * 1.04 + inst_L * duck * 0.72
    mix_R = vox_R * 1.04 + inst_R * duck * 0.72

    stereo = np.stack([mix_L, mix_R], axis=1)
    peak = float(np.max(np.abs(stereo))) + 1e-6
    if peak > 0.94:
        stereo = np.tanh(stereo * (0.94 / peak) * 1.12) * 0.94
    pcm16 = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)

    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm16.tobytes())

    # Per-frame (30fps) singing lip-sync envelopes + live band kick/bass beat pulse envelope!
    total_frames = int(math.ceil(total_duration * fps))
    spf = SR / fps
    envelopes: Dict[str, List[float]] = {}
    for spk_k, trk in speaker_tracks.items():
        vals: List[float] = []
        for f in range(total_frames):
            i0 = int(f * spf)
            i1 = min(total_samples, int((f + 1) * spf))
            rms = float(np.sqrt(np.mean(trk[i0:i1] ** 2))) if i1 > i0 else 0.0
            vals.append(round(min(1.0, rms * 3.9), 3))
        envelopes[spk_k] = vals

    beat_pulse: List[float] = []
    for f in range(total_frames):
        t_sec = f / fps
        beat_phase = (t_sec % beat_sec) / beat_sec
        pulse = math.exp(-beat_phase * 4.8)
        beat_pulse.append(round(pulse, 3))

    return {
        "audio_path": str(output_wav),
        "duration_sec": total_duration,
        "total_frames": total_frames,
        "fps": fps,
        "bpm": bpm,
        "gig_style": gig_style,
        "lines": placed_lines,
        "sfx_events": sfx_events,
        "envelopes": envelopes,
        "beat_pulse": beat_pulse,
    }
