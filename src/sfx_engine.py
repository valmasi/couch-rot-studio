"""Zero-cost procedural comedy SFX & late-night ambient underscore synthesizer (pure NumPy)."""

from __future__ import annotations

import numpy as np

SR = 44100


def _env(n: int, attack: float = 0.005, release: float = 0.05) -> np.ndarray:
    e = np.ones(n, dtype=np.float32)
    a = max(1, min(n // 2, int(attack * SR)))
    r = max(1, min(n // 2, int(release * SR)))
    e[:a] = np.linspace(0.0, 1.0, a)
    e[-r:] = np.linspace(1.0, 0.0, r)
    return e


def synth_sfx(name: str) -> np.ndarray:
    """Return a punchy royalty-free float32 mono SFX waveform at 44.1kHz."""
    name = (name or "none").lower().strip()
    if name == "none":
        return np.zeros(1, dtype=np.float32)

    if name == "boom":
        # Classic Vine Boom: deep pitch-dropping sub bass + punchy transient
        dur = 0.72
        t = np.linspace(0, dur, int(SR * dur), dtype=np.float32)
        freq = 115.0 * np.exp(-t * 4.5) + 34.0
        phase = 2.0 * np.pi * np.cumsum(freq) / SR
        sub = np.sin(phase) * np.exp(-t * 3.6)
        click = np.random.randn(len(t)).astype(np.float32) * np.exp(-t * 55.0) * 0.45
        wave = np.tanh((sub * 1.6 + click) * 1.4) * 0.72
        return (wave * _env(len(wave), 0.002, 0.12)).astype(np.float32)

    if name == "scratch":
        # Record scratch whip
        dur = 0.28
        t = np.linspace(0, dur, int(SR * dur), dtype=np.float32)
        freq = 280.0 + 950.0 * np.sin(2.0 * np.pi * 6.5 * t) * np.exp(-t * 2.0)
        phase = 2.0 * np.pi * np.cumsum(np.abs(freq)) / SR
        noise = np.random.randn(len(t)).astype(np.float32) * 0.22
        wave = (np.sign(np.sin(phase)) * 0.35 + np.sin(phase * 1.5) * 0.35 + noise) * _env(len(t), 0.01, 0.06)
        return (wave * 0.48).astype(np.float32)

    if name == "sting":
        # Dark comedy dissonant dramatic chord stab
        dur = 0.55
        t = np.linspace(0, dur, int(SR * dur), dtype=np.float32)
        freqs = [146.83, 207.65, 293.66, 311.13]  # D3, G#3 (tritone!), D4, D#4
        wave = sum(np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t) for f in freqs)
        wave = np.tanh(wave * 0.45) * np.exp(-t * 4.2) * _env(len(t), 0.004, 0.1)
        return (wave * 0.50).astype(np.float32)

    if name == "bleep":
        # Classic 1000Hz TV censor beep
        dur = 0.32
        t = np.linspace(0, dur, int(SR * dur), dtype=np.float32)
        wave = np.sin(2.0 * np.pi * 1000.0 * t) * _env(len(t), 0.006, 0.015) * 0.42
        return wave.astype(np.float32)

    if name == "pop":
        # Snappy UI cutaway pop
        dur = 0.11
        t = np.linspace(0, dur, int(SR * dur), dtype=np.float32)
        freq = 320.0 + 780.0 * (1.0 - np.exp(-t * 35.0))
        phase = 2.0 * np.pi * np.cumsum(freq) / SR
        wave = np.sin(phase) * np.exp(-t * 28.0) * 0.55
        return wave.astype(np.float32)

    if name == "whoosh":
        # Fast camera whip pan
        dur = 0.22
        t = np.linspace(0, dur, int(SR * dur), dtype=np.float32)
        noise = np.random.randn(len(t)).astype(np.float32)
        # Simple moving-average lowpass sweep
        kernel = np.ones(18, dtype=np.float32) / 18.0
        smooth = np.convolve(noise, kernel, mode="same")
        bell = np.maximum(0.0, np.sin(np.pi * t / dur)) ** 1.5
        return (smooth * bell * 0.45).astype(np.float32)

    if name == "rimshot":
        # Punchy ba-dum-tss!
        dur = 0.65
        out = np.zeros(int(SR * dur), dtype=np.float32)
        # Hit 1 (0.0s) snare
        for offset, tone_f, amp in [(0.0, 190.0, 0.5), (0.14, 150.0, 0.55)]:
            idx = int(offset * SR)
            n = int(0.12 * SR)
            t = np.linspace(0, 0.12, n, dtype=np.float32)
            hit = (np.sin(2 * np.pi * tone_f * np.exp(-t * 12) * t) + 0.5 * np.random.randn(n)) * np.exp(-t * 26)
            out[idx : idx + n] += hit.astype(np.float32) * amp
        # Crash (0.28s)
        c_idx = int(0.28 * SR)
        cn = len(out) - c_idx
        ct = np.linspace(0, cn / SR, cn, dtype=np.float32)
        crash = np.random.randn(cn).astype(np.float32) * np.exp(-ct * 7.5) * 0.35
        out[c_idx:] += crash
        return np.clip(out, -0.85, 0.85)

    if name == "crickets":
        dur = 0.75
        t = np.linspace(0, dur, int(SR * dur), dtype=np.float32)
        pulse = (np.sin(2 * np.pi * 16.0 * t) > 0.2).astype(np.float32)
        gate = ((t < 0.25) | ((t > 0.38) & (t < 0.65))).astype(np.float32)
        chirp = np.sin(2 * np.pi * 4350.0 * t) * pulse * gate * 0.18
        return (chirp * _env(len(t), 0.01, 0.05)).astype(np.float32)

    if name == "notif_ping":
        # Crisp modern iOS-style two-tone glass notification ping (instant attention hook!)
        dur = 0.34
        n = int(SR * dur)
        t = np.linspace(0, dur, n, dtype=np.float32)
        out = np.zeros(n, dtype=np.float32)
        for start_s, f1, f2 in [(0.0, 1174.66, 2349.32), (0.095, 1567.98, 3135.96)]:
            i0 = int(start_s * SR)
            lt = np.linspace(0, (n - i0) / SR, n - i0, dtype=np.float32)
            tone = (np.sin(2 * np.pi * f1 * lt) * 0.65 + np.sin(2 * np.pi * f2 * lt) * 0.25) * np.exp(-lt * 14.5)
            out[i0:] += tone.astype(np.float32)
        return (out * 0.52 * _env(n, 0.002, 0.04)).astype(np.float32)

    if name == "stamp_thud":
        # Heavy comic rubber-stamp / gavel impact thud
        dur = 0.32
        t = np.linspace(0, dur, int(SR * dur), dtype=np.float32)
        freq = 165.0 * np.exp(-t * 22.0) + 42.0
        phase = 2.0 * np.pi * np.cumsum(freq) / SR
        body = np.sin(phase) * np.exp(-t * 11.0)
        slap = np.random.randn(len(t)).astype(np.float32) * np.exp(-t * 68.0) * 0.58
        wave = np.tanh((body * 1.5 + slap) * 1.35) * 0.68
        return (wave * _env(len(t), 0.001, 0.05)).astype(np.float32)

    if name == "riser":
        # Tight 0.35s tension pitch-riser leading into a mid-video twist or roast
        dur = 0.35
        t = np.linspace(0, dur, int(SR * dur), dtype=np.float32)
        freq = 220.0 * (2.6 ** (t / dur))
        phase = 2.0 * np.pi * np.cumsum(freq) / SR
        noise = np.random.randn(len(t)).astype(np.float32) * 0.14
        ramp = (t / dur) ** 1.6
        wave = (np.sin(phase) * 0.42 + noise) * ramp * 0.45
        return (wave * _env(len(t), 0.01, 0.015)).astype(np.float32)

    return np.zeros(1, dtype=np.float32)


def generate_lofi_bed(duration_sec: float) -> np.ndarray:
    """Subtle dark late-night apartment lo-fi chord bed + warm room tone (low volume, zero copyright)."""
    n = max(1, int(SR * duration_sec))
    t = np.linspace(0, duration_sec, n, dtype=np.float32)

    # Dark moody neo-noir progression: Am9 -> Fmaj7 -> Dm9 -> E7alt (4 sec per bar)
    chords = [
        [110.0, 164.81, 196.0, 246.94],
        [87.31, 130.81, 164.81, 220.0],
        [73.42, 110.0, 130.81, 164.81],
        [82.41, 123.47, 155.56, 207.65],
    ]
    bar_sec = 3.2
    bed = np.zeros(n, dtype=np.float32)
    for i, start in enumerate(np.arange(0, duration_sec, bar_sec)):
        chord = chords[i % len(chords)]
        i0 = int(start * SR)
        i1 = min(n, int((start + bar_sec) * SR))
        seg_t = np.linspace(0, (i1 - i0) / SR, i1 - i0, dtype=np.float32)
        pad = sum(np.sin(2 * np.pi * f * seg_t) for f in chord) / len(chord)
        # Soft tremolo & gentle envelope
        wobble = 0.88 + 0.12 * np.sin(2 * np.pi * 0.7 * seg_t)
        bed[i0:i1] = pad * wobble * _env(len(seg_t), 0.18, 0.25)

    # Subtle bass pulse
    pulse = np.sin(2 * np.pi * 55.0 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 1.25 * t)) * 0.25
    # Very faint warm vinyl room texture
    crackle = np.random.randn(n).astype(np.float32) * 0.008
    mix = (bed * 0.055 + pulse * 0.028 + crackle) * _env(n, 0.15, 0.35)
    return mix.astype(np.float32)
