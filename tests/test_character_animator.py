"""Automated tests for the Neo-Cel 2.5D Puppet Mesh, Personality Physics, Social Listeners & 6-Viseme Rig."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.character_animator import (
    _classify_word_viseme,
    draw_expressive_brows_and_glint,
    draw_viseme_mouth,
    simulate_cast_performance,
    warp_character_puppet_mesh,
)
from src.sprite_prep import prepare_all_sprites


class TestCharacterAnimator(unittest.TestCase):
    def test_01_six_viseme_phoneme_classification(self) -> None:
        self.assertEqual(_classify_word_viseme("bro", 0.10, 0.45), "MM")
        self.assertEqual(_classify_word_viseme("bro", 0.55, 0.45), "OO")
        self.assertEqual(_classify_word_viseme("three", 0.10, 0.45), "FF")
        self.assertEqual(_classify_word_viseme("cheese", 0.50, 0.40), "EE")
        self.assertEqual(_classify_word_viseme("laugh", 0.45, 0.50), "AA")
        self.assertEqual(_classify_word_viseme("silence", 0.50, 0.02), "IDLE")

    def test_02_distinct_personalities_listener_gaze_and_interrupt_flinch(self) -> None:
        fps = 30
        total_frames = 90  # 3.0s
        placed_lines = [
            {
                "index": 0,
                "speaker": "JAX",
                "text": "Bro look at my crypto chart!",
                "emotion": "unhinged",
                "sfx": "pop",
                "interrupt": False,
                "start": 0.10,
                "end": 1.30,
                "words": [
                    {"word": "Bro", "start": 0.10, "end": 0.45},
                    {"word": "look", "start": 0.45, "end": 0.85},
                    {"word": "chart!", "start": 0.85, "end": 1.30},
                ],
            },
            {
                "index": 1,
                "speaker": "ZOE",
                "text": "Stop talking immediately.",
                "emotion": "smug",
                "sfx": "rimshot",
                "interrupt": True,
                "start": 1.35,
                "end": 2.45,
                "words": [
                    {"word": "Stop", "start": 1.35, "end": 1.80},
                    {"word": "talking.", "start": 1.80, "end": 2.45},
                ],
            },
            {
                "index": 2,
                "speaker": "MILO",
                "text": "Statistically doomed.",
                "emotion": "deadpan",
                "sfx": "boom",
                "interrupt": False,
                "start": 2.50,
                "end": 2.95,
                "words": [{"word": "Statistically", "start": 2.50, "end": 2.95}],
            },
        ]
        envelopes = {
            "JAX": [0.65 if 3 <= f <= 38 else 0.0 for f in range(total_frames)],
            "ZOE": [0.60 if 41 <= f <= 73 else 0.0 for f in range(total_frames)],
            "MILO": [0.55 if 75 <= f <= 88 else 0.0 for f in range(total_frames)],
        }
        sfx_events = [{"sfx": "rimshot", "time": 2.46, "line_idx": 1}]
        seat_centers = {"JAX": (235, 948), "MILO": (540, 928), "ZOE": (845, 948)}

        traj = simulate_cast_performance(
            placed_lines=placed_lines,
            sfx_events=sfx_events,
            envelopes=envelopes,
            beat_pulse=[0.0] * total_frames,
            seat_centers=seat_centers,
            total_frames=total_frames,
            fps=fps,
            is_band_gig=False,
        )

        # 1. While JAX (left, x=235) speaks (frames 10..35), MILO and ZOE turn gaze left (negative yaw)!
        milo_yaw_during_jax = np.mean([traj["MILO"][f]["yaw"] for f in range(15, 35)])
        zoe_yaw_during_jax = np.mean([traj["ZOE"][f]["yaw"] for f in range(15, 35)])
        self.assertLess(milo_yaw_during_jax, -0.30)
        self.assertLess(zoe_yaw_during_jax, -0.45)

        # 2. When ZOE interrupts JAX at t=1.35s (frame ~41), JAX flinches away (negative lean_x recoil)!
        jax_recoil_min = min(traj["JAX"][f]["lean_x"] for f in range(41, 50))
        self.assertLess(jax_recoil_min, -3.0)

        # 3. JAX is significantly more animated in head tilt range than deadpan MILO!
        jax_tilt_std = float(np.std([p["tilt_deg"] for p in traj["JAX"]]))
        milo_tilt_std = float(np.std([p["tilt_deg"] for p in traj["MILO"]]))
        self.assertGreater(jax_tilt_std, milo_tilt_std * 1.4)

        # 4. MILO triggers his signature glasses glint when his deadpan line starts (~frame 76)!
        max_milo_glint = max(traj["MILO"][f]["glint_prog"] for f in range(74, 88))
        self.assertGreater(max_milo_glint, 0.2)

    def test_03_puppet_mesh_keeps_hips_grounded_while_head_articulates(self) -> None:
        meta = prepare_all_sprites(force=False)
        sp = Image.open(meta["JAX"]["sprite_path"]).convert("RGBA")
        sp = draw_viseme_mouth(sp, (250, 255), tuple(meta["JAX"]["skin_rgb"]), 0.7, "AA", "unhinged")
        sp = draw_expressive_brows_and_glint(sp, meta["JAX"]["eye_anchor"], tuple(meta["JAX"]["skin_rgb"]), "smug", -1.0)

        neutral_pose = {
            "lean_x": 0.0, "squash_y": 0.0, "shrug": 0.0,
            "tilt_deg": 0.0, "nod_px": 0.0, "yaw": 0.0, "hair_lag_x": 0.0,
        }
        active_pose = {
            "lean_x": 22.0, "squash_y": 0.04, "shrug": 10.0,
            "tilt_deg": 10.5, "nod_px": -14.0, "yaw": 0.8, "hair_lag_x": -12.0,
        }
        w_neutral = np.array(warp_character_puppet_mesh(sp, "JAX", neutral_pose, 0.90))
        w_active = np.array(warp_character_puppet_mesh(sp, "JAX", active_pose, 0.90))

        h = w_neutral.shape[0]
        # Top half (head & hair) should move dramatically; bottom 10% (hips/couch base) stays planted!
        head_diff = float(np.mean(np.abs(w_active[: h // 2].astype(np.float32) - w_neutral[: h // 2].astype(np.float32))))
        hip_diff = float(np.mean(np.abs(w_active[int(h * 0.88) :].astype(np.float32) - w_neutral[int(h * 0.88) :].astype(np.float32))))
        self.assertGreater(head_diff, 8.0)
        self.assertGreater(head_diff, hip_diff * 6.0)


if __name__ == "__main__":
    unittest.main()
