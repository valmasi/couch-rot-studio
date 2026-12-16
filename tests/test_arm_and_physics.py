"""Automated unit tests for 2-Bone IK Articulated Arms/Hands & Pymunk 2D Slapstick Physics Props."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.arm_rig import _build_supersampled_hand, simulate_character_arms, solve_2bone_ik
from src.character_animator import simulate_cast_performance
from src.physics_props import build_cel_prop_sprite, simulate_pymunk_props


class TestArmRigAndPymunkProps(unittest.TestCase):
    def test_01_two_bone_ik_exact_lengths_and_hand_poses(self) -> None:
        sh = (200.0, 700.0)
        tgt = (310.0, 760.0)
        elb, wr = solve_2bone_ik(sh, tgt, 95.0, 90.0, bend_sign=1.0)
        d1 = math.hypot(elb[0] - sh[0], elb[1] - sh[1])
        d2 = math.hypot(wr[0] - elb[0], wr[1] - elb[1])
        self.assertAlmostEqual(d1, 95.0, delta=0.5)
        self.assertAlmostEqual(d2, 90.0, delta=0.5)

        for pose in ("OPEN_GESTURE", "POINT", "FIST_SLAM", "THROW_RELEASE", "PALM_SHRUG", "ROCK_HORNS"):
            im = _build_supersampled_hand(pose, (225, 175, 140), flip_x=False)
            self.assertEqual(im.width, im.height)
            self.assertGreaterEqual(im.width, 100)
            self.assertGreater(int(np.sum(np.array(im)[:, :, 3] > 50)), 400)

        for kind in ("EXPLORER_GUITAR", "GOLD_VINTAGE_MIC", "ENERGY_CAN", "SMARTPHONE", "COFFEE_MUG", "PIZZA_SLICE"):
            sp, hull, mass, elast = build_cel_prop_sprite(kind)
            self.assertGreater(len(hull), 2)
            self.assertGreater(mass, 0.5)
            self.assertGreater(int(np.sum(np.array(sp)[:, :, 3] > 50)), 400)

    def test_02_couch_slam_and_ballistic_throw_head_bonk_in_pymunk(self) -> None:
        fps = 30
        total_frames = 120  # 4.0s
        seat_centers = {"JAX": (235, 948), "MILO": (540, 928), "ZOE": (845, 948)}
        placed_lines = [
            {
                "index": 0,
                "speaker": "JAX",
                "text": "I am slamming this couch and throwing my phone!",
                "emotion": "angry",
                "sfx": "boom",
                "start": 0.2,
                "end": 3.5,
                "words": [{"word": "slamming", "start": 0.2, "end": 3.5}],
            }
        ]
        envelopes = {k: [0.6 if k == "JAX" else 0.0] * total_frames for k in ("JAX", "MILO", "ZOE")}
        cast_traj = simulate_cast_performance(
            placed_lines=placed_lines,
            sfx_events=[],
            envelopes=envelopes,
            beat_pulse=[0.0] * total_frames,
            seat_centers=seat_centers,
            total_frames=total_frames,
            fps=fps,
            is_band_gig=False,
        )
        cues = [
            {"type": "COUCH_SLAM", "actor": "JAX", "prop": "COFFEE_MUG", "time": 0.70},
            {
                "type": "THROW",
                "actor": "JAX",
                "target_char": "ZOE",
                "target_x": seat_centers["ZOE"][0],
                "target_y": seat_centers["ZOE"][1] - 110,
                "prop": "SMARTPHONE",
                "time": 2.00,
            },
        ]
        arm_tracks = simulate_character_arms(
            cast_trajectories=cast_traj,
            placed_lines=placed_lines,
            seat_centers=seat_centers,
            physics_cues=cues,
            total_frames=total_frames,
            fps=fps,
            is_band_gig=False,
        )
        zoe_lean_before = [p["lean_x"] for p in cast_traj["ZOE"]]
        sim = simulate_pymunk_props(
            candidate={"title": "Crypto Crash", "topic": "bank app", "genre": "tech"},
            physics_cues=cues,
            cast_trajectories=cast_traj,
            arm_tracks=arm_tracks,
            seat_centers=seat_centers,
            total_frames=total_frames,
            fps=fps,
            is_band_gig=False,
        )

        # 1. Verify resting couch props were launched high into the air by COUCH_SLAM at t=0.70s!
        resting_can = sim["props"][0]
        min_y_after_slam = min(resting_can["frames"][f][1] for f in range(21, 45) if f in resting_can["frames"])
        self.assertLess(min_y_after_slam, 1020.0, "COUCH_SLAM should launch resting props high above y=1148")

        # 2. Verify thrown SMARTPHONE hit ZOE's head collider, triggered CHAR_BONK, and knocked Zoe's head back!
        bonks = [ev for ev in sim["impact_fx"] if ev["kind"] == "CHAR_BONK" and ev["target"] == "ZOE"]
        self.assertGreaterEqual(len(bonks), 1, "Thrown prop should collide with Zoe's head collider in Pymunk")
        zoe_lean_delta = max(abs(cast_traj["ZOE"][f]["lean_x"] - zoe_lean_before[f]) for f in range(60, 95))
        self.assertGreater(zoe_lean_delta, 8.0, "Pymunk head collision should inject 2.5D knockback recoil on Zoe")

    def test_03_band_gig_guitar_drop_bounces_and_sparks_on_stage(self) -> None:
        fps = 30
        total_frames = 90  # 3.0s
        seat_centers = {"MILO": (215, 965), "JAX": (540, 955), "ZOE": (865, 965)}
        placed_lines = [
            {
                "index": 0,
                "speaker": "ALL",
                "section": "chorus",
                "text": "Drop the guitar on the stage!",
                "emotion": "unhinged",
                "sfx": "boom",
                "start": 0.2,
                "end": 2.8,
                "words": [{"word": "Drop", "start": 0.2, "end": 2.8}],
            }
        ]
        envelopes = {k: [0.65] * total_frames for k in ("JAX", "MILO", "ZOE")}
        cast_traj = simulate_cast_performance(
            placed_lines=placed_lines,
            sfx_events=[],
            envelopes=envelopes,
            beat_pulse=[0.5] * total_frames,
            seat_centers=seat_centers,
            total_frames=total_frames,
            fps=fps,
            is_band_gig=True,
            gig_bpm=122.0,
        )
        cues = [{"type": "GUITAR_DROP", "actor": "JAX", "prop": "EXPLORER_GUITAR", "time": 1.0}]
        arm_tracks = simulate_character_arms(
            cast_trajectories=cast_traj,
            placed_lines=placed_lines,
            seat_centers=seat_centers,
            physics_cues=cues,
            total_frames=total_frames,
            fps=fps,
            is_band_gig=True,
        )
        # After t=1.0s (frame 35), Jax's band guitar is dropped and both IK arms throw ROCK_HORNS!
        self.assertTrue(arm_tracks["JAX"][38]["instrument_dropped"])
        self.assertEqual(arm_tracks["JAX"][38]["hand_L"], "ROCK_HORNS")
        self.assertEqual(arm_tracks["JAX"][38]["hand_R"], "ROCK_HORNS")

        sim = simulate_pymunk_props(
            candidate={"title": "Punk Gig", "episode_type": "band_gig", "gig_style": "punk_garage"},
            physics_cues=cues,
            cast_trajectories=cast_traj,
            arm_tracks=arm_tracks,
            seat_centers=seat_centers,
            total_frames=total_frames,
            fps=fps,
            is_band_gig=True,
        )
        guitar = sim["props"][0]
        self.assertEqual(guitar["kind"], "EXPLORER_GUITAR")
        # Falls from y~1007 down to stage deck y~1400, hits stage with sparks, and rotates!
        ys = [st[1] for st in guitar["frames"].values()]
        angs = [st[2] for st in guitar["frames"].values()]
        self.assertGreater(max(ys), 1340.0)
        self.assertGreater(max(angs) - min(angs), 0.5)
        sparks = [ev for ev in sim["impact_fx"] if ev["kind"] == "SURFACE_SPARK"]
        self.assertGreaterEqual(len(sparks), 1)


if __name__ == "__main__":
    unittest.main()
