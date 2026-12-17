"""Automated tests for Creative Integrity, Topic Vibe-Filtering, Anti-Crutch Judge, Burstiness & Explicit Action Cues."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.comedy_engine import deterministic_score_candidate, normalize_script, select_three_distinct_angles
from src.physics_props import plan_physics_cues
from src.seed_scripts import SEED_BAND_SONGS, SEED_SCRIPTS
from src.trend_harvester import _is_comedy_worthy


class TestCreativeIntegrityAudit(unittest.TestCase):
    def test_01_topic_harvester_filters_vague_queries_and_grim_tragedies(self) -> None:
        self.assertFalse(_is_comedy_worthy("santa fe"))
        self.assertFalse(_is_comedy_worthy("netanyahu"))
        self.assertFalse(_is_comedy_worthy("Three killed in fatal highway shooting"))
        self.assertTrue(
            _is_comedy_worthy("Nicky Hilton's Nanny Ordered the $55 Lobster Salad and Sparked an Etiquette Meltdown")
        )
        self.assertTrue(
            _is_comedy_worthy("Scientists discover octopuses punch passing fish out of pure active spite")
        )

    def test_02_three_distinct_angles_assign_unique_human_interaction_dynamics(self) -> None:
        angles = select_three_distinct_angles()
        self.assertEqual(len(angles), 3)
        self.assertEqual(len({a["genre"] for a in angles}), 3)
        self.assertEqual(len({a["flavor"] for a in angles}), 3)
        self.assertEqual(len({a["lead_character"] for a in angles}), 3)
        self.assertEqual(len({a["interaction_dynamic"] for a in angles}), 3)

    def test_03_judge_rewards_natural_burstiness_and_penalizes_crutch_spam(self) -> None:
        sharp_human_script = normalize_script(
            {
                "title": "Octopus Hater Science",
                "topic": "Marine biologists filming octopuses punching fish out of pure spite",
                "lines": [
                    {"speaker": "MILO", "text": "Marine biologists confirmed octopuses punch passing fish in the face for zero survival benefit.", "emotion": "deadpan", "sfx": "pop", "action": "glasses_push"},
                    {"speaker": "JAX", "text": "Not even for food?", "emotion": "shocked", "sfx": "none"},
                    {"speaker": "MILO", "text": "Pure underwater spite. The official paper literally calls them petty.", "emotion": "deadpan", "sfx": "none"},
                    {"speaker": "ZOE", "text": "Imagine having eight arms and dedicating four of them exclusively to ruining a trout's afternoon.", "emotion": "laughing", "sfx": "boom", "cutaway": "8 ARMS: 100% HATER"},
                    {"speaker": "JAX", "text": "Respect. Give me six extra elbows and neither of you ever finishes a sentence again.", "emotion": "smug", "sfx": "scratch", "action": "slam_couch", "interrupt": True},
                    {"speaker": "ZOE", "text": "You lost a fight to a fitted bedsheet yesterday.", "emotion": "smug", "sfx": "pop", "action": "throw_at_jax"},
                    {"speaker": "MILO", "text": "Also octopuses have nine brains. You're coasting on half.", "emotion": "deadpan", "sfx": "boom", "cutaway": "BRAIN COUNT: 0.5"},
                ],
                "seo": {"title": "Octopuses Punch Fish Out of Spite #shorts", "tags": ["a", "b", "c", "d", "e"], "pinned_comment": "Which animal is the biggest hater?"},
            },
            {"genre": "dark_science", "flavor": "smart_unhinged", "hook_style": "dark_fact_bomb", "lead_character": "MILO"},
        )

        lazy_cliche_script = normalize_script(
            {
                "title": "Cliche Slop",
                "topic": "Marine biologists filming octopuses punching fish out of pure spite",
                "lines": [
                    {"speaker": "JAX", "text": "Bro let's dive in to adulting because my overdraft fee is wild bro.", "emotion": "neutral", "sfx": "none"},
                    {"speaker": "MILO", "text": "Statistically my rent app says main character energy is bad statistically.", "emotion": "deadpan", "sfx": "none"},
                    {"speaker": "ZOE", "text": "Bro I need iced matcha while watching Raid Shadow Legends at Planet Fitness.", "emotion": "neutral", "sfx": "none"},
                    {"speaker": "JAX", "text": "Bro buckle up because statistically my overdraft fee has main character energy.", "emotion": "neutral", "sfx": "none"},
                    {"speaker": "MILO", "text": "Bro that wasn't on my bingo card while checking our rent app today.", "emotion": "deadpan", "sfx": "none"},
                    {"speaker": "ZOE", "text": "Bro let's unpack my iced matcha overdraft fee right now guys.", "emotion": "neutral", "sfx": "none"},
                    {"speaker": "JAX", "text": "Don't forget to like and subscribe bro.", "emotion": "neutral", "sfx": "none"},
                ],
                "seo": {"title": "Cliche #shorts", "tags": ["a", "b", "c", "d", "e"], "pinned_comment": "Thoughts?"},
            },
            {"genre": "dark_science", "flavor": "smart_unhinged", "hook_style": "dark_fact_bomb", "lead_character": "JAX"},
        )

        sharp_scores, _ = deterministic_score_candidate(sharp_human_script)
        cliche_scores, notes = deterministic_score_candidate(lazy_cliche_script)
        self.assertGreater(sharp_scores["dark_wit_originality"], 8.5)
        self.assertLess(cliche_scores["dark_wit_originality"], 2.0)
        self.assertGreater(sharp_scores["banter_chemistry"], cliche_scores["banter_chemistry"] + 0.8)
        self.assertTrue(any("Overused 'bro'" in n for n in notes))

    def test_04_explicit_script_actions_drive_pymunk_stunt_planner(self) -> None:
        seats = {"JAX": (235, 948), "MILO": (540, 928), "ZOE": (845, 948)}
        placed = [
            {"index": 0, "speaker": "ZOE", "text": "Catch this!", "action": "throw_at_milo", "start": 1.0, "end": 2.4},
            {"index": 1, "speaker": "JAX", "text": "Unacceptable!", "action": "slam_couch", "start": 3.0, "end": 4.5},
        ]
        cues = plan_physics_cues({"title": "Lobster"}, placed, [], seats, 6.0, is_band_gig=False)
        types = {(c["type"], c["actor"], c.get("target_char")) for c in cues}
        self.assertIn(("THROW", "ZOE", "MILO"), types)
        self.assertIn(("COUCH_SLAM", "JAX", None), types)

    def test_05_seed_banks_are_clean_and_diverse(self) -> None:
        self.assertGreaterEqual(len(SEED_SCRIPTS), 24)
        self.assertGreaterEqual(len(SEED_BAND_SONGS), 12)
        # Ensure we wiped out repetitive crutches and lazy generic openers/endings!
        all_text = " ".join(l["text"].lower() for s in SEED_SCRIPTS for l in s["lines"])
        self.assertNotIn("iced matcha", all_text)
        self.assertNotIn("overdraft", all_text)
        self.assertNotIn("rent app", all_text)
        self.assertNotIn("fun biology fact", all_text)
        self.assertNotIn("say that to my face", all_text)

    def test_06_visual_pattern_interrupts_and_new_sfx_render_cleanly(self) -> None:
        import numpy as np
        from PIL import Image
        from src.sfx_engine import synth_sfx
        from src.video_renderer import _draw_cutaway_card, _load_font

        for sfx_name in ("notif_ping", "stamp_thud", "riser", "boom", "scratch"):
            wav = synth_sfx(sfx_name)
            self.assertGreater(len(wav), 1000)
            self.assertFalse(bool(np.isnan(wav).any()), f"{sfx_name} produced NaN")

        fnt = _load_font(40, bold=True)
        for style, txt in [
            ("phone_notif", "MOM: Why did Jax say you passed??"),
            ("breaking_news", "BREAKING: MAN LOSES FIGHT TO OTTER"),
            ("price_receipt", "RECEIPT: SUN GAZING COURSE $79.99"),
            ("comic_stamp", "ZOE'S LEGAL STATUS: DECEASED"),
            ("meme_card", "CERTIFIED 3 AM CHAOS"),
        ]:
            canvas = Image.new("RGBA", (1080, 1920), (15, 16, 24, 255))
            _draw_cutaway_card(canvas, txt, 0.25, (251, 113, 133), fnt, style=style, frame_idx=4)
            arr = np.array(canvas)
            self.assertGreater(int(np.sum(arr[:, :, 0] > 180)), 500, f"Style {style} did not render visible pixels")


if __name__ == "__main__":
    unittest.main()
