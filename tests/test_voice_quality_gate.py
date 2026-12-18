"""Automated test suite for Kokoro-82M Human Voices, Natural Pacing, Chorus Clarity & 5-Metric Voice QA Gates."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.db import get_conn, init_db, utc_now
from src.music_engine import build_band_gig_audio_track
from src.pipeline import gate_and_render_slot_winner
from src.sfx_engine import SR
from src.speech_humanizer import humanize_spoken_text
from src.tiktok_client import BlockedTikTokAccountError, TIKTOK
from src.tts_engine import build_audio_track
from src.voice_quality_gate import evaluate_audio_human_quality


class TestVoiceQualityAndHumanization(unittest.TestCase):
    def test_01_speech_humanizer_natural_phrasing(self) -> None:
        raw = "Wait AI CEOs do not care that my bank balance is -$14.82 after buying a PS5 and 300MG cold brew!"
        spoken = humanize_spoken_text(raw, emotion="shocked", is_singing=False)
        self.assertIn("Wait, ", spoken)
        self.assertIn("A.I.", spoken)
        self.assertIn("C.E.O.s", spoken)
        self.assertIn("don't", spoken)
        self.assertIn("negative 14 dollars and 82 cents", spoken)
        self.assertIn("PlayStation 5", spoken)
        self.assertIn("three hundred milligrams", spoken)

        # Verify Milo receives upbeat nervous laughs & uplifted exclamation cadence (never gloomy flat periods)
        milo_spoken = humanize_spoken_text(
            "Statistically if you don't open the banking app, the debt remains theoretical.",
            emotion="laughing",
            is_singing=False,
            speaker="MILO",
        )
        self.assertTrue(
            ("ha ha" in milo_spoken.lower()) or ("haha" in milo_spoken.lower()),
            f"Expected Milo nervous chuckle in: {milo_spoken}",
        )
        self.assertTrue(
            milo_spoken.endswith(("!", "?")),
            f"Expected uplifted non-flat ending for Milo: {milo_spoken}",
        )
        # Verify 'Wait...' lines never double up 'wait, wait'
        milo_wait = humanize_spoken_text(
            "Wait—did you know crows hold grudges for 17 years?",
            emotion="laughing",
            is_singing=False,
            speaker="MILO",
        )
        self.assertNotIn("wait, wait", milo_wait.lower())

    def test_02_kokoro_couch_banter_passes_5_metric_gate_with_zero_overlap(self) -> None:
        lines = [
            {
                "speaker": "JAX",
                "text": "Bro my bank app just sent me a wellness check because my balance hit twelve bucks.",
                "emotion": "shocked",
                "sfx": "pop",
                "interrupt": False,
            },
            {
                "speaker": "ZOE",
                "text": "Honestly you spent forty dollars on artisanal oat milk yesterday, that's natural selection.",
                "emotion": "smug",
                "sfx": "none",
                "interrupt": True,
            },
            {
                "speaker": "MILO",
                "text": "Statistically if you don't open the banking app, the debt remains theoretical.",
                "emotion": "deadpan",
                "sfx": "rimshot",
                "interrupt": True,
            },
        ]
        with tempfile.TemporaryDirectory(prefix="couchrot_test_couch_") as td:
            wav_path = Path(td) / "couch_test.wav"
            tl = build_audio_track(lines, wav_path, fps=30, run_quality_gate=True)
            vq = tl["voice_quality"]
            print("\n[COUCH GATE REPORT]", json.dumps(vq, indent=2))

            self.assertIn(tl["voice_engine"], {"pocket-tts-neural", "edge-multilingual-hd", "kokoro-82m"})
            self.assertIsNotNone(vq)
            self.assertTrue(vq["passed"], f"Couch banter should pass gate, got failures: {vq['failures']}")
            self.assertGreaterEqual(vq["human_voice_score"], 80.0)
            self.assertEqual(vq["metrics"]["collision_pct"], 0.0)
            self.assertGreaterEqual(vq["metrics"]["words_per_second"], 1.80)
            self.assertLessEqual(vq["metrics"]["words_per_second"], 3.95)
            self.assertTrue(vq["metrics"]["asr_verified"])
            self.assertGreaterEqual(vq["metrics"]["intelligibility_score"], 80.0)
            self.assertGreaterEqual(len(tl.get("audience_laughs", [])), 1, "Subtle background audience laughs should trigger on punchlines")

    def test_03_kokoro_band_gig_chorus_clarity_and_visual_unison(self) -> None:
        lines = [
            {
                "speaker": "JAX",
                "section": "verse",
                "text": "My landlord raised the rent for a painted brick wall!",
                "emotion": "angry",
                "sfx": "pop",
            },
            {
                "speaker": "MILO",
                "section": "verse",
                "text": "We eat ice cubes for dinner in a closet down the hall!",
                "emotion": "deadpan",
                "sfx": "none",
            },
            {
                "speaker": "ALL",
                "section": "chorus",
                "text": "Broke at three in the morning and we still rock the stage!",
                "emotion": "unhinged",
                "sfx": "boom",
            },
        ]
        with tempfile.TemporaryDirectory(prefix="couchrot_test_gig_") as td:
            wav_path = Path(td) / "gig_test.wav"
            tl = build_band_gig_audio_track(lines, "punk_garage", wav_path, fps=30, run_quality_gate=True)
            vq = tl["voice_quality"]
            print("\n[BAND GIG GATE REPORT]", json.dumps(vq, indent=2))

            self.assertIn(tl["voice_engine"], {"pocket-tts-neural", "edge-multilingual-hd", "kokoro-82m"})
            self.assertTrue(vq["passed"], f"Band gig should pass gate, got failures: {vq['failures']}")
            self.assertEqual(vq["metrics"]["collision_pct"], 0.0)
            self.assertGreaterEqual(vq["metrics"]["vocal_snr_db"], 5.5)
            self.assertGreaterEqual(vq["metrics"]["intelligibility_score"], 72.0)
            self.assertGreaterEqual(len(tl.get("audience_laughs", [])), 1, "Band gig should include live club audience laugh/cheer")

            # Verify all 3 characters visually rock/sing together during the "ALL" chorus!
            chorus_line = tl["lines"][2]
            c_frame_start = int(chorus_line["start"] * 30) + 3
            c_frame_end = int(chorus_line["end"] * 30) - 2
            for member in ("JAX", "MILO", "ZOE"):
                max_mouth = max(tl["envelopes"][member][c_frame_start:c_frame_end])
                self.assertGreater(max_mouth, 0.25, f"{member} should visually sing during ALL chorus")

    def test_04_negative_gates_reject_robotic_fast_and_overlapping_audio(self) -> None:
        n = SR * 3
        t = np.linspace(0, 3.0, n, dtype=np.float32)
        # Clipped square-ish monotone robot signal + simultaneous colliding speakers + rushed 5.0 WPS metadata
        robot_wave = np.sign(np.sin(2.0 * np.pi * 150.0 * t)).astype(np.float32) * 0.5
        colliding_tracks = {
            "JAX": robot_wave.copy(),
            "MILO": robot_wave.copy(),
            "ZOE": robot_wave.copy(),
        }
        backing = np.zeros(n, dtype=np.float32) + 0.01
        rushed_lines = [
            {
                "speaker": "JAX",
                "text": "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen",
                "start": 0.0,
                "end": 2.4,  # 6.25 WPS -> way too fast!
            }
        ]
        with tempfile.TemporaryDirectory(prefix="couchrot_neg_") as td:
            wav_path = Path(td) / "bad_robot.wav"
            pcm16 = (np.stack([robot_wave, robot_wave], axis=1) * 32767.0).astype(np.int16)
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(SR)
                wf.writeframes(pcm16.tobytes())

            vq = evaluate_audio_human_quality(
                audio_wav=wav_path,
                placed_lines=rushed_lines,
                vocal_mono=robot_wave,
                backing_mono=backing,
                unaligned_speaker_tracks=colliding_tracks,
                is_band_gig=False,
                voice_engine_used="robot_test",
            )
            print("\n[NEGATIVE GATE REPORT]", json.dumps(vq, indent=2))
            self.assertFalse(vq["passed"])
            joined = " | ".join(vq["failures"])
            self.assertIn("PACE_TOO_FAST", joined)
            self.assertIn("SIMULTANEOUS_TALK_COLLISION", joined)
            self.assertIn("MONOTONE_ROBOTIC_PITCH", joined)
            self.assertIn("HARSH_CLIPPED_VOICE_DYNAMICS", joined)

    def test_05_gatekeeper_promotes_passing_runner_up_candidate(self) -> None:
        init_db()
        now = utc_now()
        dummy_lines = json.dumps([{"speaker": "JAX", "text": "Testing voice promotion gate.", "emotion": "smug"}])
        dummy_seo = json.dumps({"youtube_title": "Test", "hashtags": ["#shorts"]})
        dummy_scores = json.dumps({"overall": 90})

        with get_conn() as conn:
            cur = conn.execute(
                "INSERT INTO slots (slot_key, scheduled_for, status, created_at, updated_at) VALUES (?, ?, 'judged', ?, ?)",
                (f"test_voice_gate_{now}_{np.random.randint(1000,9999)}", now, now, now),
            )
            slot_id = int(cur.lastrowid)
            c1 = int(
                conn.execute(
                    """
                    INSERT INTO candidates (slot_id, candidate_index, title, episode_type, genre, flavor, hook_style,
                        lead_character, topic, script_json, seo_json, scores_json, total_score, judge_roast, is_winner, llm_backend, created_at)
                    VALUES (?, 1, 'Robotic Cand 1', 'couch', 'tech', 'deadpan', 'confession', 'JAX', 'test', ?, ?, ?, 94.0, 'roast', 1, 'seed', ?)
                    """,
                    (slot_id, dummy_lines, dummy_seo, dummy_scores, now),
                ).lastrowid
            )
            c2 = int(
                conn.execute(
                    """
                    INSERT INTO candidates (slot_id, candidate_index, title, episode_type, genre, flavor, hook_style,
                        lead_character, topic, script_json, seo_json, scores_json, total_score, judge_roast, is_winner, llm_backend, created_at)
                    VALUES (?, 2, 'Human Cand 2', 'couch', 'tech', 'deadpan', 'confession', 'MILO', 'test', ?, ?, ?, 91.5, 'roast', 0, 'seed', ?)
                    """,
                    (slot_id, dummy_lines, dummy_seo, dummy_scores, now),
                ).lastrowid
            )
            conn.execute("UPDATE slots SET winner_candidate_id = ? WHERE id = ?", (c1, slot_id))

        def fake_synth_audit(cand, pace_scale=1.0):
            if cand["id"] == c1:
                return {
                    "audio_path": "fake1.wav",
                    "voice_quality": {
                        "passed": False,
                        "human_voice_score": 52.0,
                        "failures": ["MONOTONE_ROBOTIC_PITCH"],
                    },
                }
            return {
                "audio_path": "fake2.wav",
                "voice_quality": {
                    "passed": True,
                    "human_voice_score": 93.4,
                    "failures": [],
                },
            }

        def fake_render(cid, prebuilt_timeline=None):
            return {"id": cid, "slot_id": slot_id, "voice_quality": prebuilt_timeline["voice_quality"]}

        try:
            with patch("src.pipeline._synthesize_and_audit_candidate_audio", side_effect=fake_synth_audit), patch(
                "src.pipeline.render_candidate_by_id", side_effect=fake_render
            ):
                winner = gate_and_render_slot_winner(slot_id)
                self.assertEqual(winner["id"], c2)

            with get_conn() as conn:
                slot_row = conn.execute("SELECT winner_candidate_id FROM slots WHERE id = ?", (slot_id,)).fetchone()
                c1_row = conn.execute("SELECT is_winner FROM candidates WHERE id = ?", (c1,)).fetchone()
                c2_row = conn.execute("SELECT is_winner FROM candidates WHERE id = ?", (c2,)).fetchone()
                self.assertEqual(slot_row["winner_candidate_id"], c2)
                self.assertEqual(c1_row["is_winner"], 0)
                self.assertEqual(c2_row["is_winner"], 1)
        finally:
            with get_conn() as conn:
                conn.execute("DELETE FROM candidates WHERE slot_id = ?", (slot_id,))
                conn.execute("DELETE FROM slots WHERE id = ?", (slot_id,))

    def test_06_tiktok_account_guardrail_blocks_reform_boy_in_london(self) -> None:
        with self.assertRaises(BlockedTikTokAccountError):
            TIKTOK.assert_account_allowed(username="valma2025", nickname="Reform boy in London")
        with self.assertRaises(BlockedTikTokAccountError):
            TIKTOK.assert_account_allowed(username="reform_boy_in_london", nickname="Reform")
        with self.assertRaises(BlockedTikTokAccountError):
            TIKTOK.assert_account_allowed(open_id="-000ziBJMU2IjmeJEquFhBdyIFtwKMctla9L")
        # Brand-new dedicated COUCH ROT channel passes cleanly!
        TIKTOK.assert_account_allowed(open_id="new_couch_rot_open_id", username="couchrotcomedy", nickname="COUCH ROT")


if __name__ == "__main__":
    unittest.main()
