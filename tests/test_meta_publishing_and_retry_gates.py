"""
Comprehensive End-to-End Automated Test Suite for:
  1. Official Instagram Reels Resumable Binary Upload (rupload.facebook.com -> poll -> media_publish)
  2. Official Facebook Page Reels 3-Step Binary Upload (start -> rupload -> finish)
  3. Meta OAuth2 3-Step Never-Expiring Page Token Ladder & IG Business Auto-Discovery
  4. All 6 Pre-Flight Control Gates (Media/Codec, Voice QA, Personal Account Block, Quota, Circuit Breaker, Idempotency)
  5. Staggered 3-Attempt Retry State Machine across DIFFERENT time windows (T+0m -> T+15m -> T+75m -> dead_letter)
  6. In-Flight Meta Container Reconciliation (finishes IN_PROGRESS without re-uploading bytes!)
  7. Live Webhook Bridge HTTP Upload + Dashboard & Scheduler API Verification
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dashboard import app
from src.db import get_conn, init_db, utc_now
from src.meta_client import (
    BlockedMetaAccountError,
    MetaClient,
    format_facebook_caption,
    format_instagram_caption,
)
from src.pipeline import (
    process_due_meta_retries,
    publish_slot_to_facebook,
    publish_slot_to_instagram,
)
from src.publish_gates import (
    PUBLISH_ENGINE,
    PublishError,
    classify_publish_error,
    probe_reel_media_integrity,
)
from src.scheduler import create_scheduler

PILOT_MP4 = ROOT / "output" / "slot_1_cand_1_1" / "short.mp4"


class FakeResp:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self) -> dict:
        return self._payload


def _insert_temp_slot(video_path: str, voice_score: float = 98.5, voice_passed: int = 1) -> tuple[int, int]:
    now = utc_now()
    with get_conn() as conn:
        slot_id = int(
            conn.execute(
                "INSERT INTO slots (slot_key, scheduled_for, status, created_at, updated_at) VALUES (?, ?, 'rendered', ?, ?)",
                (f"test_meta_slot_{now}_{id(video_path)}_{datetime.now().microsecond}", now, now, now),
            ).lastrowid
        )
        cand_id = int(
            conn.execute(
                """
                INSERT INTO candidates (
                    slot_id, candidate_index, title, episode_type, genre, flavor, hook_style,
                    lead_character, topic, script_json, seo_json, scores_json, total_score,
                    judge_roast, is_winner, video_path, duration_sec, voice_score, voice_passed, created_at
                ) VALUES (?, 1, 'Meta Test Short', 'couch', 'dark_science', 'deadpan_razor',
                          'dark_fact_bomb', 'JAX', 'test', '[]', ?, '{}', 92.0, 'roast', 1, ?, 35.0, ?, ?, ?)
                """,
                (
                    slot_id,
                    json.dumps(
                        {
                            "title": "Octopuses Punch Fish For Fun #shorts",
                            "pinned_comment": "Who in your friend group is the octopus?",
                            "tags": ["dark humor", "science facts", "shorts"],
                        }
                    ),
                    video_path,
                    voice_score,
                    voice_passed,
                    now,
                ),
            ).lastrowid
        )
        conn.execute("UPDATE slots SET winner_candidate_id = ? WHERE id = ?", (cand_id, slot_id))
    return slot_id, cand_id


def _cleanup_temp_slots(slot_ids: list[int]) -> None:
    with get_conn() as conn:
        for sid in slot_ids:
            conn.execute("DELETE FROM publish_attempt_log WHERE slot_id = ?", (sid,))
            conn.execute("DELETE FROM publish_jobs WHERE slot_id = ?", (sid,))
            conn.execute("DELETE FROM candidates WHERE slot_id = ?", (sid,))
            conn.execute("DELETE FROM slots WHERE id = ?", (sid,))


class TestMetaPublishingAndRetryGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        init_db()
        assert PILOT_MP4.exists(), f"Pilot MP4 required for media gate tests: {PILOT_MP4}"

    def test_01_media_preflight_gate_and_captions(self) -> None:
        # Valid rendered COUCH ROT 1080x1920 H.264/AAC Reel passes Gate 1 cleanly!
        chk = probe_reel_media_integrity(PILOT_MP4)
        self.assertTrue(chk["passed"], f"Pilot MP4 should pass Meta Reel spec: {chk['issues']}")
        self.assertEqual(chk["info"]["video_codec"], "h264")
        self.assertEqual(chk["info"]["audio_codec"], "aac")
        self.assertEqual(chk["info"]["width"], 1080)
        self.assertEqual(chk["info"]["height"], 1920)
        self.assertGreaterEqual(chk["info"]["duration_sec"], 3.0)
        self.assertLessEqual(chk["info"]["duration_sec"], 90.0)

        # Corrupt / non-MP4 file MUST be rejected before touching Meta API!
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "corrupt.mp4"
            bad.write_bytes(b"NOT_A_REAL_VIDEO" * 50)
            bad_chk = probe_reel_media_integrity(bad)
            self.assertFalse(bad_chk["passed"])
            self.assertTrue(any("ftyp" in i or "too small" in i for i in bad_chk["issues"]))

        # Captions strip #shorts and add platform-native hashtags
        seo = {"title": "Dark Joke #shorts", "pinned_comment": "Agree?", "tags": ["darkhumor", "shorts"]}
        ig_cap = format_instagram_caption("Dark Joke", seo)
        fb_cap = format_facebook_caption("Dark Joke", seo)
        self.assertNotIn("#shorts", ig_cap.lower())
        self.assertIn("#reels", ig_cap.lower())
        self.assertNotIn("#shorts", fb_cap.lower())
        self.assertIn("#Reels", fb_cap)

    def test_02_meta_oauth_never_expiring_page_token_and_account_block(self) -> None:
        client = MetaClient()
        with tempfile.TemporaryDirectory() as td:
            tmp_tok = Path(td) / "meta_token.json"
            tmp_state = Path(td) / "meta_oauth_state.json"

            def fake_get(url: str, **kwargs):
                params = kwargs.get("params") or {}
                if "oauth/access_token" in url and params.get("code"):
                    return FakeResp(200, {"access_token": "short_user_tok_1"})
                if "oauth/access_token" in url and params.get("grant_type") == "fb_exchange_token":
                    return FakeResp(200, {"access_token": "long_user_tok_60d", "expires_in": 5184000})
                if "/me/accounts" in url:
                    return FakeResp(
                        200,
                        {
                            "data": [
                                {
                                    "id": "111000111",
                                    "name": "Reform boy in London",
                                    "access_token": "personal_page_tok_blocked",
                                    "instagram_business_account": {"id": "ig_personal", "username": "valma2025"},
                                },
                                {
                                    "id": "999888777",
                                    "name": "COUCH ROT Comedy",
                                    "access_token": "never_expiring_couchrot_page_tok",
                                    "instagram_business_account": {
                                        "id": "1784140000999",
                                        "username": "couchrotcomedy",
                                        "name": "COUCH ROT",
                                    },
                                },
                            ]
                        },
                    )
                raise AssertionError(f"Unexpected GET {url}")

            with patch("src.meta_client.SETTINGS.meta_token_path", tmp_tok), patch(
                "src.meta_client.META_OAUTH_STATE_FILE", tmp_state
            ), patch.object(
                client,
                "get_config",
                return_value={
                    "graph_version": "v22.0",
                    "app_id": "meta_app_123",
                    "app_secret": "meta_sec_456",
                    "redirect_uri": "http://127.0.0.1:8787/api/meta/oauth/callback",
                    "public_video_base_url": "",
                    "instagram_auto_post": True,
                    "instagram_post_mode": "official",
                    "instagram_webhook_url": "",
                    "instagram_webhook_secret": "",
                    "instagram_target_username": "",
                    "facebook_auto_post": True,
                    "facebook_post_mode": "official",
                    "facebook_webhook_url": "",
                    "facebook_webhook_secret": "",
                    "facebook_target_page_id": "",
                    "blocked_accounts": "reform_boy_in_london,reform boy in london,valma2025",
                    "token_path": tmp_tok,
                },
            ), patch("src.meta_client.httpx.get", side_effect=fake_get):
                auth_fb = client.build_oauth_authorize_url(scope_mode="facebook")
                self.assertIn("pages_manage_posts", auth_fb["url"])
                self.assertNotIn("instagram_content_publishing", auth_fb["url"])

                auth = client.build_oauth_authorize_url(scope_mode="both")
                self.assertIn("instagram_content_publishing", auth["url"])
                self.assertIn("pages_manage_posts", auth["url"])

                # OAuth skips blocked personal Page and auto-selects COUCH ROT Comedy + @couchrotcomedy!
                rec = client.exchange_oauth_code(code="oauth_code_ok", state=auth["state"])
                self.assertTrue(rec["page_token_never_expires"])
                self.assertEqual(rec["page_id"], "999888777")
                self.assertEqual(rec["page_access_token"], "never_expiring_couchrot_page_tok")
                self.assertEqual(rec["ig_user_id"], "1784140000999")
                self.assertEqual(rec["ig_username"], "couchrotcomedy")

                # Attempting to switch to blocked personal Page MUST raise BlockedMetaAccountError!
                with self.assertRaises(BlockedMetaAccountError):
                    client.select_page("111000111")

    def test_03_official_instagram_and_facebook_reels_binary_uploads(self) -> None:
        client = MetaClient()
        real_size = PILOT_MP4.stat().st_size
        calls = []
        ig_poll = {"n": 0}

        def fake_post(url: str, **kwargs):
            calls.append(("POST", url, kwargs))
            # Instagram Phase 1: resumable init
            if "/1784140000999/media" in url and "media_publish" not in url:
                data = kwargs["data"]
                self.assertEqual(data["media_type"], "REELS")
                self.assertEqual(data["upload_type"], "resumable")
                return FakeResp(
                    200,
                    {"id": "180111222333", "uri": "https://rupload.facebook.com/ig-api-upload/v22.0/180111222333"},
                )
            # Instagram Phase 2: binary upload to rupload.facebook.com
            if "rupload.facebook.com/ig-api-upload/v22.0/180111222333" in url:
                hdrs = kwargs["headers"]
                self.assertEqual(hdrs["Authorization"], "OAuth page_tok_live")
                self.assertEqual(hdrs["offset"], "0")
                self.assertEqual(int(hdrs["file_size"]), len(kwargs["content"]))
                self.assertGreater(len(kwargs["content"]), 100_000)
                self.assertLessEqual(len(kwargs["content"]), real_size)
                return FakeResp(200, {"success": True})
            # Instagram Phase 4: media_publish
            if "/1784140000999/media_publish" in url:
                self.assertEqual(kwargs["data"]["creation_id"], "180111222333")
                return FakeResp(200, {"id": "179999888777"})
            # Facebook Step 1: start
            if "/999888777/video_reels" in url and kwargs["data"].get("upload_phase") == "start":
                return FakeResp(
                    200,
                    {"video_id": "555444333222", "upload_url": "https://rupload.facebook.com/video-upload/v22.0/555444333222"},
                )
            # Facebook Step 2: binary upload to rupload.facebook.com
            if "rupload.facebook.com/video-upload/v22.0/555444333222" in url:
                hdrs = kwargs["headers"]
                self.assertEqual(hdrs["Authorization"], "OAuth page_tok_live")
                self.assertEqual(hdrs["file_size"], str(real_size))
                self.assertEqual(len(kwargs["content"]), real_size)
                return FakeResp(200, {"success": True})
            # Facebook Step 3: finish & publish
            if "/999888777/video_reels" in url and kwargs["data"].get("upload_phase") == "finish":
                self.assertEqual(kwargs["data"]["video_state"], "PUBLISHED")
                self.assertEqual(kwargs["data"]["video_id"], "555444333222")
                return FakeResp(200, {"success": True})
            raise AssertionError(f"Unexpected POST {url}")

        def fake_get(url: str, **kwargs):
            calls.append(("GET", url, kwargs))
            if "/180111222333" in url:
                ig_poll["n"] += 1
                if ig_poll["n"] == 1:
                    return FakeResp(200, {"status_code": "IN_PROGRESS"})
                return FakeResp(200, {"status_code": "FINISHED"})
            if "/179999888777" in url:
                return FakeResp(200, {"permalink": "https://www.instagram.com/reel/CxCouchRot123/"})
            if "/555444333222" in url:
                return FakeResp(200, {"status": {"video_status": "ready"}, "permalink_url": "/reel/555444333222"})
            raise AssertionError(f"Unexpected GET {url}")

        with tempfile.TemporaryDirectory() as td:
            tmp_tok = Path(td) / "meta_token.json"
            tmp_tok.write_text(
                json.dumps(
                    {
                        "page_id": "999888777",
                        "page_name": "COUCH ROT Comedy",
                        "page_access_token": "page_tok_live",
                        "ig_user_id": "1784140000999",
                        "ig_username": "couchrotcomedy",
                        "page_token_never_expires": True,
                    }
                ),
                encoding="utf-8",
            )
            with patch("src.meta_client.SETTINGS.meta_token_path", tmp_tok), patch.object(
                client,
                "get_config",
                return_value={
                    "graph_version": "v22.0",
                    "public_video_base_url": "",
                    "instagram_target_username": "",
                    "facebook_target_page_id": "",
                    "blocked_accounts": "reform_boy_in_london,valma2025",
                },
            ), patch(
                "src.meta_client.httpx.post", side_effect=fake_post
            ), patch("src.meta_client.httpx.get", side_effect=fake_get):
                ig_res = client.post_instagram_reel_official(PILOT_MP4, "IG caption #reels", poll_interval_sec=0.01)
                fb_res = client.post_facebook_reel_official(PILOT_MP4, "FB caption #Reels", title="Test Reel")

        self.assertEqual(ig_res["status"], "published")
        self.assertEqual(ig_res["remote_media_id"], "179999888777")
        self.assertEqual(ig_res["remote_url"], "https://www.instagram.com/reel/CxCouchRot123/")
        self.assertEqual(ig_poll["n"], 2)

        self.assertEqual(fb_res["status"], "published")
        self.assertEqual(fb_res["remote_media_id"], "555444333222")
        self.assertEqual(fb_res["remote_url"], "https://www.facebook.com/reel/555444333222")

    def test_04_staggered_3_attempt_retry_windows_and_dead_letter_gate(self) -> None:
        """
        Verify exact staggered multi-time retry progression:
          - Attempt #1 at T+0m fails transiently (HTTP 503) -> retry_scheduled at T+15m
          - Sweep at T+5m (too early!) -> Gate refuses early retry, still attempt 1/3
          - Sweep at T+16m -> Fires Attempt #2! Fails transiently (ProcessingFailedError) -> retry_scheduled at T+76m (+60m)
          - Sweep at T+45m (too early!) -> Gate refuses early retry, still attempt 2/3
          - Sweep at T+77m -> Fires Attempt #3 (FINAL)! Fails transiently -> transitions to dead_letter (3/3 exhausted)
          - Sweep at T+180m -> NEVER retries a dead_letter job automatically!
          - Manual force_retry=True -> Resets budget cleanly and succeeds on live retry!
        """
        sid, _ = _insert_temp_slot(str(PILOT_MP4))
        try:
            t0 = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)
            call_count = {"n": 0}

            def mock_ig_upload(*args, **kwargs):
                call_count["n"] += 1
                if call_count["n"] == 1:
                    raise PublishError("Meta 503 Service Unavailable", error_code="HTTP_503", http_status=503)
                if call_count["n"] == 2:
                    raise PublishError("ProcessingFailedError on rupload", error_code="2207050")
                if call_count["n"] == 3:
                    raise PublishError("Network timeout during media_publish", error_code="HTTP_504", http_status=504)
                # 4th call (only after explicit manual force_retry reset!) succeeds
                return {
                    "posted": True,
                    "status": "published",
                    "remote_container_id": "c_ok_4",
                    "remote_media_id": "m_ok_4",
                    "remote_url": "https://www.instagram.com/reel/Recovered4/",
                    "message": "Published after manual reset!",
                }

            fake_meta_status = {
                "oauth_connected": True,
                "page_id": "999888777",
                "page_name": "COUCH ROT Comedy",
                "ig_user_id": "1784140000999",
                "ig_username": "couchrotcomedy",
                "instagram": {"auto_post": True, "ready_hands_free": True},
                "facebook": {"auto_post": True, "ready_hands_free": True},
            }

            with patch("src.pipeline.META.status", return_value=fake_meta_status), patch(
                "src.pipeline.META.assert_account_allowed", return_value=None
            ), patch("src.pipeline.META.post_instagram_reel_official", side_effect=mock_ig_upload):
                # Attempt #1 at T+0m -> fails transiently -> scheduled +15m
                r1 = publish_slot_to_instagram(sid, now_dt=t0, enforce_spacing=False, jitter_enabled=False)
                self.assertEqual(r1["status"], "retry_scheduled")
                self.assertEqual(r1["attempt_count"], 1)
                self.assertEqual(r1["max_attempts"], 3)
                self.assertEqual(r1["next_retry_at"], "2026-12-13T12:15:00+00:00")

                # Too early (T+5m) -> due sweep MUST NOT fire early!
                early1 = process_due_meta_retries(now_dt=t0 + timedelta(minutes=5), enforce_spacing=False, jitter_enabled=False)
                self.assertEqual(len(early1), 0)
                self.assertEqual(call_count["n"], 1)

                # Attempt #2 at T+16m -> fails transiently -> scheduled +60m (13:16 UTC)
                sweep2 = process_due_meta_retries(now_dt=t0 + timedelta(minutes=16), enforce_spacing=False, jitter_enabled=False)
                self.assertEqual(len(sweep2), 1)
                r2 = sweep2[0]["result"]
                self.assertEqual(r2["status"], "retry_scheduled")
                self.assertEqual(r2["attempt_count"], 2)
                self.assertEqual(r2["next_retry_at"], "2026-12-13T13:16:00+00:00")

                # Too early (T+45m) -> MUST NOT fire early!
                early2 = process_due_meta_retries(now_dt=t0 + timedelta(minutes=45), enforce_spacing=False, jitter_enabled=False)
                self.assertEqual(len(early2), 0)
                self.assertEqual(call_count["n"], 2)

                # Attempt #3 (FINAL) at T+77m -> fails transiently -> DEAD_LETTER (3/3 exhausted!)
                sweep3 = process_due_meta_retries(now_dt=t0 + timedelta(minutes=77), enforce_spacing=False, jitter_enabled=False)
                self.assertEqual(len(sweep3), 1)
                r3 = sweep3[0]["result"]
                self.assertEqual(r3["status"], "dead_letter")
                self.assertEqual(r3["attempt_count"], 3)
                self.assertIsNone(r3["next_retry_at"])

                # Later sweep at T+180m -> dead_letter job MUST NEVER auto-retry again!
                sweep4 = process_due_meta_retries(now_dt=t0 + timedelta(minutes=180), enforce_spacing=False, jitter_enabled=False)
                self.assertEqual(len(sweep4), 0)
                self.assertEqual(call_count["n"], 3)

                # Manual Reset & Force Retry -> resets budget and publishes cleanly!
                r_manual = publish_slot_to_instagram(sid, force_retry=True, now_dt=t0 + timedelta(minutes=185), enforce_spacing=False)
                self.assertEqual(r_manual["status"], "published")
                self.assertEqual(r_manual["remote_media_id"], "m_ok_4")

                # Duplicate call after published -> Idempotency Gate prevents double-post!
                r_dup = publish_slot_to_instagram(sid, now_dt=t0 + timedelta(minutes=190), enforce_spacing=False)
                self.assertEqual(r_dup["status"], "published")
                self.assertTrue(r_dup["gates"]["idempotency"]["already_published"])
                self.assertEqual(call_count["n"], 4)  # Did NOT call upload a 5th time!

            # Verify immutable audit log recorded all attempts across distinct timestamps
            with get_conn() as conn:
                logs = conn.execute(
                    "SELECT attempt_number, status, scheduled_retry_at FROM publish_attempt_log WHERE slot_id = ? AND platform = 'instagram' ORDER BY id ASC",
                    (sid,),
                ).fetchall()
            self.assertEqual([(l["attempt_number"], l["status"]) for l in logs], [
                (1, "retry_scheduled"),
                (2, "retry_scheduled"),
                (3, "dead_letter"),
                (1, "published"),
            ])
        finally:
            _cleanup_temp_slots([sid])

    def test_05_non_retryable_gates_and_container_reconciliation(self) -> None:
        # A. Voice Quality Gate blocks robotic/rejected candidate from deploying!
        sid_bad_voice, _ = _insert_temp_slot(str(PILOT_MP4), voice_score=48.0, voice_passed=0)
        # B. Auth error (Meta 190) marks auth_required immediately without burning retries!
        sid_auth, _ = _insert_temp_slot(str(PILOT_MP4))
        # C. In-flight container ('processing') reconciles & finishes WITHOUT re-uploading bytes!
        sid_rec, _ = _insert_temp_slot(str(PILOT_MP4))
        try:
            fake_meta_status = {
                "oauth_connected": True,
                "page_id": "999888777",
                "page_name": "COUCH ROT Comedy",
                "ig_user_id": "1784140000999",
                "ig_username": "couchrotcomedy",
                "instagram": {"auto_post": True, "ready_hands_free": True},
                "facebook": {"auto_post": True, "ready_hands_free": True},
            }
            t0 = datetime(2026, 12, 13, 14, 0, 0, tzinfo=timezone.utc)

            with patch("src.pipeline.META.status", return_value=fake_meta_status), patch(
                "src.pipeline.META.assert_account_allowed", return_value=None
            ):
                # A. Voice gate rejection
                rv = publish_slot_to_facebook(sid_bad_voice, now_dt=t0, enforce_spacing=False)
                self.assertEqual(rv["status"], "failed_permanent")
                self.assertFalse(rv["gates"]["voice_quality"]["passed"])

                # B. Meta 190 auth error -> auth_required (not retry_scheduled!)
                with patch(
                    "src.pipeline.META.post_facebook_reel_official",
                    side_effect=PublishError("Error validating access token", error_code="190", http_status=401),
                ):
                    ra = publish_slot_to_facebook(sid_auth, now_dt=t0, enforce_spacing=False)
                    self.assertEqual(ra["status"], "auth_required")
                    self.assertIsNone(ra["next_retry_at"])

                # C. Processing container -> reconciles cleanly on next sweep without re-uploading!
                upload_calls = {"n": 0}
                rec_calls = {"n": 0}

                def fake_ig_proc(*args, **kwargs):
                    upload_calls["n"] += 1
                    return {
                        "posted": True,
                        "status": "processing",
                        "remote_container_id": "ig_container_999",
                        "message": "Still encoding on Meta",
                    }

                def fake_ig_reconcile(cid: str):
                    rec_calls["n"] += 1
                    self.assertEqual(cid, "ig_container_999")
                    return {
                        "posted": True,
                        "status": "published",
                        "remote_container_id": cid,
                        "remote_media_id": "ig_live_999",
                        "remote_url": "https://www.instagram.com/reel/Reconciled999/",
                        "message": "Reconciled & published!",
                    }

                with patch("src.pipeline.META.post_instagram_reel_official", side_effect=fake_ig_proc), patch(
                    "src.pipeline.META.reconcile_instagram_container", side_effect=fake_ig_reconcile
                ):
                    r_up = publish_slot_to_instagram(sid_rec, now_dt=t0, enforce_spacing=False)
                    self.assertEqual(r_up["status"], "processing")
                    self.assertEqual(upload_calls["n"], 1)

                    sw = process_due_meta_retries(now_dt=t0 + timedelta(minutes=4), enforce_spacing=False)
                    self.assertEqual(len(sw), 1)
                    self.assertEqual(sw[0]["result"]["status"], "published")
                    self.assertEqual(upload_calls["n"], 1)  # NEVER re-uploaded bytes!
                    self.assertEqual(rec_calls["n"], 1)
        finally:
            _cleanup_temp_slots([sid_bad_voice, sid_auth, sid_rec])

    def test_06_circuit_breaker_and_webhook_and_dashboard_endpoints(self) -> None:
        # Test circuit breaker trips after 3 consecutive distinct slot failures within 30m
        s1, _ = _insert_temp_slot(str(PILOT_MP4))
        s2, _ = _insert_temp_slot(str(PILOT_MP4))
        s3, _ = _insert_temp_slot(str(PILOT_MP4))
        s4, _ = _insert_temp_slot(str(PILOT_MP4))
        try:
            t0 = datetime(2026, 12, 13, 18, 0, 0, tzinfo=timezone.utc)
            fake_meta_status = {
                "oauth_connected": True,
                "page_id": "999888777",
                "page_name": "COUCH ROT Comedy",
                "ig_user_id": "1784140000999",
                "ig_username": "couchrotcomedy",
                "instagram": {"auto_post": True, "ready_hands_free": True},
                "facebook": {"auto_post": True, "ready_hands_free": True},
            }
            with patch("src.pipeline.META.status", return_value=fake_meta_status), patch(
                "src.pipeline.META.assert_account_allowed", return_value=None
            ), patch(
                "src.pipeline.META.post_facebook_reel_official",
                side_effect=PublishError("Meta 500 outage", error_code="2", http_status=500),
            ):
                for idx, sid in enumerate([s1, s2, s3]):
                    r = publish_slot_to_facebook(sid, now_dt=t0 + timedelta(seconds=idx), enforce_spacing=False)
                    self.assertEqual(r["status"], "retry_scheduled")
                    self.assertEqual(r["attempt_count"], 1)

                # 4th slot MUST be paused cleanly by Circuit Breaker with 0 attempts burned!
                r4 = publish_slot_to_facebook(s4, now_dt=t0 + timedelta(seconds=10), enforce_spacing=False)
                self.assertEqual(r4["status"], "retry_scheduled")
                self.assertEqual(r4["attempt_count"], 0)
                self.assertFalse(r4["gates"]["circuit_breaker"]["passed"])
        finally:
            _cleanup_temp_slots([s1, s2, s3, s4])

        # Live local HTTP webhook upload verification
        received = {}

        class Receiver(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                received["auth"] = self.headers.get("Authorization")
                received["bytes"] = len(body)
                payload = json.dumps({"id": "wh_ig_1", "url": "https://instagram.com/reel/wh1"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args) -> None:
                pass

        srv = HTTPServer(("127.0.0.1", 0), Receiver)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.handle_request, daemon=True)
        th.start()

        mc = MetaClient()
        with patch.object(
            mc,
            "get_config",
            return_value={
                "instagram_webhook_url": f"http://127.0.0.1:{port}/ig-hook",
                "instagram_webhook_secret": "meta_wh_sec",
            },
        ):
            wh_res = mc.post_webhook("instagram", PILOT_MP4, "Webhook IG #reels", {"title": "Test", "tags": ["comedy"]})
        th.join(timeout=5)
        srv.server_close()
        self.assertEqual(wh_res["status"], "webhook_sent")
        self.assertEqual(received["auth"], "Bearer meta_wh_sec")
        self.assertGreater(received["bytes"], PILOT_MP4.stat().st_size)

        # Dashboard & Scheduler endpoints check
        c = TestClient(app)
        ov = c.get("/api/overview").json()
        self.assertIn("meta", ov)
        self.assertIn("deploy_queue", ov)
        ms = c.get("/api/meta/status").json()
        self.assertIn("status", ms)
        self.assertIn("queue", ms)
        sl = c.get("/api/slots").json()
        self.assertIn("instagram_status", sl[0])
        self.assertIn("facebook_status", sl[0])
        root_html = c.get("/").text
        self.assertIn("Instagram & 📘 Facebook Reels Auto-Posting", root_html)

        sched = create_scheduler()
        job_ids = {j.id for j in sched.get_jobs()}
        self.assertIn("meta_deploy_retry_sweep", job_ids)

    def test_07_error_classifier_accuracy(self) -> None:
        self.assertEqual(classify_publish_error("Error validating access token", error_code="190")[0], "auth_required")
        self.assertEqual(classify_publish_error("Service unavailable", http_status=503)[0], "transient")
        self.assertEqual(classify_publish_error("ProcessingFailedError on rupload", error_code="2207050")[0], "transient")
        self.assertEqual(classify_publish_error("Blocked personal Meta account")[0], "permanent")
        self.assertEqual(classify_publish_error("Permission missing", error_code="200", http_status=403)[0], "permanent")


if __name__ == "__main__":
    unittest.main()
