"""End-to-end automated verification for hands-free TikTok posting (Official API v2 + Webhook + Scheduler + Dashboard)."""

from __future__ import annotations

import json
import tempfile
import threading
import time
from datetime import date
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.config import SETTINGS, resolve_slot_gig_style
from src.dashboard import app
from src.db import get_conn, init_db
from src.scheduler import create_scheduler
from src.tiktok_client import (
    TIKTOK,
    TikTokClient,
    compute_tiktok_chunks,
    format_tiktok_caption,
    iter_video_chunks,
)

PILOT_MP4 = Path(__file__).resolve().parent.parent / "output" / "slot_1_cand_1_1" / "short.mp4"


def test_db_migration() -> None:
    init_db()
    with get_conn() as conn:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(slots)").fetchall()}
        for required in ["tiktok_publish_id", "tiktok_status", "tiktok_url", "tiktok_error", "tiktok_caption"]:
            assert required in cols, f"Missing column {required}"
        tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='tiktok_post_log'"
        ).fetchone()
        assert tbl is not None, "Missing tiktok_post_log table"
        slot1 = conn.execute("SELECT id FROM slots WHERE id = 1").fetchone()
        assert slot1 is not None, "Existing Slot #1 should be preserved"
    print("PASS: DB migration & existing slot preservation")


def test_chunk_math_and_caption() -> None:
    assert compute_tiktok_chunks(2_500_000) == (2_500_000, 1)
    assert compute_tiktok_chunks(13_596_265) == (13_596_265, 1)
    assert compute_tiktok_chunks(64 * 1024 * 1024) == (64 * 1024 * 1024, 1)
    cs, tc = compute_tiktok_chunks(145_000_000)
    assert cs == 10_000_000 and tc == 14  # Final chunk absorbs 15 MB (< 128 MB TikTok cap)

    assert PILOT_MP4.exists(), f"Pilot MP4 missing at {PILOT_MP4}"
    real_size = PILOT_MP4.stat().st_size
    rcs, rtc = compute_tiktok_chunks(real_size)
    chunks = list(iter_video_chunks(PILOT_MP4, rcs, rtc))
    assert len(chunks) == rtc
    assert chunks[0][0] == 0 and chunks[-1][1] == real_size - 1
    assert sum(len(c[2]) for c in chunks) == real_size

    cap = format_tiktok_caption(
        "POV: Medieval Peasant Meets Energy Drink",
        {
            "title": "Giving a Medieval Peasant One Energy Drink 💀 #shorts #comedy",
            "pinned_comment": "What ONE modern drink deletes a 14th-century peasant?",
            "tags": ["medieval peasant", "dark humor", "shorts"],
        },
    )
    assert "#shorts" not in cap.lower()
    assert "#fyp" in cap and "#darkhumor" in cap and len(cap) <= 2180
    print("PASS: Chunk math, byte-exact MP4 streaming & TikTok caption formatting")


def test_official_direct_post_and_token_refresh() -> None:
    client = TikTokClient()
    real_size = PILOT_MP4.stat().st_size
    calls = []
    poll_count = {"n": 0}

    class FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> dict:
            return self._payload

    def fake_post(url: str, **kwargs):
        calls.append(("POST", url, kwargs))
        if "oauth/token" in url:
            return FakeResp(
                200,
                {
                    "access_token": "act.refreshed_token_123",
                    "refresh_token": "rft.new_refresh_456",
                    "open_id": "open_user_789",
                    "scope": "user.info.basic,video.publish,video.upload",
                    "expires_in": 86400,
                    "refresh_expires_in": 31536000,
                },
            )
        if "creator_info/query" in url:
            # Simulate sandbox app restricting privacy to SELF_ONLY
            return FakeResp(200, {"data": {"privacy_level_options": ["SELF_ONLY"]}, "error": {"code": "ok"}})
        if "publish/video/init" in url:
            body = kwargs["json"]
            assert body["post_info"]["privacy_level"] == "SELF_ONLY", "Should honor sandbox privacy fallback"
            assert body["source_info"]["source"] == "FILE_UPLOAD"
            assert body["source_info"]["video_size"] == real_size
            return FakeResp(
                200,
                {
                    "data": {
                        "publish_id": "v_pub_file~v2.mock123",
                        "upload_url": "https://open-upload.tiktokapis.com/video/mock123",
                    },
                    "error": {"code": "ok"},
                },
            )
        if "publish/status/fetch" in url:
            poll_count["n"] += 1
            if poll_count["n"] == 1:
                return FakeResp(200, {"data": {"status": "PROCESSING_UPLOAD"}, "error": {"code": "ok"}})
            return FakeResp(
                200,
                {
                    "data": {
                        "status": "PUBLISH_COMPLETE",
                        "publicaly_available_post_id": ["7445566778899001122"],
                    },
                    "error": {"code": "ok"},
                },
            )
        raise AssertionError(f"Unexpected POST {url}")

    def fake_put(url: str, **kwargs):
        calls.append(("PUT", url, {"headers": kwargs["headers"], "bytes": len(kwargs["content"])}))
        assert kwargs["headers"]["Content-Type"] == "video/mp4"
        assert kwargs["headers"]["Content-Range"] == f"bytes 0-{real_size - 1}/{real_size}"
        assert len(kwargs["content"]) == real_size
        return FakeResp(201, {})

    with tempfile.TemporaryDirectory() as td:
        tmp_tok = Path(td) / "tiktok_token.json"
        # Expired access token with valid 365-day refresh token -> verifies silent auto-refresh
        tmp_tok.write_text(
            json.dumps(
                {
                    "access_token": "act.expired",
                    "refresh_token": "rft.valid",
                    "open_id": "open_user_789",
                    "expires_at": int(time.time()) - 500,
                    "refresh_expires_at": int(time.time()) + 100000,
                }
            ),
            encoding="utf-8",
        )
        with patch("src.tiktok_client.SETTINGS.tiktok_token_path", tmp_tok), patch.object(
            client,
            "get_config",
            return_value={
                "auto_post": True,
                "post_mode": "direct",
                "privacy_level": "PUBLIC_TO_EVERYONE",
                "client_key": "ck_test",
                "client_secret": "cs_test",
                "redirect_uri": "http://127.0.0.1:8787/api/tiktok/oauth/callback",
                "webhook_url": "",
                "webhook_secret": "",
                "token_path": tmp_tok,
            },
        ), patch("src.tiktok_client.httpx.post", side_effect=fake_post), patch(
            "src.tiktok_client.httpx.put", side_effect=fake_put
        ):
            res = client.post_video_official(
                video_path=PILOT_MP4,
                caption="Test dark comedy #fyp",
                mode="direct",
                privacy_level="PUBLIC_TO_EVERYONE",
                poll_interval_sec=0.01,
            )

    assert res["posted"] is True
    assert res["status"] == "published"
    assert res["publish_id"] == "v_pub_file~v2.mock123"
    assert res["tiktok_url"] == "https://www.tiktok.com/video/7445566778899001122"
    assert res["privacy_level"] == "SELF_ONLY"
    assert poll_count["n"] == 2
    print("PASS: Official TikTok Direct Post v2 (silent refresh -> creator_info -> init -> chunked PUT -> status poll)")


def test_webhook_bridge_live_http() -> None:
    received = {}

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            received["auth"] = self.headers.get("Authorization")
            received["content_type"] = self.headers.get("Content-Type", "")
            received["bytes"] = len(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"publish_id": "wh_ok_99", "tiktok_url": "https://tiktok.com/@couchrot/video/99"}).encode())

        def log_message(self, format: str, *args) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), Receiver)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.handle_request, daemon=True)
    t.start()

    client = TikTokClient()
    with patch.object(
        client,
        "get_config",
        return_value={
            "auto_post": True,
            "post_mode": "webhook",
            "privacy_level": "PUBLIC_TO_EVERYONE",
            "client_key": "",
            "client_secret": "",
            "redirect_uri": "",
            "webhook_url": f"http://127.0.0.1:{port}/tiktok-hook",
            "webhook_secret": "super_secret_token",
            "token_path": Path("data/tiktok_token.json"),
        },
    ):
        res = client.post_video_webhook(
            video_path=PILOT_MP4,
            caption="Webhook test #fyp",
            metadata={"title": "Pilot", "tags": ["darkhumor"], "slot_id": 1, "candidate_id": 1},
        )
    t.join(timeout=5)
    srv.server_close()

    assert res["posted"] is True and res["status"] == "webhook_sent"
    assert received["auth"] == "Bearer super_secret_token"
    assert "multipart/form-data" in received["content_type"]
    assert received["bytes"] > PILOT_MP4.stat().st_size
    print("PASS: Hands-free Webhook Bridge live multipart MP4 upload")


def test_dashboard_and_scheduler() -> None:
    c = TestClient(app)
    r_ov = c.get("/api/overview")
    assert r_ov.status_code == 200 and "tiktok" in r_ov.json()
    r_tt = c.get("/api/tiktok/status")
    assert r_tt.status_code == 200 and "status" in r_tt.json()
    r_sl = c.get("/api/slots")
    assert r_sl.status_code == 200 and "tiktok_status" in r_sl.json()[0]
    r_root = c.get("/")
    assert r_root.status_code == 200 and "TikTok Hands-Free Auto-Posting" in r_root.text

    sched = create_scheduler()
    job_ids = {j.id for j in sched.get_jobs()}
    assert "tiktok_retry_sweep" in job_ids
    assert "meta_deploy_retry_sweep" in job_ids
    assert "self_improving_optimizer" in job_ids
    assert SETTINGS.schedule_slots == ["10:00", "16:00", "22:00"]
    assert len(job_ids) == 6  # 3 daily slots + optimizer + tiktok retry sweep + meta IG/FB 5-min retry sweep

    # Verify 2 Couch + 1 Rotating Band Gig across 3 consecutive days covers all 3 unique stages!
    assert resolve_slot_gig_style("10:00", date(2026, 12, 9)) is None
    assert resolve_slot_gig_style("22:00", date(2026, 12, 9)) is None
    three_days = {
        resolve_slot_gig_style("16:00", date(2026, 12, 9)),
        resolve_slot_gig_style("16:00", date(2026, 12, 10)),
        resolve_slot_gig_style("16:00", date(2026, 12, 11)),
    }
    assert three_days == {"punk_garage", "synth_club", "rooftop_cypher"}
    print("PASS: FastAPI dashboard TikTok endpoints & 3x/day (2 Couch + 1 Rotating Band Gig) scheduler")


if __name__ == "__main__":
    test_db_migration()
    test_chunk_math_and_caption()
    test_official_direct_post_and_token_refresh()
    test_webhook_bridge_live_http()
    test_dashboard_and_scheduler()
    print("\nALL TIKTOK HANDS-FREE AUTOMATION CHECKS PASSED!")
