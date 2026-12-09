"""End-to-end production pipeline: 3-Candidate Tournament -> Render Winner -> Stage/Publish."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .comedy_engine import run_comedy_tournament
from .config import OUTPUT_DIR, SETTINGS
from .db import get_conn, get_runtime_setting, init_db, utc_now
from .tiktok_client import TIKTOK, format_tiktok_caption
from .video_renderer import render_short_video
from .youtube_client import YOUTUBE

PIPELINE_LOCK = threading.RLock()


def _load_candidate(candidate_id: int) -> Dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM candidates WHERE id = ?", (candidate_id,)).fetchone()
        if not row:
            raise ValueError(f"Candidate {candidate_id} not found")
        return {
            "id": row["id"],
            "slot_id": row["slot_id"],
            "candidate_index": row["candidate_index"],
            "title": row["title"],
            "episode_type": row["episode_type"] or "couch",
            "gig_style": row["gig_style"],
            "genre": row["genre"],
            "flavor": row["flavor"],
            "hook_style": row["hook_style"],
            "lead_character": row["lead_character"],
            "topic": row["topic"],
            "lines": json.loads(row["script_json"]),
            "seo": json.loads(row["seo_json"]),
            "scores": json.loads(row["scores_json"]),
            "total_score": row["total_score"],
            "judge_roast": row["judge_roast"],
            "is_winner": bool(row["is_winner"]),
            "video_path": row["video_path"],
            "audio_path": row["audio_path"],
            "thumbnail_path": row["thumbnail_path"],
            "duration_sec": row["duration_sec"],
            "llm_backend": row["llm_backend"],
        }


def render_candidate_by_id(candidate_id: int) -> Dict[str, Any]:
    """Render MP4/WAV/Thumbnail for any of the 3 candidates and update DB."""
    cand = _load_candidate(candidate_id)
    out_dir = OUTPUT_DIR / f"slot_{cand['slot_id']}_cand_{cand['candidate_index']}_{cand['id']}"
    art = render_short_video(cand, output_dir=out_dir)

    with get_conn() as conn:
        conn.execute(
            """
            UPDATE candidates
            SET video_path = ?, audio_path = ?, thumbnail_path = ?, duration_sec = ?
            WHERE id = ?
            """,
            (art["video_path"], art["audio_path"], art["thumbnail_path"], art["duration_sec"], candidate_id),
        )
        conn.execute(
            "UPDATE slots SET status = 'rendered', updated_at = ? WHERE id = ? AND winner_candidate_id = ?",
            (utc_now(), cand["slot_id"], candidate_id),
        )

    return {**cand, **art}


def override_slot_winner(slot_id: int, candidate_id: int, render_now: bool = True) -> Dict[str, Any]:
    """Human-in-the-loop override: crown Candidate #2 or #3 as winner and render its Short."""
    with get_conn() as conn:
        conn.execute("UPDATE candidates SET is_winner = 0 WHERE slot_id = ?", (slot_id,))
        conn.execute("UPDATE candidates SET is_winner = 1 WHERE id = ? AND slot_id = ?", (candidate_id, slot_id))
        conn.execute(
            "UPDATE slots SET winner_candidate_id = ?, updated_at = ? WHERE id = ?",
            (candidate_id, utc_now(), slot_id),
        )
    if render_now:
        return render_candidate_by_id(candidate_id)
    return _load_candidate(candidate_id)


def publish_slot_to_youtube(slot_id: int, publish_at_iso: Optional[str] = None) -> Dict[str, Any]:
    """Upload the slot's winning rendered Short to YouTube (or confirm staging if OAuth not connected)."""
    with get_conn() as conn:
        slot = conn.execute("SELECT * FROM slots WHERE id = ?", (slot_id,)).fetchone()
        if not slot or not slot["winner_candidate_id"]:
            raise ValueError(f"Slot {slot_id} has no winning candidate")
    cand = _load_candidate(slot["winner_candidate_id"])
    if not cand.get("video_path") or not Path(cand["video_path"]).exists():
        cand = render_candidate_by_id(cand["id"])

    res = YOUTUBE.upload_short(
        video_path=Path(cand["video_path"]),
        seo=cand["seo"],
        publish_at_iso=publish_at_iso,
        privacy_status="public" if not publish_at_iso else "private",
    )
    if res.get("uploaded"):
        with get_conn() as conn:
            conn.execute(
                """
                UPDATE slots
                SET status = ?, youtube_video_id = ?, youtube_url = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    "scheduled" if publish_at_iso else "published",
                    res["video_id"],
                    res["url"],
                    utc_now(),
                    slot_id,
                ),
            )
    return res


def publish_slot_to_tiktok(slot_id: int, poll_interval_sec: float = 3.0) -> Dict[str, Any]:
    """Hands-free TikTok publisher for a slot's winning final Short (Direct Post, Inbox Draft, or Webhook)."""
    init_db()
    with get_conn() as conn:
        slot = conn.execute("SELECT * FROM slots WHERE id = ?", (slot_id,)).fetchone()
        if not slot or not slot["winner_candidate_id"]:
            raise ValueError(f"Slot {slot_id} has no winning candidate")

    cand = _load_candidate(slot["winner_candidate_id"])
    if not cand.get("video_path") or not Path(cand["video_path"]).exists():
        cand = render_candidate_by_id(cand["id"])

    caption = format_tiktok_caption(cand["title"], cand["seo"])
    cfg = TIKTOK.get_config()
    mode = cfg["post_mode"]

    with get_conn() as conn:
        conn.execute(
            "UPDATE slots SET tiktok_status = 'uploading', tiktok_caption = ?, tiktok_error = NULL, updated_at = ? WHERE id = ?",
            (caption, utc_now(), slot_id),
        )

    try:
        res = TIKTOK.post_short(
            video_path=Path(cand["video_path"]),
            title=cand["title"],
            seo=cand["seo"],
            slot_id=slot_id,
            candidate_id=cand["id"],
            poll_interval_sec=poll_interval_sec,
        )
        tt_status = res.get("status", "staged")
        pub_id = res.get("publish_id")
        tt_url = res.get("tiktok_url") or ""
        err_msg = res.get("error") if tt_status == "failed" else None
        detail = res.get("message") or ""
    except Exception as exc:
        tt_status = "failed"
        pub_id = None
        tt_url = ""
        err_msg = str(exc)
        detail = err_msg
        res = {
            "posted": False,
            "mode": mode,
            "status": "failed",
            "error": err_msg,
            "message": f"TikTok auto-post failed: {err_msg}",
        }

    now = utc_now()
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE slots
            SET tiktok_publish_id = COALESCE(?, tiktok_publish_id),
                tiktok_status = ?,
                tiktok_url = CASE WHEN ? != '' THEN ? ELSE tiktok_url END,
                tiktok_error = ?,
                tiktok_caption = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (pub_id, tt_status, tt_url, tt_url, err_msg, caption, now, slot_id),
        )
        conn.execute(
            """
            INSERT INTO tiktok_post_log (slot_id, candidate_id, mode, status, publish_id, tiktok_url, detail, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (slot_id, cand["id"], mode, tt_status, pub_id, tt_url, detail, now),
        )

    return res


def reconcile_processing_tiktok_posts(max_slots: int = 10) -> List[Dict[str, Any]]:
    """Poll TikTok status/fetch for any 'processing' uploads and update DB without re-uploading."""
    init_db()
    tt_status = TIKTOK.status()
    if not tt_status["oauth_connected"]:
        return []

    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, winner_candidate_id, tiktok_publish_id
            FROM slots
            WHERE tiktok_status = 'processing' AND tiktok_publish_id IS NOT NULL
            ORDER BY id DESC LIMIT ?
            """,
            (max_slots,),
        ).fetchall()

    updated: List[Dict[str, Any]] = []
    for r in rows:
        try:
            chk = TIKTOK.check_publish_status(r["tiktok_publish_id"])
            new_st = chk["status"]
            if new_st != "processing":
                now = utc_now()
                with get_conn() as conn:
                    conn.execute(
                        """
                        UPDATE slots
                        SET tiktok_status = ?,
                            tiktok_url = CASE WHEN ? != '' THEN ? ELSE tiktok_url END,
                            tiktok_error = ?,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (new_st, chk.get("tiktok_url", ""), chk.get("tiktok_url", ""), chk.get("error"), now, r["id"]),
                    )
                updated.append({"slot_id": r["id"], "new_status": new_st, "tiktok_state": chk["tiktok_state"]})
        except Exception:
            continue
    return updated


def retry_failed_tiktok_posts(max_slots: int = 2, max_attempts_per_slot: int = 3) -> List[Dict[str, Any]]:
    """Hands-free retry sweep ONLY for recent transiently failed uploads (capped at 3 attempts, never dumps old history)."""
    init_db()
    reconcile_processing_tiktok_posts()

    tt_status = TIKTOK.status()
    if not (tt_status["auto_post"] and tt_status["ready_hands_free"]):
        return []

    cutoff = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat(timespec="seconds")
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT s.id,
                   (SELECT COUNT(*) FROM tiktok_post_log l WHERE l.slot_id = s.id AND l.status = 'failed') AS fail_cnt
            FROM slots s
            JOIN candidates c ON s.winner_candidate_id = c.id
            WHERE c.video_path IS NOT NULL
              AND s.tiktok_status = 'failed'
              AND s.created_at >= ?
            ORDER BY s.id DESC
            LIMIT ?
            """,
            (cutoff, max_slots * 2),
        ).fetchall()

    results = []
    for r in rows:
        if int(r["fail_cnt"]) >= max_attempts_per_slot:
            continue
        results.append({"slot_id": r["id"], "result": publish_slot_to_tiktok(r["id"])})
        if len(results) >= max_slots:
            break
    return results


def run_slot_pipeline(
    slot_key: Optional[str] = None,
    scheduled_for: Optional[str] = None,
    custom_topic: Optional[str] = None,
    render_winner: bool = True,
    auto_publish: Optional[bool] = None,
    auto_post_tiktok: Optional[bool] = None,
    episode_type: str = "couch",
    gig_style: Optional[str] = None,
) -> Dict[str, Any]:
    """Full autonomous pipeline for one daily slot: 3 candidates -> Judge -> Render Final MP4 -> Auto-Post TikTok & YouTube."""
    with PIPELINE_LOCK:
        init_db()
        if slot_key:
            with get_conn() as conn:
                existing = conn.execute("SELECT id, winner_candidate_id FROM slots WHERE slot_key = ?", (slot_key,)).fetchone()
            if existing and existing["winner_candidate_id"]:
                cand = _load_candidate(existing["winner_candidate_id"])
                return {
                    "tournament": {"slot_id": existing["id"], "slot_key": slot_key, "winner_candidate_id": cand["id"], "candidates": [cand]},
                    "rendered_winner": cand,
                    "publish_result": None,
                    "tiktok_result": {"status": "already_processed", "message": f"Slot {slot_key} already generated."},
                }

        tournament = run_comedy_tournament(
            slot_key=slot_key,
            scheduled_for=scheduled_for,
            custom_topic=custom_topic,
            episode_type=episode_type,
            gig_style=gig_style,
        )
        winner_id = tournament["winner_candidate_id"]
        rendered = None
        if render_winner and winner_id:
            rendered = render_candidate_by_id(winner_id)

        publish_mode = get_runtime_setting("publish_mode", SETTINGS.publish_mode) or "staging"
        should_pub_yt = auto_publish if auto_publish is not None else (publish_mode == "live")
        pub_result = None
        if should_pub_yt and rendered:
            pub_result = publish_slot_to_youtube(tournament["slot_id"], publish_at_iso=scheduled_for)

        tt_cfg = TIKTOK.get_config()
        should_pub_tt = auto_post_tiktok if auto_post_tiktok is not None else tt_cfg["auto_post"]
        tiktok_result = None
        if should_pub_tt and rendered:
            tiktok_result = publish_slot_to_tiktok(tournament["slot_id"])

        return {
            "tournament": tournament,
            "rendered_winner": rendered,
            "publish_result": pub_result,
            "tiktok_result": tiktok_result,
        }
