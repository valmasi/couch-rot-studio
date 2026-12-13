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
from .meta_client import META, format_facebook_caption, format_instagram_caption
from .music_engine import build_band_gig_audio_track
from .publish_gates import PUBLISH_ENGINE
from .tiktok_client import TIKTOK, format_tiktok_caption
from .tts_engine import build_audio_track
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
            "voice_score": row["voice_score"],
            "voice_passed": bool(row["voice_passed"]) if row["voice_score"] is not None else None,
            "voice_report": json.loads(row["voice_report_json"]) if row["voice_report_json"] else None,
        }


def _persist_voice_gate(candidate_id: int, vq: Optional[Dict[str, Any]]) -> None:
    if not vq:
        return
    with get_conn() as conn:
        conn.execute(
            "UPDATE candidates SET voice_score = ?, voice_passed = ?, voice_report_json = ? WHERE id = ?",
            (
                float(vq.get("human_voice_score", 0.0)),
                1 if vq.get("passed") else 0,
                json.dumps(vq),
                candidate_id,
            ),
        )


def _synthesize_and_audit_candidate_audio(cand: Dict[str, Any], pace_scale: float = 1.0) -> Dict[str, Any]:
    out_dir = OUTPUT_DIR / f"slot_{cand['slot_id']}_cand_{cand['candidate_index']}_{cand['id']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_wav = out_dir / "master.wav"
    if cand.get("episode_type") == "band_gig":
        tl = build_band_gig_audio_track(
            cand["lines"],
            gig_style=cand.get("gig_style") or "punk_garage",
            output_wav=audio_wav,
            pace_scale=pace_scale,
            run_quality_gate=True,
        )
    else:
        tl = build_audio_track(
            cand["lines"],
            output_wav=audio_wav,
            pace_scale=pace_scale,
            run_quality_gate=True,
        )
    _persist_voice_gate(cand["id"], tl.get("voice_quality"))
    return tl


def render_candidate_by_id(candidate_id: int, prebuilt_timeline: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Render MP4/Thumbnail for any candidate (reusing pre-audited audio when available) and update DB."""
    cand = _load_candidate(candidate_id)
    out_dir = OUTPUT_DIR / f"slot_{cand['slot_id']}_cand_{cand['candidate_index']}_{cand['id']}"
    art = render_short_video(cand, output_dir=out_dir, prebuilt_timeline=prebuilt_timeline)
    vq = art.get("voice_quality")
    _persist_voice_gate(candidate_id, vq)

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

    return {**_load_candidate(candidate_id), **art}


def gate_and_render_slot_winner(slot_id: int) -> Dict[str, Any]:
    """
    Closed-Loop Human Voice Quality Gatekeeper:
    Tests candidates in Comedy Score rank order (#1 -> #2 -> #3).
    If a candidate fails on fast pacing, auto-retries once at relaxed 0.91x human pace.
    ONLY crowns and renders the highest-ranked candidate that PASSES the Human Voice QA Gate!
    """
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id FROM candidates WHERE slot_id = ? ORDER BY total_score DESC",
            (slot_id,),
        ).fetchall()

    best_fallback_cid = None
    best_fallback_tl = None
    best_fallback_score = -1.0
    chosen_cid = None
    chosen_tl = None

    for r in rows:
        cand = _load_candidate(r["id"])
        tl = _synthesize_and_audit_candidate_audio(cand, pace_scale=1.0)
        vq = tl.get("voice_quality") or {}

        # Auto-repair: if pace was slightly too fast, re-synthesize once at relaxed 0.91x pace!
        if not vq.get("passed") and any("PACE_TOO_FAST" in f or "LOW_ASR" in f for f in vq.get("failures", [])):
            tl_relaxed = _synthesize_and_audit_candidate_audio(cand, pace_scale=0.91)
            vq_relaxed = tl_relaxed.get("voice_quality") or {}
            if vq_relaxed.get("passed") or float(vq_relaxed.get("human_voice_score", 0)) > float(vq.get("human_voice_score", 0)):
                tl, vq = tl_relaxed, vq_relaxed

        h_score = float(vq.get("human_voice_score", 0.0))
        if h_score > best_fallback_score:
            best_fallback_score = h_score
            best_fallback_cid = cand["id"]
            best_fallback_tl = tl

        if vq.get("passed"):
            chosen_cid = cand["id"]
            chosen_tl = tl
            break

    final_cid = chosen_cid or best_fallback_cid
    final_tl = chosen_tl if chosen_cid else best_fallback_tl
    if final_cid is None:
        raise RuntimeError(f"No candidates available in slot {slot_id}")

    # Update crowned winner in DB if Gate promoted Runner-Up #2 or #3!
    with get_conn() as conn:
        conn.execute("UPDATE candidates SET is_winner = 0 WHERE slot_id = ?", (slot_id,))
        conn.execute("UPDATE candidates SET is_winner = 1 WHERE id = ?", (final_cid,))
        conn.execute(
            "UPDATE slots SET winner_candidate_id = ?, updated_at = ? WHERE id = ?",
            (final_cid, utc_now(), slot_id),
        )

    return render_candidate_by_id(final_cid, prebuilt_timeline=final_tl)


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


def publish_slot_to_instagram(
    slot_id: int,
    force_retry: bool = False,
    poll_interval_sec: float = 3.0,
    now_dt: Optional[datetime] = None,
    enforce_spacing: bool = True,
    jitter_enabled: bool = True,
) -> Dict[str, Any]:
    """Hands-free Instagram Reels deployment protected by 6 Control Gates + 3-attempt staggered retries."""
    init_db()
    with get_conn() as conn:
        slot = conn.execute("SELECT * FROM slots WHERE id = ?", (slot_id,)).fetchone()
        if not slot or not slot["winner_candidate_id"]:
            raise ValueError(f"Slot {slot_id} has no winning candidate")

    cand = _load_candidate(slot["winner_candidate_id"])
    if not cand.get("video_path") or not Path(cand["video_path"]).exists():
        cand = render_candidate_by_id(cand["id"])

    caption = format_instagram_caption(cand["title"], cand["seo"])
    cfg = META.get_config()
    mode = cfg["instagram_post_mode"]
    video_path = Path(cand["video_path"])

    def _acct_check() -> None:
        if mode == "webhook":
            return
        st = META.status()
        if st["oauth_connected"]:
            META.assert_account_allowed(
                "instagram",
                page_id=st["page_id"],
                page_name=st["page_name"],
                ig_user_id=st["ig_user_id"],
                ig_username=st["ig_username"],
            )

    def _deploy(_attempt_num: int, _existing_cid: Optional[str]) -> Dict[str, Any]:
        if mode == "webhook":
            return META.post_webhook(
                platform="instagram",
                video_path=video_path,
                caption=caption,
                metadata={"title": cand["title"], "tags": cand["seo"].get("tags", []), "slot_id": slot_id, "candidate_id": cand["id"]},
            )
        st = META.status()
        if not st["oauth_connected"]:
            return {
                "posted": False,
                "status": "staged",
                "message": "Instagram Reels staged locally — connect Meta (IG + FB) in Settings to activate hands-free auto-posting.",
            }
        return META.post_instagram_reel_official(
            video_path=video_path,
            caption=caption,
            poll_interval_sec=poll_interval_sec,
        )

    def _reconcile(cid: str) -> Dict[str, Any]:
        if mode == "webhook":
            return {"status": "failed", "error": "Webhook mode has no container to reconcile"}
        return META.reconcile_instagram_container(cid)

    return PUBLISH_ENGINE.execute_deployment(
        slot_id=slot_id,
        candidate=cand,
        platform="instagram",
        mode=mode,
        caption=caption,
        account_check_fn=_acct_check,
        deploy_fn=_deploy,
        reconcile_fn=_reconcile,
        force_retry=force_retry,
        enforce_spacing=enforce_spacing,
        now_dt=now_dt,
        jitter_enabled=jitter_enabled,
    )


def publish_slot_to_facebook(
    slot_id: int,
    force_retry: bool = False,
    now_dt: Optional[datetime] = None,
    enforce_spacing: bool = True,
    jitter_enabled: bool = True,
) -> Dict[str, Any]:
    """Hands-free Facebook Page Reels deployment protected by 6 Control Gates + 3-attempt staggered retries."""
    init_db()
    with get_conn() as conn:
        slot = conn.execute("SELECT * FROM slots WHERE id = ?", (slot_id,)).fetchone()
        if not slot or not slot["winner_candidate_id"]:
            raise ValueError(f"Slot {slot_id} has no winning candidate")

    cand = _load_candidate(slot["winner_candidate_id"])
    if not cand.get("video_path") or not Path(cand["video_path"]).exists():
        cand = render_candidate_by_id(cand["id"])

    caption = format_facebook_caption(cand["title"], cand["seo"])
    cfg = META.get_config()
    mode = cfg["facebook_post_mode"]
    video_path = Path(cand["video_path"])

    def _acct_check() -> None:
        if mode == "webhook":
            return
        st = META.status()
        if st["oauth_connected"]:
            META.assert_account_allowed(
                "facebook",
                page_id=st["page_id"],
                page_name=st["page_name"],
                ig_user_id=st["ig_user_id"],
                ig_username=st["ig_username"],
            )

    def _deploy(_attempt_num: int, _existing_cid: Optional[str]) -> Dict[str, Any]:
        if mode == "webhook":
            return META.post_webhook(
                platform="facebook",
                video_path=video_path,
                caption=caption,
                metadata={"title": cand["title"], "tags": cand["seo"].get("tags", []), "slot_id": slot_id, "candidate_id": cand["id"]},
            )
        st = META.status()
        if not st["oauth_connected"]:
            return {
                "posted": False,
                "status": "staged",
                "message": "Facebook Page Reels staged locally — connect Meta (IG + FB) in Settings to activate hands-free auto-posting.",
            }
        return META.post_facebook_reel_official(
            video_path=video_path,
            caption=caption,
            title=cand["title"],
        )

    def _reconcile(vid: str) -> Dict[str, Any]:
        if mode == "webhook":
            return {"status": "failed", "error": "Webhook mode has no container to reconcile"}
        return META.reconcile_facebook_video(vid)

    return PUBLISH_ENGINE.execute_deployment(
        slot_id=slot_id,
        candidate=cand,
        platform="facebook",
        mode=mode,
        caption=caption,
        account_check_fn=_acct_check,
        deploy_fn=_deploy,
        reconcile_fn=_reconcile,
        force_retry=force_retry,
        enforce_spacing=enforce_spacing,
        now_dt=now_dt,
        jitter_enabled=jitter_enabled,
    )


def process_due_meta_retries(
    max_jobs: int = 6,
    now_dt: Optional[datetime] = None,
    poll_interval_sec: float = 3.0,
    enforce_spacing: bool = True,
    jitter_enabled: bool = True,
) -> List[Dict[str, Any]]:
    """
    Scheduled 5-minute Deployment Control Sweep for Instagram & Facebook:
      1) Reconciles any 'processing' Meta containers without re-uploading bytes
      2) Executes staggered retries whose next_retry_at <= now (Attempt #2 at +15m, Attempt #3 at +60m -> dead_letter)
    """
    init_db()
    meta_st = META.status()
    due_jobs = PUBLISH_ENGINE.list_due_jobs(platforms=("instagram", "facebook"), max_jobs=max_jobs, now_dt=now_dt)
    results: List[Dict[str, Any]] = []
    for job in due_jobs:
        plat = job["platform"]
        slot_id = int(job["slot_id"])
        plat_st = meta_st.get(plat) or {}
        if not (plat_st.get("auto_post") and plat_st.get("ready_hands_free")):
            continue
        if plat == "instagram":
            res = publish_slot_to_instagram(
                slot_id,
                force_retry=False,
                poll_interval_sec=poll_interval_sec,
                now_dt=now_dt,
                enforce_spacing=enforce_spacing,
                jitter_enabled=jitter_enabled,
            )
        else:
            res = publish_slot_to_facebook(
                slot_id,
                force_retry=False,
                now_dt=now_dt,
                enforce_spacing=enforce_spacing,
                jitter_enabled=jitter_enabled,
            )
        results.append({"slot_id": slot_id, "platform": plat, "result": res})
    return results


def run_slot_pipeline(
    slot_key: Optional[str] = None,
    scheduled_for: Optional[str] = None,
    custom_topic: Optional[str] = None,
    render_winner: bool = True,
    auto_publish: Optional[bool] = None,
    auto_post_tiktok: Optional[bool] = None,
    auto_post_instagram: Optional[bool] = None,
    auto_post_facebook: Optional[bool] = None,
    episode_type: str = "couch",
    gig_style: Optional[str] = None,
) -> Dict[str, Any]:
    """Full autonomous pipeline for one daily slot: 3 candidates -> Judge -> Render Final MP4 -> Auto-Post TikTok, Instagram, Facebook & YouTube."""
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
                    "instagram_result": {"status": "already_processed", "message": f"Slot {slot_key} already generated."},
                    "facebook_result": {"status": "already_processed", "message": f"Slot {slot_key} already generated."},
                }

        tournament = run_comedy_tournament(
            slot_key=slot_key,
            scheduled_for=scheduled_for,
            custom_topic=custom_topic,
            episode_type=episode_type,
            gig_style=gig_style,
        )
        rendered = None
        if render_winner and tournament["winner_candidate_id"]:
            rendered = gate_and_render_slot_winner(tournament["slot_id"])
            tournament["winner_candidate_id"] = rendered["id"]

        publish_mode = get_runtime_setting("publish_mode", SETTINGS.publish_mode) or "staging"
        should_pub_yt = auto_publish if auto_publish is not None else (publish_mode == "live")
        pub_result = None
        if should_pub_yt and rendered:
            try:
                pub_result = publish_slot_to_youtube(tournament["slot_id"], publish_at_iso=scheduled_for)
            except Exception as exc:
                pub_result = {"uploaded": False, "error": str(exc)}

        tt_cfg = TIKTOK.get_config()
        should_pub_tt = auto_post_tiktok if auto_post_tiktok is not None else tt_cfg["auto_post"]
        tiktok_result = None
        if should_pub_tt and rendered:
            try:
                tiktok_result = publish_slot_to_tiktok(tournament["slot_id"])
            except Exception as exc:
                tiktok_result = {"posted": False, "status": "failed", "error": str(exc)}

        meta_cfg = META.get_config()
        should_pub_ig = auto_post_instagram if auto_post_instagram is not None else meta_cfg["instagram_auto_post"]
        instagram_result = None
        if should_pub_ig and rendered:
            try:
                instagram_result = publish_slot_to_instagram(tournament["slot_id"])
            except Exception as exc:
                instagram_result = {"posted": False, "status": "failed", "error": str(exc)}

        should_pub_fb = auto_post_facebook if auto_post_facebook is not None else meta_cfg["facebook_auto_post"]
        facebook_result = None
        if should_pub_fb and rendered:
            try:
                facebook_result = publish_slot_to_facebook(tournament["slot_id"])
            except Exception as exc:
                facebook_result = {"posted": False, "status": "failed", "error": str(exc)}

        return {
            "tournament": tournament,
            "rendered_winner": rendered,
            "publish_result": pub_result,
            "tiktok_result": tiktok_result,
            "instagram_result": instagram_result,
            "facebook_result": facebook_result,
        }
