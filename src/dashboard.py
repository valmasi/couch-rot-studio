"""Couch Rot Studio — Local Command Center Dashboard & REST API (FastAPI)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import (
    CAST,
    COMEDY_FLAVORS,
    DAILY_BAND_GIG_SLOTS,
    GENRES,
    OUTPUT_DIR,
    SETTINGS,
    SPRITES_DIR,
    WEB_DIR,
    resolve_slot_gig_style,
)
from .db import get_conn, get_cost_summary, get_runtime_setting, init_db, set_runtime_setting
from .llm_router import ROUTER
from .meta_client import BlockedMetaAccountError, META
from .music_engine import GIG_SETS
from .optimizer_agent import (
    get_optimizer_snapshot,
    run_evolution_cycle,
    simulate_audience_feedback_for_staged,
    sync_live_youtube_analytics,
)
from .pipeline import (
    override_slot_winner,
    process_due_meta_retries,
    publish_slot_to_facebook,
    publish_slot_to_instagram,
    publish_slot_to_tiktok,
    publish_slot_to_youtube,
    reconcile_processing_tiktok_posts,
    render_candidate_by_id,
    run_slot_pipeline,
)
from .publish_gates import PUBLISH_ENGINE
from .scheduler import create_scheduler
from .sprite_prep import prepare_all_sprites
from .tiktok_client import BlockedTikTokAccountError, TIKTOK
from .tts_engine import KOKORO_MODEL_PATH, warmup_voice_models_async
from .youtube_client import YOUTUBE

app = FastAPI(title="COUCH ROT Studio — Autonomous Dark Comedy Shorts Factory")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SPRITES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/media/output", StaticFiles(directory=str(OUTPUT_DIR)), name="output_media")
app.mount("/media/sprites", StaticFiles(directory=str(SPRITES_DIR)), name="sprite_media")

_scheduler = None


class GenerateRequest(BaseModel):
    custom_topic: Optional[str] = None
    render_winner: bool = True
    episode_type: str = "couch"
    gig_style: Optional[str] = None


class SettingsUpdate(BaseModel):
    llm_mode: Optional[str] = None
    gemini_api_key: Optional[str] = None
    gemini_model: Optional[str] = None
    ollama_base_url: Optional[str] = None
    ollama_model: Optional[str] = None
    publish_mode: Optional[str] = None
    tiktok_auto_post: Optional[str] = None
    tiktok_post_mode: Optional[str] = None
    tiktok_privacy_level: Optional[str] = None
    tiktok_client_key: Optional[str] = None
    tiktok_client_secret: Optional[str] = None
    tiktok_redirect_uri: Optional[str] = None
    tiktok_webhook_url: Optional[str] = None
    tiktok_webhook_secret: Optional[str] = None
    tiktok_target_username: Optional[str] = None
    tiktok_blocked_accounts: Optional[str] = None
    meta_app_id: Optional[str] = None
    meta_app_secret: Optional[str] = None
    meta_redirect_uri: Optional[str] = None
    meta_public_video_base_url: Optional[str] = None
    meta_blocked_accounts: Optional[str] = None
    instagram_auto_post: Optional[str] = None
    instagram_post_mode: Optional[str] = None
    instagram_webhook_url: Optional[str] = None
    instagram_webhook_secret: Optional[str] = None
    instagram_target_username: Optional[str] = None
    facebook_auto_post: Optional[str] = None
    facebook_post_mode: Optional[str] = None
    facebook_webhook_url: Optional[str] = None
    facebook_webhook_secret: Optional[str] = None
    facebook_target_page_id: Optional[str] = None
    deploy_max_attempts: Optional[str] = None
    deploy_retry_delays_minutes: Optional[str] = None


class MetaTokenConnectRequest(BaseModel):
    access_token: str


class MetaPageSelectRequest(BaseModel):
    page_id: str


def _rel_media_url(path_str: Optional[str]) -> Optional[str]:
    if not path_str:
        return None
    p = Path(path_str)
    try:
        rel = p.resolve().relative_to(OUTPUT_DIR.resolve())
        return "/media/output/" + str(rel).replace("\\", "/")
    except Exception:
        return None


@app.on_event("startup")
def _startup() -> None:
    global _scheduler
    init_db()
    prepare_all_sprites(force=False)
    try:
        reconcile_processing_tiktok_posts()
    except Exception:
        pass
    try:
        process_due_meta_retries(max_jobs=6)
    except Exception:
        pass
    # Auto-start 3x/day scheduler across restarts unless explicitly paused by user
    auto_sched = get_runtime_setting("scheduler_enabled", "true")
    if str(auto_sched).lower() in {"1", "true", "yes", "on"} and not (_scheduler and _scheduler.running):
        _scheduler = create_scheduler()
        _scheduler.start()
    # Pre-warm Kyutai Pocket-TTS (3 actors) + Faster-Whisper in background so live drops have 0.0s model cold-start!
    if "unittest" not in sys.modules:
        warmup_voice_models_async()


@app.on_event("shutdown")
def _shutdown() -> None:
    global _scheduler
    if _scheduler and _scheduler.running:
        _scheduler.shutdown(wait=False)
        _scheduler = None


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = WEB_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h1>Couch Rot Studio</h1><p>Missing web/index.html</p>")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/overview")
def api_overview() -> Dict[str, Any]:
    init_db()
    with get_conn() as conn:
        slot_count = conn.execute("SELECT COUNT(*) AS c FROM slots").fetchone()["c"]
        cand_count = conn.execute("SELECT COUNT(*) AS c FROM candidates").fetchone()["c"]
        rendered_count = conn.execute("SELECT COUNT(*) AS c FROM candidates WHERE video_path IS NOT NULL").fetchone()["c"]
    return {
        "channel": {
            "name": SETTINGS.channel_name,
            "tagline": SETTINGS.channel_tagline,
            "audience": SETTINGS.target_audience,
            "schedule_slots": SETTINGS.schedule_slots,
            "daily_band_gig_slots": {
                s: resolve_slot_gig_style(s) for s in SETTINGS.schedule_slots if resolve_slot_gig_style(s)
            },
            "band_gig_rules": DAILY_BAND_GIG_SLOTS,
            "timezone": SETTINGS.timezone,
            "publish_mode": get_runtime_setting("publish_mode", SETTINGS.publish_mode) or "staging",
        },
        "counts": {
            "slots": slot_count,
            "candidates": cand_count,
            "rendered_videos": rendered_count,
        },
        "llm": ROUTER.probe_backends(),
        "voice_engine": {
            "pocket_tts": "Kyutai Pocket-TTS Neural Actors ($0 Local CPU) + Comedy Laughs",
            "edge_hd": "Multilingual v2 HD Actors ($0) + Comedy Laughs",
            "kokoro": "Kokoro-82M Offline Actors ($0) + Comedy Laughs",
        }.get(
            (get_runtime_setting("tts_engine", SETTINGS.tts_engine) or "pocket_tts").lower(),
            "Kyutai Pocket-TTS Neural Actors ($0 Local CPU) + Comedy Laughs",
        ),
        "youtube": YOUTUBE.status(),
        "tiktok": TIKTOK.status(),
        "meta": META.status(),
        "deploy_queue": PUBLISH_ENGINE.get_queue_snapshot(limit=25),
        "costs": get_cost_summary(),
        "scheduler_running": bool(_scheduler and _scheduler.running),
        "cast": {k: {"name": v["name"], "archetype": v["archetype"], "color": v["color_hex"], "sprite": f"/media/sprites/{v['sprite_file']}"} for k, v in CAST.items()},
        "flavors": COMEDY_FLAVORS,
        "genres": GENRES,
        "gig_sets": {k: {"label": v["label"], "bpm": v["bpm"], "frontman": v["frontman"]} for k, v in GIG_SETS.items()},
    }


@app.get("/api/slots")
def api_slots(limit: int = 20) -> List[Dict[str, Any]]:
    init_db()
    with get_conn() as conn:
        slots = conn.execute(
            "SELECT * FROM slots ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        out: List[Dict[str, Any]] = []
        for s in slots:
            cands = conn.execute(
                "SELECT * FROM candidates WHERE slot_id = ? ORDER BY total_score DESC",
                (s["id"],),
            ).fetchall()
            cand_list = []
            for c in cands:
                analytics = conn.execute(
                    "SELECT * FROM analytics WHERE candidate_id = ? ORDER BY id DESC LIMIT 1",
                    (c["id"],),
                ).fetchone()
                cand_list.append(
                    {
                        "id": c["id"],
                        "candidate_index": c["candidate_index"],
                        "title": c["title"],
                        "episode_type": c["episode_type"] or "couch",
                        "gig_style": c["gig_style"],
                        "genre": c["genre"],
                        "flavor": c["flavor"],
                        "hook_style": c["hook_style"],
                        "lead_character": c["lead_character"],
                        "topic": c["topic"],
                        "lines": json.loads(c["script_json"]),
                        "seo": json.loads(c["seo_json"]),
                        "scores": json.loads(c["scores_json"]),
                        "total_score": c["total_score"],
                        "judge_roast": c["judge_roast"],
                        "is_winner": bool(c["is_winner"]),
                        "video_url": _rel_media_url(c["video_path"]),
                        "thumbnail_url": _rel_media_url(c["thumbnail_path"]),
                        "duration_sec": c["duration_sec"],
                        "llm_backend": c["llm_backend"],
                        "voice_score": c["voice_score"],
                        "voice_passed": bool(c["voice_passed"]) if c["voice_score"] is not None else None,
                        "voice_report": json.loads(c["voice_report_json"]) if c["voice_report_json"] else None,
                        "analytics": dict(analytics) if analytics else None,
                    }
                )
            jobs_rows = conn.execute(
                "SELECT platform, status, attempt_count, max_attempts, next_retry_at, last_error, last_error_code, error_class, remote_url FROM publish_jobs WHERE slot_id = ?",
                (s["id"],),
            ).fetchall()
            jobs_by_plat = {jr["platform"]: dict(jr) for jr in jobs_rows}

            out.append(
                {
                    "id": s["id"],
                    "slot_key": s["slot_key"],
                    "scheduled_for": s["scheduled_for"],
                    "status": s["status"],
                    "episode_type": s["episode_type"] or "couch",
                    "gig_style": s["gig_style"],
                    "trend_topic": s["trend_topic"],
                    "winner_candidate_id": s["winner_candidate_id"],
                    "youtube_video_id": s["youtube_video_id"],
                    "youtube_url": s["youtube_url"],
                    "tiktok_publish_id": s["tiktok_publish_id"],
                    "tiktok_status": s["tiktok_status"] or "pending",
                    "tiktok_url": s["tiktok_url"],
                    "tiktok_error": s["tiktok_error"],
                    "tiktok_caption": s["tiktok_caption"],
                    "instagram_media_id": s["instagram_media_id"],
                    "instagram_status": s["instagram_status"] or "pending",
                    "instagram_url": s["instagram_url"],
                    "instagram_error": s["instagram_error"],
                    "instagram_caption": s["instagram_caption"],
                    "facebook_video_id": s["facebook_video_id"],
                    "facebook_status": s["facebook_status"] or "pending",
                    "facebook_url": s["facebook_url"],
                    "facebook_error": s["facebook_error"],
                    "facebook_caption": s["facebook_caption"],
                    "publish_jobs": jobs_by_plat,
                    "created_at": s["created_at"],
                    "candidates": cand_list,
                }
            )
    return out


@app.post("/api/slots/generate")
def api_generate_slot(req: GenerateRequest) -> Dict[str, Any]:
    res = run_slot_pipeline(
        custom_topic=req.custom_topic.strip() if req.custom_topic else None,
        render_winner=req.render_winner,
        auto_publish=False,
        episode_type=req.episode_type or "couch",
        gig_style=req.gig_style,
    )
    winner = res.get("rendered_winner") or {}
    tt = res.get("tiktok_result") or {}
    ig = res.get("instagram_result") or {}
    fb = res.get("facebook_result") or {}
    return {
        "slot_id": res["tournament"]["slot_id"],
        "winner_title": winner.get("title"),
        "winner_video_url": _rel_media_url(winner.get("video_path")),
        "duration_sec": winner.get("duration_sec"),
        "tiktok": tt,
        "instagram": ig,
        "facebook": fb,
    }


@app.post("/api/slots/{slot_id}/override/{candidate_id}")
def api_override_winner(slot_id: int, candidate_id: int) -> Dict[str, Any]:
    try:
        res = override_slot_winner(slot_id, candidate_id, render_now=True)
        return {
            "ok": True,
            "winner_id": candidate_id,
            "video_url": _rel_media_url(res.get("video_path")),
            "duration_sec": res.get("duration_sec"),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/candidates/{candidate_id}/render")
def api_render_candidate(candidate_id: int) -> Dict[str, Any]:
    try:
        res = render_candidate_by_id(candidate_id)
        return {"ok": True, "video_url": _rel_media_url(res.get("video_path")), "duration_sec": res.get("duration_sec")}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/slots/{slot_id}/publish")
def api_publish_slot(slot_id: int) -> Dict[str, Any]:
    try:
        return publish_slot_to_youtube(slot_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/slots/{slot_id}/publish-tiktok")
def api_publish_slot_tiktok(slot_id: int) -> Dict[str, Any]:
    try:
        return publish_slot_to_tiktok(slot_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/tiktok/status")
def api_tiktok_status() -> Dict[str, Any]:
    init_db()
    with get_conn() as conn:
        logs = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM tiktok_post_log ORDER BY id DESC LIMIT 20"
            ).fetchall()
        ]
    return {"status": TIKTOK.status(), "recent_logs": logs}


@app.get("/api/tiktok/oauth/start")
def api_tiktok_oauth_start():
    try:
        auth = TIKTOK.build_oauth_authorize_url()
        return RedirectResponse(url=auth["url"])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/tiktok/oauth/callback")
def api_tiktok_oauth_callback(code: Optional[str] = None, state: Optional[str] = None, error: Optional[str] = None):
    if error or not code or not state:
        return RedirectResponse(url=f"/?tiktok_error={error or 'missing_code'}")
    try:
        TIKTOK.exchange_oauth_code(code=code, state=state)
        return RedirectResponse(url="/?tiktok=connected")
    except BlockedTikTokAccountError as exc:
        html_msg = f"""<!DOCTYPE html><html><body style='background:#0b0d14;color:#f8fafc;font-family:Inter,sans-serif;padding:48px;max-width:680px;margin:auto'>
        <h1 style='color:#fb7185'>🛑 Personal TikTok Account Blocked</h1>
        <p style='font-size:15px;line-height:1.6'>{str(exc)}</p>
        <ol style='color:#cbd5e1;line-height:1.8'>
          <li>Open <a href='https://www.tiktok.com/logout' target='_blank' style='color:#38bdf8'>tiktok.com/logout</a> to sign out of <b>reform_boy_in_london</b>.</li>
          <li>Sign into your <b>NEW dedicated COUCH ROT TikTok channel</b>.</li>
          <li>Return to the Dashboard and click <b>Connect NEW TikTok Channel (OAuth)</b>.</li>
        </ol>
        <p style='margin-top:24px'><a href='/' style='background:#ffb020;color:#0b0d14;padding:12px 20px;border-radius:10px;text-decoration:none;font-weight:800'>← Back to COUCH ROT Studio</a></p>
        </body></html>"""
        return HTMLResponse(content=html_msg, status_code=403)
    except Exception as exc:
        return RedirectResponse(url=f"/?tiktok_error={str(exc)[:120]}")


@app.post("/api/tiktok/disconnect")
def api_tiktok_disconnect() -> Dict[str, Any]:
    res = TIKTOK.disconnect()
    return {**res, "status": TIKTOK.status()}


@app.post("/api/tiktok/test-webhook")
def api_tiktok_test_webhook() -> Dict[str, Any]:
    try:
        return TIKTOK.test_webhook()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# =============================================================================
# META (INSTAGRAM REELS + FACEBOOK PAGE REELS) & RETRY CONTROL GATES API
# =============================================================================
@app.get("/api/meta/status")
def api_meta_status() -> Dict[str, Any]:
    init_db()
    return {
        "status": META.status(),
        "queue": PUBLISH_ENGINE.get_queue_snapshot(limit=25),
    }


@app.get("/api/meta/oauth/start")
def api_meta_oauth_start(mode: str = "both"):
    try:
        scope_mode = "facebook" if mode.lower() == "facebook" else "both"
        auth = META.build_oauth_authorize_url(scope_mode=scope_mode)
        return RedirectResponse(url=auth["url"])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/meta/oauth/callback")
def api_meta_oauth_callback(
    code: Optional[str] = None,
    state: Optional[str] = None,
    error: Optional[str] = None,
    error_description: Optional[str] = None,
):
    if error or not code or not state:
        return RedirectResponse(url=f"/?meta_error={error_description or error or 'missing_code'}")
    try:
        META.exchange_oauth_code(code=code, state=state)
        return RedirectResponse(url="/?meta=connected")
    except BlockedMetaAccountError as exc:
        html_msg = f"""<!DOCTYPE html><html><body style='background:#0b0d14;color:#f8fafc;font-family:Inter,sans-serif;padding:48px;max-width:680px;margin:auto'>
        <h1 style='color:#fb7185'>🛑 Personal Meta Account Blocked</h1>
        <p style='font-size:15px;line-height:1.6'>{str(exc)}</p>
        <p style='color:#cbd5e1'>Please grant access to your dedicated <b>COUCH ROT Facebook Page</b> &amp; linked <b>Instagram Professional account</b>.</p>
        <p style='margin-top:24px'><a href='/' style='background:#ffb020;color:#0b0d14;padding:12px 20px;border-radius:10px;text-decoration:none;font-weight:800'>← Back to COUCH ROT Studio</a></p>
        </body></html>"""
        return HTMLResponse(content=html_msg, status_code=403)
    except Exception as exc:
        return RedirectResponse(url=f"/?meta_error={str(exc)[:140]}")


@app.post("/api/meta/connect-token")
def api_meta_connect_token(req: MetaTokenConnectRequest) -> Dict[str, Any]:
    try:
        rec = META.connect_with_access_token(req.access_token)
        return {"ok": True, "page_id": rec["page_id"], "page_name": rec["page_name"], "ig_username": rec["ig_username"], "status": META.status()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/meta/select-page")
def api_meta_select_page(req: MetaPageSelectRequest) -> Dict[str, Any]:
    try:
        rec = META.select_page(req.page_id)
        return {"ok": True, "page_id": rec["page_id"], "page_name": rec["page_name"], "ig_username": rec["ig_username"], "status": META.status()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/meta/disconnect")
def api_meta_disconnect() -> Dict[str, Any]:
    res = META.disconnect()
    return {**res, "status": META.status()}


@app.post("/api/meta/test-webhook/{platform}")
def api_meta_test_webhook(platform: str) -> Dict[str, Any]:
    if platform not in {"instagram", "facebook"}:
        raise HTTPException(status_code=400, detail="Platform must be 'instagram' or 'facebook'")
    try:
        return META.test_webhook(platform)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/slots/{slot_id}/publish-instagram")
def api_publish_slot_instagram(slot_id: int, force_retry: bool = False) -> Dict[str, Any]:
    try:
        return publish_slot_to_instagram(slot_id, force_retry=force_retry)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/slots/{slot_id}/publish-facebook")
def api_publish_slot_facebook(slot_id: int, force_retry: bool = False) -> Dict[str, Any]:
    try:
        return publish_slot_to_facebook(slot_id, force_retry=force_retry)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/meta/retry-sweep")
def api_meta_retry_sweep() -> Dict[str, Any]:
    try:
        processed = process_due_meta_retries(max_jobs=10)
        return {"ok": True, "processed": processed, "queue": PUBLISH_ENGINE.get_queue_snapshot(limit=25)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/optimizer")
def api_optimizer() -> Dict[str, Any]:
    return get_optimizer_snapshot()


@app.post("/api/optimizer/evolve")
def api_optimizer_evolve(include_simulation: bool = True) -> Dict[str, Any]:
    yt_sync = sync_live_youtube_analytics()
    sim_res = simulate_audience_feedback_for_staged() if include_simulation else []
    evo = run_evolution_cycle()
    return {"youtube_sync": yt_sync, "simulated_benchmarked": len(sim_res), "evolution": evo}


@app.post("/api/scheduler/toggle")
def api_toggle_scheduler() -> Dict[str, Any]:
    global _scheduler
    if _scheduler and _scheduler.running:
        _scheduler.shutdown(wait=False)
        _scheduler = None
        set_runtime_setting("scheduler_enabled", "false")
        return {"running": False}
    _scheduler = create_scheduler()
    _scheduler.start()
    set_runtime_setting("scheduler_enabled", "true")
    return {"running": True, "jobs": len(_scheduler.get_jobs())}


@app.post("/api/settings")
def api_update_settings(upd: SettingsUpdate) -> Dict[str, Any]:
    for field, val in upd.model_dump(exclude_none=True).items():
        set_runtime_setting(field, str(val).strip())
    return {
        "ok": True,
        "llm": ROUTER.probe_backends(),
        "tiktok": TIKTOK.status(),
        "meta": META.status(),
        "publish_mode": get_runtime_setting("publish_mode", SETTINGS.publish_mode),
    }


def run_dashboard() -> None:
    uvicorn.run(
        "src.dashboard:app",
        host=SETTINGS.dashboard_host,
        port=SETTINGS.dashboard_port,
        reload=False,
    )


if __name__ == "__main__":
    run_dashboard()
