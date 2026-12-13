"""3-Shorts-Per-Day (2 Couch Banter + 1 Rotating Band Gig) Autonomous Scheduler + Self-Improving Agent Loop."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None  # type: ignore[assignment]

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from .config import SETTINGS, resolve_slot_gig_style
from .db import init_db
from .optimizer_agent import run_evolution_cycle, sync_live_youtube_analytics
from .pipeline import (
    process_due_meta_retries,
    reconcile_processing_tiktok_posts,
    retry_failed_tiktok_posts,
    run_slot_pipeline,
)

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
log = logging.getLogger("couch_rot.scheduler")


def _local_now() -> datetime:
    if SETTINGS.timezone and SETTINGS.timezone.lower() != "local" and ZoneInfo is not None:
        try:
            return datetime.now(ZoneInfo(SETTINGS.timezone))
        except Exception:
            pass
    return datetime.now().astimezone()


def _job_run_slot(slot_label: str) -> None:
    now_local = _local_now()
    now_utc = datetime.now(timezone.utc)
    gig_style = resolve_slot_gig_style(slot_label, for_date=now_local.date())
    ep_type = "band_gig" if gig_style else "couch"
    slot_key = f"auto_{now_local.strftime('%Y%m%d')}_{slot_label.replace(':', '')}_{ep_type}"
    publish_at = (now_utc + timedelta(minutes=25)).isoformat(timespec="seconds").replace("+00:00", "Z")
    log.info("Starting 3-candidate %s tournament for slot %s (gig=%s)...", ep_type, slot_key, gig_style or "none")
    try:
        res = run_slot_pipeline(
            slot_key=slot_key,
            scheduled_for=publish_at,
            render_winner=True,
            episode_type=ep_type,
            gig_style=gig_style,
        )
        winner = res.get("rendered_winner") or {}
        tt = res.get("tiktok_result") or {}
        ig = res.get("instagram_result") or {}
        fb = res.get("facebook_result") or {}
        log.info(
            "Slot %s COMPLETE! Winner: '%s' (score %.1f) -> %s | TikTok: %s | IG: %s | FB: %s",
            slot_key,
            winner.get("title"),
            winner.get("total_score", 0.0),
            winner.get("video_path"),
            tt.get("status", "skipped"),
            ig.get("status", "skipped"),
            fb.get("status", "skipped"),
        )
    except Exception as exc:
        log.exception("Slot %s failed: %s", slot_key, exc)


def _job_retry_tiktok() -> None:
    try:
        reconciled = reconcile_processing_tiktok_posts(max_slots=10)
        if reconciled:
            log.info("TikTok status reconciliation updated %d slot(s): %s", len(reconciled), reconciled)
        retried = retry_failed_tiktok_posts(max_slots=2)
        if retried:
            log.info("TikTok auto-retry sweep processed %d slot(s).", len(retried))
    except Exception as exc:
        log.exception("TikTok retry sweep failed: %s", exc)


def _job_retry_meta_deploys() -> None:
    """5-minute deployment control sweep: reconciles processing IG/FB containers & runs due staggered retries (up to 3x)."""
    try:
        processed = process_due_meta_retries(max_jobs=6)
        if processed:
            log.info(
                "Meta (IG/FB) control-gate retry sweep processed %d job(s): %s",
                len(processed),
                [(p["slot_id"], p["platform"], p["result"].get("status")) for p in processed],
            )
    except Exception as exc:
        log.exception("Meta (IG/FB) retry sweep failed: %s", exc)


def _job_optimize_channel() -> None:
    log.info("Running Self-Improving Growth & SEO Agent cycle...")
    try:
        sync_res = sync_live_youtube_analytics()
        evo_res = run_evolution_cycle()
        log.info("Analytics sync: %s | Evolution: %s", sync_res, evo_res.get("changelog") or evo_res.get("message"))
    except Exception as exc:
        log.exception("Optimizer cycle failed: %s", exc)


def create_scheduler() -> BackgroundScheduler:
    init_db()
    job_defaults = {"coalesce": True, "max_instances": 1, "misfire_grace_time": 3600}
    if SETTINGS.timezone and SETTINGS.timezone.lower() != "local":
        try:
            sched = BackgroundScheduler(timezone=SETTINGS.timezone, job_defaults=job_defaults)
        except Exception:
            sched = BackgroundScheduler(job_defaults=job_defaults)
    else:
        sched = BackgroundScheduler(job_defaults=job_defaults)

    # Register all 3 daily slots (each fires 25 minutes before target publish time so winner renders ahead!)
    for slot_hhmm in SETTINGS.schedule_slots:
        hh, mm = [int(x) for x in slot_hhmm.split(":")]
        fire_dt = datetime(2026, 1, 1, hh, mm) - timedelta(minutes=25)
        sched.add_job(
            _job_run_slot,
            trigger=CronTrigger(hour=fire_dt.hour, minute=fire_dt.minute),
            args=[slot_hhmm],
            id=f"short_slot_{slot_hhmm}",
            replace_existing=True,
        )

    # Run the Self-Improving Optimizer Agent every 6 hours
    sched.add_job(
        _job_optimize_channel,
        trigger=CronTrigger(hour="*/6", minute=10),
        id="self_improving_optimizer",
        replace_existing=True,
    )

    # Hands-free TikTok retry sweep every 30 minutes for any transient upload hiccups
    sched.add_job(
        _job_retry_tiktok,
        trigger=CronTrigger(minute="*/30"),
        id="tiktok_retry_sweep",
        replace_existing=True,
    )

    # Hands-free Instagram + Facebook Reels staggered retry & container reconciliation sweep every 5 minutes
    sched.add_job(
        _job_retry_meta_deploys,
        trigger=CronTrigger(minute="*/5"),
        id="meta_deploy_retry_sweep",
        replace_existing=True,
    )
    return sched


def main() -> None:
    sched = create_scheduler()
    sched.start()
    log.info("COUCH ROT 3x/day Autonomous Scheduler ONLINE (%d slots/day, tz=%s)", len(SETTINGS.schedule_slots), SETTINGS.timezone)
    for job in sched.get_jobs():
        log.info("  Scheduled job: %s -> next run %s", job.id, job.next_run_time)
    try:
        while True:
            time.sleep(30)
    except KeyboardInterrupt:
        sched.shutdown()


if __name__ == "__main__":
    main()
