"""
Multi-Platform Deployment Control Gates & 3-Attempt Staggered Retry State Machine.

Protects automated publishing to Instagram Reels and Facebook Page Reels with 6 pre-flight
control gates, deterministic idempotency (zero duplicate posts), error classification
(transient vs. auth_required vs. permanent), per-platform circuit breaker, and staggered
time-window retries (Attempt #1 immediate -> Attempt #2 +15m -> Attempt #3 +60m -> dead_letter).
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import imageio_ffmpeg

from .config import SETTINGS
from .db import get_conn, get_runtime_setting, init_db, utc_now

# Official Meta platform safety ceilings (buffer under hard 24h API caps)
PLATFORM_DAILY_CAPS: Dict[str, int] = {
    "instagram": 45,  # Meta Content Publishing API limit is 50/24h
    "facebook": 28,   # Meta Page Reels API limit is 30/24h
}
PLATFORM_MIN_SPACING_SEC: Dict[str, int] = {
    "instagram": 180,  # >= 3 min between automated Reels on the same IG account
    "facebook": 180,   # >= 3 min between automated Reels on the same FB Page
}

# Meta Graph API error code classification sets
META_AUTH_CODES = {"190", "102", "463", "467"}
META_PERMANENT_CODES = {"10", "200", "368", "2207006", "2207013", "2207023", "2207032"}
META_TRANSIENT_CODES = {
    "1", "2", "4", "17", "32", "341", "613",
    "2207001", "2207024", "2207026", "2207050", "2207051",
}


class PublishError(RuntimeError):
    """Structured publishing error carrying classification metadata for retry gates."""

    def __init__(
        self,
        message: str,
        error_code: str = "",
        http_status: Optional[int] = None,
        error_class: Optional[str] = None,
        remote_container_id: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.error_code = str(error_code or "")
        self.http_status = http_status
        self.remote_container_id = remote_container_id
        if error_class in {"transient", "permanent", "auth_required"}:
            self.error_class = error_class
        else:
            self.error_class, self.error_code, _ = classify_publish_error(
                message, error_code=self.error_code, http_status=http_status
            )


def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def get_retry_policy() -> Dict[str, Any]:
    """Read active max_attempts (default 3) & staggered retry delays in minutes (default [15, 60])."""
    raw_max = get_runtime_setting("deploy_max_attempts", str(SETTINGS.deploy_max_attempts)) or "3"
    try:
        max_attempts = max(1, min(5, int(raw_max)))
    except Exception:
        max_attempts = 3

    raw_delays = get_runtime_setting("deploy_retry_delays_minutes", SETTINGS.deploy_retry_delays_minutes) or "15,60"
    delays: List[int] = []
    for part in raw_delays.split(","):
        p = part.strip()
        if not p:
            continue
        try:
            delays.append(max(1, int(p)))
        except Exception:
            continue
    if not delays:
        delays = [15, 60]
    return {"max_attempts": max_attempts, "retry_delays_minutes": delays}


def compute_next_retry_time(
    attempt_number: int,
    slot_id: int,
    platform: str,
    now_dt: Optional[datetime] = None,
    delays_minutes: Optional[List[int]] = None,
    jitter_enabled: bool = True,
) -> datetime:
    """
    Compute the staggered future retry timestamp for a failed attempt:
      - After Attempt #1 fails -> +15 min (+ deterministic 0..90s jitter)
      - After Attempt #2 fails -> +60 min (+ deterministic 0..90s jitter)
    Ensures Instagram & Facebook retry at distinct times rather than colliding!
    """
    now = now_dt or datetime.now(timezone.utc)
    delays = delays_minutes or get_retry_policy()["retry_delays_minutes"]
    idx = min(max(0, attempt_number - 1), len(delays) - 1)
    base_min = delays[idx]
    jitter_sec = 0
    if jitter_enabled:
        seed = hashlib.sha256(f"{platform}:{slot_id}:{attempt_number}".encode("utf-8")).digest()
        jitter_sec = int.from_bytes(seed[:2], "big") % 91  # 0..90s staggered spread
    return now + timedelta(minutes=base_min, seconds=jitter_sec)


def compute_video_idempotency_key(platform: str, slot_id: int, candidate_id: int, video_path: Path) -> str:
    """Fast content-addressed idempotency key preventing accidental double-posting."""
    h = hashlib.sha256()
    h.update(f"{platform.lower()}:{slot_id}:{candidate_id}:".encode("utf-8"))
    if video_path.exists():
        size = video_path.stat().st_size
        h.update(str(size).encode("utf-8"))
        with video_path.open("rb") as fh:
            h.update(fh.read(65536))
            if size > 131072:
                fh.seek(size // 2)
                h.update(fh.read(65536))
                fh.seek(max(0, size - 65536))
                h.update(fh.read(65536))
    return h.hexdigest()[:32]


def classify_publish_error(
    message: str,
    error_code: str = "",
    http_status: Optional[int] = None,
) -> Tuple[str, str, str]:
    """
    Classify deployment failures so retry budgets are spent intelligently:
      - 'auth_required': expired/revoked Meta OAuth token -> stop & notify admin
      - 'permanent': blocked personal account, missing permissions, invalid video format -> stop immediately
      - 'transient': 5xx, 429 rate-limit, network timeout, Meta processing hiccup -> schedule staggered retry!
    """
    msg_l = (message or "").lower()
    code_s = str(error_code or "").strip()

    if "blocked" in msg_l and ("account" in msg_l or "page" in msg_l or "target channel" in msg_l):
        return "permanent", code_s or "ACCOUNT_BLOCKED", "Blocked personal account or target allowlist mismatch"

    if code_s in META_AUTH_CODES or http_status == 401 or any(
        k in msg_l
        for k in (
            "error validating access token",
            "session has expired",
            "invalid oauth",
            "token expired",
            "not connected",
            "missing page access token",
        )
    ):
        return "auth_required", code_s or "AUTH_EXPIRED", "Meta access token missing, expired, or revoked"

    if code_s in META_TRANSIENT_CODES or (http_status is not None and http_status in {408, 429, 500, 502, 503, 504}):
        return "transient", code_s or f"HTTP_{http_status}", "Transient Meta API or rate-limit failure"

    if any(
        k in msg_l
        for k in (
            "timeout",
            "timed out",
            "connection reset",
            "connecterror",
            "remoteprotocolerror",
            "temporarily unavailable",
            "rate limit",
            "too many requests",
            "processingfailederror",
            "processing failed",
            "try again",
            "please reduce the amount of data",
            "service unavailable",
            "bad gateway",
            "gateway timeout",
            "network",
            "dns",
            "ssl",
            "not ready",
        )
    ):
        return "transient", code_s or "TRANSIENT_NETWORK_OR_PROCESSING", "Transient network or Meta processing error"

    if code_s in META_PERMANENT_CODES or http_status in {400, 403, 404, 422}:
        return "permanent", code_s or f"HTTP_{http_status}", "Non-retryable permission, policy, or payload error"

    # Unknown unexpected error defaults to transient so staggered retry gets a clean shot
    return "transient", code_s or "UNKNOWN_TRANSIENT", "Unclassified failure treated as transient"


def probe_reel_media_integrity(video_path: Path) -> Dict[str, Any]:
    """
    Gate 1 — Verify MP4 matches Meta Instagram & Facebook Reels technical specs BEFORE uploading:
      - Exists, 50 KB .. 1,000 MB, valid ISO BMFF ('ftyp') header
      - Duration between 3.0s and 90.0s (Meta Reels hard bounds)
      - Resolution >= 540x960 vertical 9:16, H.264 video + AAC audio present
    """
    issues: List[str] = []
    info: Dict[str, Any] = {
        "exists": video_path.exists(),
        "size_bytes": 0,
        "duration_sec": None,
        "width": None,
        "height": None,
        "video_codec": None,
        "audio_codec": None,
    }
    if not video_path.exists():
        return {"passed": False, "issues": [f"Video file missing: {video_path}"], "info": info}

    size = video_path.stat().st_size
    info["size_bytes"] = size
    if size < 50_000:
        issues.append(f"Video file too small ({size} bytes)")
    if size > 1_000_000_000:
        issues.append(f"Video exceeds 1 GB Meta Reels cap ({size} bytes)")

    with video_path.open("rb") as fh:
        head = fh.read(32)
    if b"ftyp" not in head:
        issues.append("Invalid MP4 container header (missing ISO BMFF 'ftyp' box)")

    # Lightweight media stream probe using bundled imageio_ffmpeg (zero extra deps)
    try:
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        proc = subprocess.run(
            [ff, "-hide_banner", "-i", str(video_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15,
            check=False,
        )
        stderr = proc.stderr or ""
        m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
        if m_dur:
            dur = int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))
            info["duration_sec"] = round(dur, 2)
            if dur < 3.0:
                issues.append(f"Reel duration {dur:.1f}s is below Meta 3.0s minimum")
            elif dur > 90.0:
                issues.append(f"Reel duration {dur:.1f}s exceeds Meta 90.0s Reels limit")

        m_vid = re.search(r"Stream #.*Video:\s*([a-zA-Z0-9_]+).*?,\s*(\d{3,4})x(\d{3,4})", stderr)
        if m_vid:
            vcodec, w, h = m_vid.group(1).lower(), int(m_vid.group(2)), int(m_vid.group(3))
            info["video_codec"] = vcodec
            info["width"] = w
            info["height"] = h
            if vcodec not in {"h264", "hevc"}:
                issues.append(f"Unsupported video codec '{vcodec}' (Meta Reels requires H.264/HEVC)")
            if w < 540 or h < 960:
                issues.append(f"Resolution {w}x{h} below Meta Reels minimum (540x960)")
            if h < w:
                issues.append(f"Video is landscape ({w}x{h}); Reels require vertical 9:16")
        else:
            issues.append("No valid video stream detected in MP4")

        m_aud = re.search(r"Stream #.*Audio:\s*([a-zA-Z0-9_]+)", stderr)
        if m_aud:
            acodec = m_aud.group(1).lower()
            info["audio_codec"] = acodec
            if acodec not in {"aac", "mp3"}:
                issues.append(f"Unsupported audio codec '{acodec}' (Meta Reels requires AAC)")
        else:
            issues.append("No audio track detected in MP4")
    except Exception as exc:
        issues.append(f"FFmpeg media probe failed: {exc}")

    return {"passed": len(issues) == 0, "issues": issues, "info": info}


def _update_slot_platform_columns(
    slot_id: int,
    platform: str,
    status: str,
    remote_id: Optional[str] = None,
    remote_url: str = "",
    error_msg: Optional[str] = None,
    caption: Optional[str] = None,
) -> None:
    now = utc_now()
    with get_conn() as conn:
        if platform == "instagram":
            conn.execute(
                """
                UPDATE slots
                SET instagram_media_id = COALESCE(?, instagram_media_id),
                    instagram_status = ?,
                    instagram_url = CASE WHEN ? != '' THEN ? ELSE instagram_url END,
                    instagram_error = ?,
                    instagram_caption = COALESCE(?, instagram_caption),
                    updated_at = ?
                WHERE id = ?
                """,
                (remote_id, status, remote_url, remote_url, error_msg, caption, now, slot_id),
            )
        elif platform == "facebook":
            conn.execute(
                """
                UPDATE slots
                SET facebook_video_id = COALESCE(?, facebook_video_id),
                    facebook_status = ?,
                    facebook_url = CASE WHEN ? != '' THEN ? ELSE facebook_url END,
                    facebook_error = ?,
                    facebook_caption = COALESCE(?, facebook_caption),
                    updated_at = ?
                WHERE id = ?
                """,
                (remote_id, status, remote_url, remote_url, error_msg, caption, now, slot_id),
            )


class PublishControlEngine:
    """
    Production deployment orchestrator with 6 Pre-Flight Control Gates,
    per-platform circuit breaker, processing container reconciliation,
    and automatic staggered retries across different time windows (up to 3 attempts).
    """

    def _get_or_create_job(
        self,
        slot_id: int,
        candidate_id: int,
        platform: str,
        idem_key: str,
        max_attempts: int,
    ) -> Dict[str, Any]:
        now = utc_now()
        with get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM publish_jobs WHERE slot_id = ? AND platform = ?",
                (slot_id, platform),
            ).fetchone()
            if row:
                d = dict(row)
                # If the user overrode the winner / re-rendered a new video, reset stale non-published job cleanly!
                if d["idempotency_key"] != idem_key and d["status"] != "published":
                    conn.execute(
                        """
                        UPDATE publish_jobs
                        SET candidate_id = ?, idempotency_key = ?, status = 'queued',
                            attempt_count = 0, max_attempts = ?, next_retry_at = NULL,
                            remote_container_id = NULL, last_error = NULL, last_error_code = NULL,
                            error_class = NULL, updated_at = ?
                        WHERE id = ?
                        """,
                        (candidate_id, idem_key, max_attempts, now, d["id"]),
                    )
                    row = conn.execute("SELECT * FROM publish_jobs WHERE id = ?", (d["id"],)).fetchone()
                    return dict(row)
                return d

            cur = conn.execute(
                """
                INSERT INTO publish_jobs (
                    slot_id, candidate_id, platform, idempotency_key, status,
                    attempt_count, max_attempts, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'queued', 0, ?, ?, ?)
                """,
                (slot_id, candidate_id, platform, idem_key, max_attempts, now, now),
            )
            row = conn.execute("SELECT * FROM publish_jobs WHERE id = ?", (cur.lastrowid,)).fetchone()
            return dict(row)

    def _check_platform_quota(
        self, platform: str, now: datetime, enforce_spacing: bool = True
    ) -> Dict[str, Any]:
        cap = PLATFORM_DAILY_CAPS.get(platform, 25)
        min_spacing = PLATFORM_MIN_SPACING_SEC.get(platform, 180)
        since_24h = _iso(now - timedelta(hours=24))
        with get_conn() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt, MAX(created_at) AS last_pub
                FROM publish_attempt_log
                WHERE platform = ? AND status IN ('published', 'webhook_sent') AND created_at >= ?
                """,
                (platform, since_24h),
            ).fetchone()
        cnt = int(row["cnt"] or 0)
        last_pub_dt = _parse_iso(row["last_pub"])
        if cnt >= cap:
            return {
                "passed": False,
                "reason": f"Daily {platform} safety cap reached ({cnt}/{cap} in last 24h)",
                "defer_minutes": 60,
                "published_24h": cnt,
                "cap_24h": cap,
            }
        if enforce_spacing and last_pub_dt is not None:
            elapsed = (now - last_pub_dt).total_seconds()
            if elapsed < min_spacing:
                wait_sec = int(min_spacing - elapsed) + 5
                return {
                    "passed": False,
                    "reason": f"{platform} pacing cooldown active ({int(elapsed)}s < {min_spacing}s minimum spacing)",
                    "defer_seconds": wait_sec,
                    "published_24h": cnt,
                    "cap_24h": cap,
                }
        return {"passed": True, "published_24h": cnt, "cap_24h": cap}

    def _check_circuit_breaker(self, platform: str, now: datetime) -> Dict[str, Any]:
        """Trip a 20-minute safety pause if 3 consecutive recent attempts across distinct slots failed."""
        since_30m = _iso(now - timedelta(minutes=30))
        with get_conn() as conn:
            recent = conn.execute(
                """
                SELECT slot_id, status, error_class, created_at
                FROM publish_attempt_log
                WHERE platform = ? AND created_at >= ?
                  AND status NOT IN ('skipped', 'deferred', 'processing')
                ORDER BY id DESC LIMIT 6
                """,
                (platform, since_30m),
            ).fetchall()

        seen_slots = set()
        consecutive_failures = 0
        for r in recent:
            if r["status"] in {"published", "webhook_sent"}:
                break
            if r["status"] in {"retry_scheduled", "dead_letter", "failed", "auth_required"} and r["error_class"] in {
                "transient",
                "auth_required",
            }:
                if r["slot_id"] not in seen_slots:
                    seen_slots.add(r["slot_id"])
                    consecutive_failures += 1
            if consecutive_failures >= 3:
                return {
                    "passed": False,
                    "open": True,
                    "reason": f"Circuit breaker OPEN for {platform}: 3 consecutive distinct slots failed in last 30m",
                    "defer_minutes": 20,
                }
        return {"passed": True, "open": False, "recent_failures": consecutive_failures}

    def _record_attempt(
        self,
        job_id: int,
        slot_id: int,
        candidate_id: int,
        platform: str,
        attempt_number: int,
        mode: str,
        status: str,
        gate_checks: Dict[str, Any],
        detail: str,
        error_class: Optional[str] = None,
        error_code: Optional[str] = None,
        remote_container_id: Optional[str] = None,
        remote_media_id: Optional[str] = None,
        remote_url: Optional[str] = None,
        scheduled_retry_at: Optional[str] = None,
        created_at: Optional[str] = None,
    ) -> None:
        with get_conn() as conn:
            conn.execute(
                """
                INSERT INTO publish_attempt_log (
                    job_id, slot_id, candidate_id, platform, attempt_number, mode, status,
                    error_class, error_code, remote_container_id, remote_media_id, remote_url,
                    gate_checks_json, detail, scheduled_retry_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    slot_id,
                    candidate_id,
                    platform,
                    attempt_number,
                    mode,
                    status,
                    error_class,
                    error_code,
                    remote_container_id,
                    remote_media_id,
                    remote_url,
                    json.dumps(gate_checks),
                    detail,
                    scheduled_retry_at,
                    created_at or utc_now(),
                ),
            )

    def execute_deployment(
        self,
        *,
        slot_id: int,
        candidate: Dict[str, Any],
        platform: str,
        mode: str,
        caption: str,
        account_check_fn: Callable[[], None],
        deploy_fn: Callable[[int, Optional[str]], Dict[str, Any]],
        reconcile_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
        force_retry: bool = False,
        enforce_spacing: bool = True,
        now_dt: Optional[datetime] = None,
        jitter_enabled: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute one controlled deployment attempt through all 6 Pre-Flight Control Gates,
        persist immutable audit telemetry, and schedule staggered retries (up to 3 attempts) on transient failures.
        """
        init_db()
        now = now_dt or datetime.now(timezone.utc)
        now_iso = _iso(now)
        policy = get_retry_policy()
        max_attempts = policy["max_attempts"]
        video_path = Path(candidate["video_path"])
        idem_key = compute_video_idempotency_key(platform, slot_id, candidate["id"], video_path)

        job = self._get_or_create_job(slot_id, candidate["id"], platform, idem_key, max_attempts)
        job_id = int(job["id"])

        # Manual override ("Reset & Retry Now") resets an exhausted/dead_letter or waiting job cleanly
        if force_retry and job["status"] in {"dead_letter", "failed_permanent", "auth_required", "retry_scheduled"}:
            with get_conn() as conn:
                conn.execute(
                    """
                    UPDATE publish_jobs
                    SET status = 'queued', attempt_count = 0, next_retry_at = NULL,
                        last_error = NULL, last_error_code = NULL, error_class = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (now_iso, job_id),
                )
            job["status"] = "queued"
            job["attempt_count"] = 0
            job["next_retry_at"] = None

        gates: Dict[str, Any] = {}

        # ── GATE 6a: Idempotency & Duplicate Publish Guard ─────────────────────
        if job["status"] in {"published", "webhook_sent"} and not force_retry:
            gates["idempotency"] = {"passed": True, "already_published": True}
            return {
                "posted": True,
                "platform": platform,
                "status": job["status"],
                "attempt_count": job["attempt_count"],
                "max_attempts": job["max_attempts"],
                "remote_media_id": job["remote_media_id"],
                "remote_url": job["remote_url"] or "",
                "gates": gates,
                "message": f"Already published to {platform} (idempotency guard prevented duplicate post).",
            }

        # ── GATE 6b: Retry Budget & Staggered Retry Window Guard ───────────────
        if int(job["attempt_count"]) >= int(job["max_attempts"]) and job["status"] != "processing":
            gates["retry_budget"] = {
                "passed": False,
                "reason": f"Retry budget exhausted ({job['attempt_count']}/{job['max_attempts']} attempts)",
            }
            with get_conn() as conn:
                conn.execute(
                    "UPDATE publish_jobs SET status = 'dead_letter', gate_report_json = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(gates), now_iso, job_id),
                )
            _update_slot_platform_columns(
                slot_id, platform, "dead_letter", error_msg=job.get("last_error") or "Max retries exhausted (3/3)", caption=caption
            )
            return {
                "posted": False,
                "platform": platform,
                "status": "dead_letter",
                "attempt_count": job["attempt_count"],
                "max_attempts": job["max_attempts"],
                "gates": gates,
                "message": f"{platform.title()} deployment exhausted all {job['max_attempts']} staggered retry attempts (dead_letter).",
            }

        next_retry_dt = _parse_iso(job.get("next_retry_at"))
        if job["status"] == "retry_scheduled" and next_retry_dt is not None and next_retry_dt > now and not force_retry:
            gates["retry_window"] = {
                "passed": False,
                "reason": f"Waiting for staggered retry window at {job['next_retry_at']}",
                "next_retry_at": job["next_retry_at"],
            }
            return {
                "posted": False,
                "platform": platform,
                "status": "retry_scheduled",
                "attempt_count": job["attempt_count"],
                "max_attempts": job["max_attempts"],
                "next_retry_at": job["next_retry_at"],
                "gates": gates,
                "message": f"Next {platform} retry #{job['attempt_count'] + 1}/{job['max_attempts']} scheduled for {job['next_retry_at']}.",
            }
        gates["retry_budget"] = {
            "passed": True,
            "attempt_next": int(job["attempt_count"]) + (0 if job["status"] == "processing" else 1),
            "max_attempts": int(job["max_attempts"]),
        }

        # ── GATE 1: Media & Codec Integrity Gate ───────────────────────────────
        media_chk = probe_reel_media_integrity(video_path)
        gates["media_integrity"] = media_chk
        if not media_chk["passed"]:
            err = "Media preflight gate blocked deploy: " + "; ".join(media_chk["issues"])
            with get_conn() as conn:
                conn.execute(
                    """
                    UPDATE publish_jobs
                    SET status = 'failed_permanent', last_error = ?, last_error_code = 'MEDIA_GATE_FAILED',
                        error_class = 'permanent', gate_report_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (err, json.dumps(gates), now_iso, job_id),
                )
            self._record_attempt(
                job_id, slot_id, candidate["id"], platform, int(job["attempt_count"]), mode,
                "failed_permanent", gates, err, error_class="permanent", error_code="MEDIA_GATE_FAILED",
                created_at=now_iso,
            )
            _update_slot_platform_columns(slot_id, platform, "failed_permanent", error_msg=err, caption=caption)
            return {"posted": False, "platform": platform, "status": "failed_permanent", "gates": gates, "error": err, "message": err}

        # ── GATE 2: Human Voice & Quality Gate ─────────────────────────────────
        v_score = candidate.get("voice_score")
        v_passed = candidate.get("voice_passed")
        voice_ok = True
        voice_reason = "Passed"
        if v_score is not None and (not bool(v_passed) or float(v_score) < 75.0):
            voice_ok = False
            voice_reason = f"Candidate failed Human Voice Quality Gate (score={v_score}, passed={bool(v_passed)})"
        gates["voice_quality"] = {"passed": voice_ok, "voice_score": v_score, "reason": voice_reason}
        if not voice_ok:
            with get_conn() as conn:
                conn.execute(
                    """
                    UPDATE publish_jobs
                    SET status = 'failed_permanent', last_error = ?, last_error_code = 'VOICE_GATE_FAILED',
                        error_class = 'permanent', gate_report_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (voice_reason, json.dumps(gates), now_iso, job_id),
                )
            self._record_attempt(
                job_id, slot_id, candidate["id"], platform, int(job["attempt_count"]), mode,
                "failed_permanent", gates, voice_reason, error_class="permanent", error_code="VOICE_GATE_FAILED",
                created_at=now_iso,
            )
            _update_slot_platform_columns(slot_id, platform, "failed_permanent", error_msg=voice_reason, caption=caption)
            return {
                "posted": False,
                "platform": platform,
                "status": "failed_permanent",
                "gates": gates,
                "error": voice_reason,
                "message": voice_reason,
            }

        # ── GATE 3: Account & Personal-Channel Safety Guardrail ────────────────
        try:
            account_check_fn()
            gates["account_guardrail"] = {"passed": True}
        except Exception as exc:
            err = str(exc)
            gates["account_guardrail"] = {"passed": False, "reason": err}
            with get_conn() as conn:
                conn.execute(
                    """
                    UPDATE publish_jobs
                    SET status = 'failed_permanent', last_error = ?, last_error_code = 'ACCOUNT_BLOCKED',
                        error_class = 'permanent', gate_report_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (err, json.dumps(gates), now_iso, job_id),
                )
            self._record_attempt(
                job_id, slot_id, candidate["id"], platform, int(job["attempt_count"]), mode,
                "failed_permanent", gates, err, error_class="permanent", error_code="ACCOUNT_BLOCKED",
                created_at=now_iso,
            )
            _update_slot_platform_columns(slot_id, platform, "failed_permanent", error_msg=err, caption=caption)
            return {"posted": False, "platform": platform, "status": "failed_permanent", "gates": gates, "error": err, "message": err}

        # ── GATE 4: Platform Quota & Pacing Gate (defers WITHOUT burning retry) ─
        quota_chk = self._check_platform_quota(platform, now, enforce_spacing=enforce_spacing and not force_retry)
        gates["platform_quota"] = quota_chk
        if not quota_chk["passed"]:
            defer_dt = (
                now + timedelta(seconds=int(quota_chk["defer_seconds"]))
                if "defer_seconds" in quota_chk
                else now + timedelta(minutes=int(quota_chk.get("defer_minutes", 30)))
            )
            defer_iso = _iso(defer_dt)
            with get_conn() as conn:
                conn.execute(
                    """
                    UPDATE publish_jobs
                    SET status = 'retry_scheduled', next_retry_at = ?, last_error = ?,
                        last_error_code = 'QUOTA_DEFERRED', error_class = 'transient',
                        gate_report_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (defer_iso, quota_chk["reason"], json.dumps(gates), now_iso, job_id),
                )
            self._record_attempt(
                job_id, slot_id, candidate["id"], platform, int(job["attempt_count"]), mode,
                "deferred", gates, quota_chk["reason"], error_class="transient",
                error_code="QUOTA_DEFERRED", scheduled_retry_at=defer_iso, created_at=now_iso,
            )
            _update_slot_platform_columns(
                slot_id, platform, "retry_scheduled", error_msg=f"Deferred until {defer_iso}: {quota_chk['reason']}", caption=caption
            )
            return {
                "posted": False,
                "platform": platform,
                "status": "retry_scheduled",
                "attempt_count": job["attempt_count"],
                "max_attempts": job["max_attempts"],
                "next_retry_at": defer_iso,
                "gates": gates,
                "message": f"{quota_chk['reason']} — automatically deferred to {defer_iso} (0 retry attempts burned).",
            }

        # ── GATE 5: Per-Platform Circuit Breaker Gate ──────────────────────────
        if not force_retry:
            cb_chk = self._check_circuit_breaker(platform, now)
            gates["circuit_breaker"] = cb_chk
            if not cb_chk["passed"]:
                defer_iso = _iso(now + timedelta(minutes=int(cb_chk.get("defer_minutes", 20))))
                with get_conn() as conn:
                    conn.execute(
                        """
                        UPDATE publish_jobs
                        SET status = 'retry_scheduled', next_retry_at = ?, last_error = ?,
                            last_error_code = 'CIRCUIT_BREAKER_OPEN', error_class = 'transient',
                            gate_report_json = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (defer_iso, cb_chk["reason"], json.dumps(gates), now_iso, job_id),
                    )
                self._record_attempt(
                    job_id, slot_id, candidate["id"], platform, int(job["attempt_count"]), mode,
                    "deferred", gates, cb_chk["reason"], error_class="transient",
                    error_code="CIRCUIT_BREAKER_OPEN", scheduled_retry_at=defer_iso, created_at=now_iso,
                )
                _update_slot_platform_columns(
                    slot_id, platform, "retry_scheduled", error_msg=f"Circuit breaker cooldown until {defer_iso}", caption=caption
                )
                return {
                    "posted": False,
                    "platform": platform,
                    "status": "retry_scheduled",
                    "attempt_count": job["attempt_count"],
                    "max_attempts": job["max_attempts"],
                    "next_retry_at": defer_iso,
                    "gates": gates,
                    "message": f"{cb_chk['reason']} — paused until {defer_iso} (0 retry attempts burned).",
                }
        else:
            gates["circuit_breaker"] = {"passed": True, "bypassed_manual": True}

        # ── IN-FLIGHT CONTAINER RECONCILIATION (zero duplicate re-uploads!) ────
        if job["status"] == "processing" and job.get("remote_container_id") and reconcile_fn is not None:
            try:
                rec = reconcile_fn(str(job["remote_container_id"]))
                r_st = rec.get("status", "processing")
                if r_st in {"published", "webhook_sent"}:
                    with get_conn() as conn:
                        conn.execute(
                            """
                            UPDATE publish_jobs
                            SET status = ?, remote_media_id = ?, remote_url = ?, next_retry_at = NULL,
                                last_error = NULL, last_error_code = NULL, error_class = NULL,
                                gate_report_json = ?, updated_at = ?
                            WHERE id = ?
                            """,
                            (r_st, rec.get("remote_media_id"), rec.get("remote_url", ""), json.dumps(gates), now_iso, job_id),
                        )
                    self._record_attempt(
                        job_id, slot_id, candidate["id"], platform, int(job["attempt_count"]), mode,
                        r_st, gates, rec.get("message", "Container reconciled and published"),
                        remote_container_id=job["remote_container_id"],
                        remote_media_id=rec.get("remote_media_id"),
                        remote_url=rec.get("remote_url", ""),
                        created_at=now_iso,
                    )
                    _update_slot_platform_columns(
                        slot_id, platform, r_st, remote_id=rec.get("remote_media_id"),
                        remote_url=rec.get("remote_url", ""), error_msg=None, caption=caption,
                    )
                    return {**rec, "platform": platform, "attempt_count": job["attempt_count"], "max_attempts": job["max_attempts"], "gates": gates}
                if r_st == "processing":
                    next_chk = _iso(now + timedelta(minutes=3))
                    with get_conn() as conn:
                        conn.execute(
                            "UPDATE publish_jobs SET next_retry_at = ?, gate_report_json = ?, updated_at = ? WHERE id = ?",
                            (next_chk, json.dumps(gates), now_iso, job_id),
                        )
                    return {
                        "posted": True,
                        "platform": platform,
                        "status": "processing",
                        "remote_container_id": job["remote_container_id"],
                        "next_retry_at": next_chk,
                        "attempt_count": job["attempt_count"],
                        "max_attempts": job["max_attempts"],
                        "gates": gates,
                        "message": f"{platform.title()} container {job['remote_container_id']} still processing on Meta; checking again at {next_chk}.",
                    }
                # Container errored on Meta's side -> clear stale container and fall through to a fresh retry attempt!
                with get_conn() as conn:
                    conn.execute(
                        "UPDATE publish_jobs SET remote_container_id = NULL, status = 'queued', updated_at = ? WHERE id = ?",
                        (now_iso, job_id),
                    )
                job["remote_container_id"] = None
            except PublishError as p_exc:
                if p_exc.error_class == "auth_required":
                    raise
                # Fall through to retry scheduling if container check errored
                job["remote_container_id"] = None

        # ── EXECUTE ATTEMPT #N OF MAX_ATTEMPTS (default 3) ─────────────────────
        attempt_num = int(job["attempt_count"]) + 1
        with get_conn() as conn:
            conn.execute(
                "UPDATE publish_jobs SET status = 'running', attempt_count = ?, gate_report_json = ?, updated_at = ? WHERE id = ?",
                (attempt_num, json.dumps(gates), now_iso, job_id),
            )
        _update_slot_platform_columns(slot_id, platform, "uploading", error_msg=None, caption=caption)

        try:
            res = deploy_fn(attempt_num, job.get("remote_container_id"))
            status = res.get("status", "published")
            remote_cid = res.get("remote_container_id")
            remote_mid = res.get("remote_media_id")
            remote_url = res.get("remote_url") or ""
            detail = res.get("message") or f"{platform.title()} attempt #{attempt_num} -> {status}"

            if status in {"published", "webhook_sent"}:
                with get_conn() as conn:
                    conn.execute(
                        """
                        UPDATE publish_jobs
                        SET status = ?, remote_container_id = COALESCE(?, remote_container_id),
                            remote_media_id = ?, remote_url = ?, next_retry_at = NULL,
                            last_error = NULL, last_error_code = NULL, error_class = NULL,
                            gate_report_json = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (status, remote_cid, remote_mid, remote_url, json.dumps(gates), now_iso, job_id),
                    )
                self._record_attempt(
                    job_id, slot_id, candidate["id"], platform, attempt_num, mode, status, gates, detail,
                    remote_container_id=remote_cid, remote_media_id=remote_mid, remote_url=remote_url,
                    created_at=now_iso,
                )
                _update_slot_platform_columns(
                    slot_id, platform, status, remote_id=remote_mid, remote_url=remote_url, error_msg=None, caption=caption
                )
                return {
                    **res,
                    "posted": True,
                    "platform": platform,
                    "status": status,
                    "attempt_count": attempt_num,
                    "max_attempts": max_attempts,
                    "gates": gates,
                }

            if status == "processing":
                next_chk = _iso(now + timedelta(minutes=3))
                with get_conn() as conn:
                    conn.execute(
                        """
                        UPDATE publish_jobs
                        SET status = 'processing', remote_container_id = COALESCE(?, remote_container_id),
                            remote_media_id = COALESCE(?, remote_media_id), next_retry_at = ?,
                            last_error = NULL, gate_report_json = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (remote_cid, remote_mid, next_chk, json.dumps(gates), now_iso, job_id),
                    )
                self._record_attempt(
                    job_id, slot_id, candidate["id"], platform, attempt_num, mode, "processing", gates, detail,
                    remote_container_id=remote_cid, remote_media_id=remote_mid, scheduled_retry_at=next_chk,
                    created_at=now_iso,
                )
                _update_slot_platform_columns(
                    slot_id, platform, "processing", remote_id=remote_mid or remote_cid, error_msg=None, caption=caption
                )
                return {
                    **res,
                    "posted": True,
                    "platform": platform,
                    "status": "processing",
                    "attempt_count": attempt_num,
                    "max_attempts": max_attempts,
                    "next_retry_at": next_chk,
                    "gates": gates,
                }

            # Returned status == 'staged' (e.g. credentials not configured yet)
            if status == "staged":
                with get_conn() as conn:
                    conn.execute(
                        """
                        UPDATE publish_jobs
                        SET status = 'staged', attempt_count = ?, last_error = ?,
                            gate_report_json = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (max(0, attempt_num - 1), detail, json.dumps(gates), now_iso, job_id),
                    )
                _update_slot_platform_columns(slot_id, platform, "staged", error_msg=None, caption=caption)
                return {
                    **res,
                    "posted": False,
                    "platform": platform,
                    "status": "staged",
                    "attempt_count": max(0, attempt_num - 1),
                    "max_attempts": max_attempts,
                    "gates": gates,
                }

            # Otherwise treat explicit failed return dict as PublishError
            raise PublishError(
                res.get("error") or detail,
                error_code=str(res.get("error_code") or ""),
                http_status=res.get("http_status"),
                error_class=res.get("error_class"),
                remote_container_id=remote_cid,
            )

        except Exception as exc:
            if isinstance(exc, PublishError):
                err_msg = str(exc)
                err_class = exc.error_class
                err_code = exc.error_code
                remote_cid = exc.remote_container_id
            else:
                err_msg = str(exc)
                err_class, err_code, _ = classify_publish_error(err_msg)
                remote_cid = None

            scheduled_retry_iso: Optional[str] = None
            if err_class == "auth_required":
                final_status = "auth_required"
                msg = f"{platform.title()} auth expired/missing ({err_code}): {err_msg}"
            elif err_class == "permanent":
                final_status = "failed_permanent"
                msg = f"{platform.title()} non-retryable error ({err_code}): {err_msg}"
            elif attempt_num < max_attempts:
                retry_dt = compute_next_retry_time(
                    attempt_number=attempt_num,
                    slot_id=slot_id,
                    platform=platform,
                    now_dt=now,
                    delays_minutes=policy["retry_delays_minutes"],
                    jitter_enabled=jitter_enabled,
                )
                scheduled_retry_iso = _iso(retry_dt)
                final_status = "retry_scheduled"
                delay_min = round((retry_dt - now).total_seconds() / 60.0, 1)
                msg = (
                    f"{platform.title()} attempt {attempt_num}/{max_attempts} failed transiently ({err_code}). "
                    f"Auto-retry #{attempt_num + 1}/{max_attempts} scheduled in ~{delay_min}m ({scheduled_retry_iso})."
                )
            else:
                final_status = "dead_letter"
                msg = (
                    f"{platform.title()} FAILED all {attempt_num}/{max_attempts} staggered attempts ({err_code}). "
                    f"Moved to dead_letter queue: {err_msg}"
                )

            with get_conn() as conn:
                conn.execute(
                    """
                    UPDATE publish_jobs
                    SET status = ?, next_retry_at = ?, last_error = ?, last_error_code = ?,
                        error_class = ?, remote_container_id = COALESCE(?, remote_container_id),
                        gate_report_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (final_status, scheduled_retry_iso, err_msg, err_code, err_class, remote_cid, json.dumps(gates), now_iso, job_id),
                )
            self._record_attempt(
                job_id, slot_id, candidate["id"], platform, attempt_num, mode, final_status, gates,
                msg, error_class=err_class, error_code=err_code, remote_container_id=remote_cid,
                scheduled_retry_at=scheduled_retry_iso, created_at=now_iso,
            )
            _update_slot_platform_columns(
                slot_id, platform, final_status, error_msg=msg, caption=caption
            )
            return {
                "posted": False,
                "platform": platform,
                "status": final_status,
                "attempt_count": attempt_num,
                "max_attempts": max_attempts,
                "next_retry_at": scheduled_retry_iso,
                "error_class": err_class,
                "error_code": err_code,
                "error": err_msg,
                "gates": gates,
                "message": msg,
            }

    def list_due_jobs(self, platforms: Tuple[str, ...] = ("instagram", "facebook"), max_jobs: int = 8, now_dt: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """Fetch all retry_scheduled or processing jobs whose staggered retry timestamp is now due!"""
        init_db()
        now_iso = _iso(now_dt or datetime.now(timezone.utc))
        placeholders = ",".join("?" for _ in platforms)
        with get_conn() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM publish_jobs
                WHERE platform IN ({placeholders})
                  AND (
                    (status = 'retry_scheduled' AND attempt_count < max_attempts AND (next_retry_at IS NULL OR next_retry_at <= ?))
                    OR (status = 'processing' AND (next_retry_at IS NULL OR next_retry_at <= ?))
                  )
                ORDER BY COALESCE(next_retry_at, created_at) ASC
                LIMIT ?
                """,
                (*platforms, now_iso, now_iso, max_jobs),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_queue_snapshot(self, limit: int = 25) -> Dict[str, Any]:
        """Dashboard observability snapshot of active retry jobs, dead-letters, circuit breaker & attempt history."""
        init_db()
        now = datetime.now(timezone.utc)
        with get_conn() as conn:
            jobs = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM publish_jobs ORDER BY updated_at DESC LIMIT ?", (limit,)
                ).fetchall()
            ]
            logs = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM publish_attempt_log ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            ]
            counts_rows = conn.execute(
                "SELECT platform, status, COUNT(*) AS cnt FROM publish_jobs GROUP BY platform, status"
            ).fetchall()

        summary: Dict[str, Dict[str, int]] = {"instagram": {}, "facebook": {}}
        for r in counts_rows:
            summary.setdefault(r["platform"], {})[r["status"]] = int(r["cnt"])

        return {
            "policy": get_retry_policy(),
            "summary": summary,
            "circuit_breakers": {
                "instagram": self._check_circuit_breaker("instagram", now),
                "facebook": self._check_circuit_breaker("facebook", now),
            },
            "quotas": {
                "instagram": self._check_platform_quota("instagram", now, enforce_spacing=False),
                "facebook": self._check_platform_quota("facebook", now, enforce_spacing=False),
            },
            "jobs": jobs,
            "recent_attempts": logs,
        }


PUBLISH_ENGINE = PublishControlEngine()
