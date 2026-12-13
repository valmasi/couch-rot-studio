"""SQLite database layer for Couch Rot Studio: slots, 3-candidate tournaments, analytics, bandits, and prompt DNA."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

from .config import COMEDY_FLAVORS, CAST, DATA_DIR, DB_PATH, GENRES, HOOK_STYLES


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


DEFAULT_GENOME_RULES = [
    "Drop straight into the middle of an unhinged 3 AM thought within 1.0 second — ZERO intros, ZERO 'hey guys'.",
    "Vary human line lengths naturally: pair 11-16 word crazy setups with razor-sharp 2-5 word deadpan reaction daggers ('Say that again.', 'Who hurt you?', 'Hold on, let him cook.').",
    "Break robotic A-B-C turn-taking: use 2-on-1 friend dogpiles, 'Yes-And into Hell' escalations, and sudden mid-argument betrayals.",
    "Never default to lazy 'my bank account is negative / rent is high / iced matcha' endings — pull bizarre, hyper-specific imagery straight from the topic.",
    "Choreograph 1-2 motivated physical `action` cues (`slam_couch`, `throw_at_milo`, `glasses_push`, `facepalm`, `guitar_drop`) right on peak emotional turns.",
    "Keep dark humor effortless, cool, and monetizable: punch UP at hubris, weird science, history, tech absurdity, and each other — never slurs or tragedy victims.",
]


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS slots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                slot_key TEXT UNIQUE NOT NULL,
                scheduled_for TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                trend_topic TEXT,
                winner_candidate_id INTEGER,
                youtube_video_id TEXT,
                youtube_url TEXT,
                tiktok_publish_id TEXT,
                tiktok_status TEXT DEFAULT 'pending',
                tiktok_url TEXT,
                tiktok_error TEXT,
                tiktok_caption TEXT,
                instagram_media_id TEXT,
                instagram_status TEXT DEFAULT 'pending',
                instagram_url TEXT,
                instagram_error TEXT,
                instagram_caption TEXT,
                facebook_video_id TEXT,
                facebook_status TEXT DEFAULT 'pending',
                facebook_url TEXT,
                facebook_error TEXT,
                facebook_caption TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS publish_jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                slot_id INTEGER NOT NULL,
                candidate_id INTEGER NOT NULL,
                platform TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                attempt_count INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 3,
                next_retry_at TEXT,
                remote_container_id TEXT,
                remote_media_id TEXT,
                remote_url TEXT,
                last_error TEXT,
                last_error_code TEXT,
                error_class TEXT,
                gate_report_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(slot_id, platform),
                FOREIGN KEY (slot_id) REFERENCES slots(id) ON DELETE CASCADE,
                FOREIGN KEY (candidate_id) REFERENCES candidates(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS publish_attempt_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id INTEGER NOT NULL,
                slot_id INTEGER NOT NULL,
                candidate_id INTEGER NOT NULL,
                platform TEXT NOT NULL,
                attempt_number INTEGER NOT NULL,
                mode TEXT NOT NULL,
                status TEXT NOT NULL,
                error_class TEXT,
                error_code TEXT,
                remote_container_id TEXT,
                remote_media_id TEXT,
                remote_url TEXT,
                gate_checks_json TEXT,
                detail TEXT,
                scheduled_retry_at TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (job_id) REFERENCES publish_jobs(id) ON DELETE CASCADE,
                FOREIGN KEY (slot_id) REFERENCES slots(id) ON DELETE CASCADE,
                FOREIGN KEY (candidate_id) REFERENCES candidates(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS tiktok_post_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                slot_id INTEGER NOT NULL,
                candidate_id INTEGER NOT NULL,
                mode TEXT NOT NULL,
                status TEXT NOT NULL,
                publish_id TEXT,
                tiktok_url TEXT,
                detail TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (slot_id) REFERENCES slots(id) ON DELETE CASCADE,
                FOREIGN KEY (candidate_id) REFERENCES candidates(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS candidates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                slot_id INTEGER NOT NULL,
                candidate_index INTEGER NOT NULL,
                title TEXT NOT NULL,
                genre TEXT NOT NULL,
                flavor TEXT NOT NULL,
                hook_style TEXT NOT NULL,
                lead_character TEXT NOT NULL,
                topic TEXT NOT NULL,
                script_json TEXT NOT NULL,
                seo_json TEXT NOT NULL,
                scores_json TEXT NOT NULL,
                total_score REAL NOT NULL DEFAULT 0.0,
                judge_roast TEXT NOT NULL DEFAULT '',
                is_winner INTEGER NOT NULL DEFAULT 0,
                video_path TEXT,
                audio_path TEXT,
                thumbnail_path TEXT,
                duration_sec REAL,
                llm_backend TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (slot_id) REFERENCES slots(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS analytics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                slot_id INTEGER NOT NULL,
                candidate_id INTEGER NOT NULL,
                source TEXT NOT NULL DEFAULT 'simulated',
                views INTEGER NOT NULL DEFAULT 0,
                viewed_vs_swiped REAL NOT NULL DEFAULT 0.0,
                avg_view_duration REAL NOT NULL DEFAULT 0.0,
                avg_view_pct REAL NOT NULL DEFAULT 0.0,
                likes INTEGER NOT NULL DEFAULT 0,
                comments INTEGER NOT NULL DEFAULT 0,
                shares INTEGER NOT NULL DEFAULT 0,
                subs_gained INTEGER NOT NULL DEFAULT 0,
                search_impressions INTEGER NOT NULL DEFAULT 0,
                fitness_score REAL NOT NULL DEFAULT 0.0,
                recorded_at TEXT NOT NULL,
                FOREIGN KEY (slot_id) REFERENCES slots(id) ON DELETE CASCADE,
                FOREIGN KEY (candidate_id) REFERENCES candidates(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS bandit_arms (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dimension TEXT NOT NULL,
                arm_key TEXT NOT NULL,
                pulls INTEGER NOT NULL DEFAULT 0,
                total_reward REAL NOT NULL DEFAULT 0.0,
                alpha REAL NOT NULL DEFAULT 2.0,
                beta REAL NOT NULL DEFAULT 2.0,
                avg_views REAL NOT NULL DEFAULT 0.0,
                avg_retention REAL NOT NULL DEFAULT 0.0,
                updated_at TEXT NOT NULL,
                UNIQUE(dimension, arm_key)
            );

            CREATE TABLE IF NOT EXISTS genome_generations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                generation INTEGER UNIQUE NOT NULL,
                rules_json TEXT NOT NULL,
                seo_keywords_json TEXT NOT NULL,
                changelog TEXT NOT NULL,
                avg_fitness REAL NOT NULL DEFAULT 0.0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS cost_ledger (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                operation TEXT NOT NULL,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                estimated_usd REAL NOT NULL DEFAULT 0.0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS runtime_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )

        # Safe schema migration for existing DBs adding TikTok columns
        existing_slot_cols = {
            r["name"] for r in conn.execute("PRAGMA table_info(slots)").fetchall()
        }
        for col_name, col_def in [
            ("tiktok_publish_id", "TEXT"),
            ("tiktok_status", "TEXT DEFAULT 'pending'"),
            ("tiktok_url", "TEXT"),
            ("tiktok_error", "TEXT"),
            ("tiktok_caption", "TEXT"),
            ("instagram_media_id", "TEXT"),
            ("instagram_status", "TEXT DEFAULT 'pending'"),
            ("instagram_url", "TEXT"),
            ("instagram_error", "TEXT"),
            ("instagram_caption", "TEXT"),
            ("facebook_video_id", "TEXT"),
            ("facebook_status", "TEXT DEFAULT 'pending'"),
            ("facebook_url", "TEXT"),
            ("facebook_error", "TEXT"),
            ("facebook_caption", "TEXT"),
            ("episode_type", "TEXT DEFAULT 'couch'"),
            ("gig_style", "TEXT"),
        ]:
            if col_name not in existing_slot_cols:
                conn.execute(f"ALTER TABLE slots ADD COLUMN {col_name} {col_def}")

        existing_cand_cols = {
            r["name"] for r in conn.execute("PRAGMA table_info(candidates)").fetchall()
        }
        for col_name, col_def in [
            ("episode_type", "TEXT DEFAULT 'couch'"),
            ("gig_style", "TEXT"),
            ("voice_score", "REAL"),
            ("voice_passed", "INTEGER DEFAULT 0"),
            ("voice_report_json", "TEXT"),
        ]:
            if col_name not in existing_cand_cols:
                conn.execute(f"ALTER TABLE candidates ADD COLUMN {col_name} {col_def}")

        # Seed bandit arms if missing
        now = utc_now()
        arm_seed = (
            [("genre", k) for k in GENRES]
            + [("flavor", k) for k in COMEDY_FLAVORS]
            + [("hook_style", k) for k in HOOK_STYLES]
            + [("lead_character", k) for k in CAST]
            + [("gig_style", k) for k in ("punk_garage", "synth_club", "rooftop_cypher")]
        )
        for dim, key in arm_seed:
            conn.execute(
                """
                INSERT OR IGNORE INTO bandit_arms (dimension, arm_key, updated_at)
                VALUES (?, ?, ?)
                """,
                (dim, key, now),
            )

        # Seed initial Prompt DNA generation 1
        row = conn.execute("SELECT COUNT(*) AS c FROM genome_generations").fetchone()
        if row["c"] == 0:
            conn.execute(
                """
                INSERT INTO genome_generations (generation, rules_json, seo_keywords_json, changelog, avg_fitness, created_at)
                VALUES (1, ?, ?, ?, 0.0, ?)
                """,
                (
                    json.dumps(DEFAULT_GENOME_RULES),
                    json.dumps([
                        "dark humor",
                        "dark comedy shorts",
                        "3am conversations",
                        "unhinged friends",
                        "funny animation",
                        "dark science facts",
                        "roast comedy",
                        "adult animation",
                        "couch rot",
                        "morbid hypotheticals",
                    ]),
                    "Generation 1 baseline DNA initialized for Couch Rot trio (Jax, Milo, Zoe).",
                    now,
                ),
            )


def get_active_genome() -> Dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM genome_generations ORDER BY generation DESC LIMIT 1"
        ).fetchone()
        if not row:
            init_db()
            row = conn.execute(
                "SELECT * FROM genome_generations ORDER BY generation DESC LIMIT 1"
            ).fetchone()
        return {
            "generation": row["generation"],
            "rules": json.loads(row["rules_json"]),
            "seo_keywords": json.loads(row["seo_keywords_json"]),
            "changelog": row["changelog"],
            "avg_fitness": row["avg_fitness"],
            "created_at": row["created_at"],
        }


def log_cost(
    provider: str,
    model: str,
    operation: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    estimated_usd: float = 0.0,
) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO cost_ledger (provider, model, operation, input_tokens, output_tokens, estimated_usd, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (provider, model, operation, input_tokens, output_tokens, estimated_usd, utc_now()),
        )


def get_cost_summary() -> Dict[str, Any]:
    with get_conn() as conn:
        total = conn.execute(
            "SELECT COALESCE(SUM(estimated_usd), 0.0) AS usd, COUNT(*) AS calls, "
            "COALESCE(SUM(input_tokens + output_tokens), 0) AS tokens FROM cost_ledger"
        ).fetchone()
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        today = conn.execute(
            "SELECT COALESCE(SUM(estimated_usd), 0.0) AS usd, COUNT(*) AS calls "
            "FROM cost_ledger WHERE created_at LIKE ?",
            (f"{today_prefix}%",),
        ).fetchone()
        by_provider = conn.execute(
            "SELECT provider, COUNT(*) AS calls, COALESCE(SUM(estimated_usd), 0.0) AS usd "
            "FROM cost_ledger GROUP BY provider ORDER BY calls DESC"
        ).fetchall()
        return {
            "total_usd": round(float(total["usd"]), 5),
            "today_usd": round(float(today["usd"]), 5),
            "projected_monthly_usd": round(float(today["usd"]) * 30.0, 3),
            "total_calls": int(total["calls"]),
            "total_tokens": int(total["tokens"]),
            "by_provider": [dict(r) for r in by_provider],
        }


def get_runtime_setting(key: str, default: Optional[str] = None) -> Optional[str]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT value FROM runtime_settings WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else default


def set_runtime_setting(key: str, value: str) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO runtime_settings (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (key, value, utc_now()),
        )
