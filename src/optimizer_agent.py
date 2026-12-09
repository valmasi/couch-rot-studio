"""Self-Improving Comedy, SEO, and Viral Growth Agent (Thompson Sampling + Evolutionary Prompt DNA)."""

from __future__ import annotations

import json
import random
from typing import Any, Dict, List

from .db import get_active_genome, get_conn, init_db, utc_now
from .llm_router import ROUTER
from .youtube_client import YOUTUBE


def compute_viral_fitness(metrics: Dict[str, Any]) -> float:
    """Calculate a 0-100 Viral Fitness Score tailored specifically for YouTube Shorts (18-25 audience)."""
    views = max(1, int(metrics.get("views", 0)))
    viewed_vs_swiped = float(metrics.get("viewed_vs_swiped", 0.65))  # 0.0 to 1.0 (elite > 0.78)
    avg_view_pct = float(metrics.get("avg_view_pct", 85.0))          # % watched (elite > 110% loops!)
    likes = int(metrics.get("likes", 0))
    comments = int(metrics.get("comments", 0))
    shares = int(metrics.get("shares", 0))
    subs = int(metrics.get("subs_gained", 0))
    search_imp = int(metrics.get("search_impressions", 0))

    # 1. Scroll-stopper hook score (0-30)
    hook_pts = min(30.0, max(0.0, (viewed_vs_swiped - 0.40) / 0.45) * 30.0)
    # 2. Retention & loop rewatch score (0-30)
    ret_pts = min(30.0, max(0.0, (avg_view_pct - 45.0) / 85.0) * 30.0)
    # 3. Engagement & share velocity (0-25)
    eng_ratio = (likes + 4.0 * comments + 6.0 * shares) / views
    eng_pts = min(25.0, (eng_ratio / 0.14) * 25.0)
    # 4. SEO search + subscriber growth (0-15)
    seo_ratio = (search_imp / max(1, views)) * 0.5 + (subs / max(1, views)) * 25.0
    seo_pts = min(15.0, seo_ratio * 15.0)

    return round(min(100.0, hook_pts + ret_pts + eng_pts + seo_pts), 2)


def _update_bandit_arm(dimension: str, arm_key: str, fitness: float, views: int, retention: float) -> None:
    reward = max(0.0, min(1.0, fitness / 100.0))
    with get_conn() as conn:
        row = conn.execute(
            "SELECT pulls, total_reward, alpha, beta, avg_views, avg_retention "
            "FROM bandit_arms WHERE dimension = ? AND arm_key = ?",
            (dimension, arm_key),
        ).fetchone()
        if not row:
            return
        pulls = int(row["pulls"]) + 1
        total_reward = float(row["total_reward"]) + reward
        alpha = float(row["alpha"]) + reward * 2.0
        beta = float(row["beta"]) + (1.0 - reward) * 2.0
        avg_views = ((float(row["avg_views"]) * (pulls - 1)) + views) / pulls
        avg_ret = ((float(row["avg_retention"]) * (pulls - 1)) + retention) / pulls
        conn.execute(
            """
            UPDATE bandit_arms
            SET pulls = ?, total_reward = ?, alpha = ?, beta = ?,
                avg_views = ?, avg_retention = ?, updated_at = ?
            WHERE dimension = ? AND arm_key = ?
            """,
            (pulls, total_reward, alpha, beta, avg_views, avg_ret, utc_now(), dimension, arm_key),
        )


def record_analytics_and_learn(
    slot_id: int,
    candidate_id: int,
    metrics: Dict[str, Any],
    source: str = "manual",
) -> Dict[str, Any]:
    """Store Short performance metrics and immediately update the Thompson Sampling bandit arms."""
    init_db()
    fitness = compute_viral_fitness(metrics)
    now = utc_now()

    with get_conn() as conn:
        cand = conn.execute("SELECT * FROM candidates WHERE id = ?", (candidate_id,)).fetchone()
        if not cand:
            raise ValueError(f"Candidate {candidate_id} not found")

        conn.execute(
            """
            INSERT INTO analytics (
                slot_id, candidate_id, source, views, viewed_vs_swiped, avg_view_duration,
                avg_view_pct, likes, comments, shares, subs_gained, search_impressions,
                fitness_score, recorded_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                slot_id,
                candidate_id,
                source,
                int(metrics.get("views", 0)),
                float(metrics.get("viewed_vs_swiped", 0.65)),
                float(metrics.get("avg_view_duration", 28.0)),
                float(metrics.get("avg_view_pct", 92.0)),
                int(metrics.get("likes", 0)),
                int(metrics.get("comments", 0)),
                int(metrics.get("shares", 0)),
                int(metrics.get("subs_gained", 0)),
                int(metrics.get("search_impressions", 0)),
                fitness,
                now,
            ),
        )

    views = int(metrics.get("views", 0))
    ret = float(metrics.get("avg_view_pct", 92.0))
    _update_bandit_arm("genre", cand["genre"], fitness, views, ret)
    _update_bandit_arm("flavor", cand["flavor"], fitness, views, ret)
    _update_bandit_arm("hook_style", cand["hook_style"], fitness, views, ret)
    _update_bandit_arm("lead_character", cand["lead_character"], fitness, views, ret)
    if cand["episode_type"] == "band_gig" and cand["gig_style"]:
        _update_bandit_arm("gig_style", cand["gig_style"], fitness, views, ret)

    return {"candidate_id": candidate_id, "fitness_score": fitness, "source": source}


def sync_live_youtube_analytics() -> Dict[str, Any]:
    """Sync live YouTube Analytics for all published Shorts and feed rewards into the optimizer."""
    init_db()
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, winner_candidate_id, youtube_video_id FROM slots "
            "WHERE youtube_video_id IS NOT NULL AND winner_candidate_id IS NOT NULL"
        ).fetchall()
    if not rows:
        return {"synced": 0, "message": "No live YouTube video IDs yet."}

    vid_map = {r["youtube_video_id"]: (r["id"], r["winner_candidate_id"]) for r in rows}
    fetched = YOUTUBE.fetch_video_metrics(list(vid_map.keys()))
    synced = 0
    for vid, m in fetched.items():
        slot_id, cand_id = vid_map[vid]
        record_analytics_and_learn(slot_id, cand_id, m, source="youtube_live")
        synced += 1
    return {"synced": synced}


def simulate_audience_feedback_for_staged() -> List[Dict[str, Any]]:
    """Run realistic 18-25 Shorts audience benchmark simulation on unmeasured winners to test evolution."""
    init_db()
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT s.id AS slot_id, c.id AS candidate_id, c.total_score, c.duration_sec
            FROM slots s
            JOIN candidates c ON s.winner_candidate_id = c.id
            LEFT JOIN analytics a ON a.candidate_id = c.id
            WHERE a.id IS NULL
            """
        ).fetchall()

    results = []
    for r in rows:
        base_q = max(0.45, min(0.98, float(r["total_score"]) / 100.0))
        dur = float(r["duration_sec"] or 32.0)
        viewed_vs_swiped = round(min(0.92, max(0.48, base_q * 0.88 + random.uniform(-0.08, 0.09))), 3)
        avg_pct = round(min(142.0, max(58.0, base_q * 118.0 + random.uniform(-14.0, 18.0))), 1)
        views = int((base_q ** 3) * random.randint(2400, 38000))
        likes = int(views * random.uniform(0.05, 0.11) * base_q)
        comments = int(views * random.uniform(0.004, 0.015) * base_q)
        shares = int(views * random.uniform(0.006, 0.022) * base_q)
        subs = int(views * random.uniform(0.002, 0.008) * base_q)
        search_imp = int(views * random.uniform(0.10, 0.32))

        res = record_analytics_and_learn(
            r["slot_id"],
            r["candidate_id"],
            {
                "views": views,
                "viewed_vs_swiped": viewed_vs_swiped,
                "avg_view_duration": round(dur * (avg_pct / 100.0), 1),
                "avg_view_pct": avg_pct,
                "likes": likes,
                "comments": comments,
                "shares": shares,
                "subs_gained": subs,
                "search_impressions": search_imp,
            },
            source="simulated",
        )
        results.append(res)
    return results


def run_evolution_cycle() -> Dict[str, Any]:
    """Self-Improving Agent Brain: analyze winners vs flops and evolve Prompt DNA + SEO keywords."""
    init_db()
    genome = get_active_genome()

    with get_conn() as conn:
        perf_rows = conn.execute(
            """
            SELECT c.title, c.genre, c.flavor, c.hook_style, c.lead_character, c.seo_json,
                   a.views, a.viewed_vs_swiped, a.avg_view_pct, a.likes, a.comments, a.shares, a.fitness_score
            FROM analytics a
            JOIN candidates c ON a.candidate_id = c.id
            ORDER BY a.fitness_score DESC
            """
        ).fetchall()
        arm_rows = conn.execute(
            "SELECT dimension, arm_key, pulls, alpha, beta, avg_views, avg_retention "
            "FROM bandit_arms WHERE pulls > 0 ORDER BY (alpha / (alpha + beta)) DESC"
        ).fetchall()

    if not perf_rows:
        return {
            "evolved": False,
            "generation": genome["generation"],
            "message": "No analytics data yet — generate & measure at least 1 Short first.",
        }

    avg_fitness = round(sum(float(r["fitness_score"]) for r in perf_rows) / len(perf_rows), 2)
    top_winners = [dict(r) for r in perf_rows[:3]]
    bottom_flops = [dict(r) for r in perf_rows[-3:]] if len(perf_rows) >= 4 else []

    # Try LLM evolutionary reflection first
    sys_prompt = """You are the Autonomous Growth & Comedy Optimizer Agent for the YouTube Shorts channel "COUCH ROT" (ages 18-25 dark humor animation).
Given the current Prompt DNA rules, top performing Shorts, underperforming Shorts, and Bandit arm performance, evolve the next generation of comedy writing rules and SEO keyword pool to maximize:
1. Scroll-stop rate (Viewed vs Swiped Away > 80%)
2. Loop completion (> 110% avg view percentage)
3. Share & comment velocity
4. YouTube Shorts Search SEO discoverability

Keep exactly 6 razor-sharp, concrete, actionable rules (no vague fluff) and 10 high-intent SEO keywords.
Return ONLY valid JSON:
{
  "rules": ["rule 1", "rule 2", "rule 3", "rule 4", "rule 5", "rule 6"],
  "seo_keywords": ["kw1", "kw2", "..."],
  "changelog": "Concise 1-2 sentence summary of what changed and why based on the data."
}"""

    user_prompt = json.dumps(
        {
            "current_generation": genome["generation"],
            "current_rules": genome["rules"],
            "current_seo_keywords": genome["seo_keywords"],
            "avg_fitness": avg_fitness,
            "top_winners": top_winners,
            "bottom_flops": bottom_flops,
            "bandit_leaders": [dict(a) for a in arm_rows[:10]],
        },
        indent=2,
    )

    evolved_json, backend = ROUTER.generate_json(
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        operation="evolve_prompt_dna",
        temperature=0.5,
    )

    if isinstance(evolved_json, dict) and evolved_json.get("rules"):
        new_rules = [str(x).strip() for x in evolved_json["rules"][:7] if str(x).strip()]
        new_kws = [str(x).strip() for x in evolved_json.get("seo_keywords", genome["seo_keywords"])[:12]]
        changelog = str(evolved_json.get("changelog") or f"Evolved via {backend} reflection.")
    else:
        # Deterministic data-driven evolution when offline
        best_genre = next((a["arm_key"] for a in arm_rows if a["dimension"] == "genre"), "dark_science")
        best_flavor = next((a["arm_key"] for a in arm_rows if a["dimension"] == "flavor"), "smart_unhinged")
        best_lead = next((a["arm_key"] for a in arm_rows if a["dimension"] == "lead_character"), "ZOE")
        new_rules = list(genome["rules"][:5]) + [
            f"Data-driven boost (Gen {genome['generation'] + 1}): Lean into {best_genre.replace('_', ' ')} "
            f"with {best_flavor.replace('_', ' ')} pacing and let {best_lead} land the sharpest pivot line."
        ]
        # Harvest tags from top winner into SEO pool
        extra_tags = []
        for w in top_winners:
            try:
                extra_tags.extend(json.loads(w["seo_json"]).get("tags", []))
            except Exception:
                pass
        merged_kws = list(dict.fromkeys(extra_tags + genome["seo_keywords"]))[:12]
        new_kws = merged_kws
        changelog = (
            f"Statistical evolution (avg fitness {avg_fitness}/100): boosted winning arm '{best_genre}' "
            f"+ '{best_flavor}' flavor + lead '{best_lead}', refreshed top SEO keywords."
        )

    next_gen = int(genome["generation"]) + 1
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO genome_generations (generation, rules_json, seo_keywords_json, changelog, avg_fitness, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (next_gen, json.dumps(new_rules), json.dumps(new_kws), changelog, avg_fitness, utc_now()),
        )

    return {
        "evolved": True,
        "generation": next_gen,
        "avg_fitness": avg_fitness,
        "rules": new_rules,
        "seo_keywords": new_kws,
        "changelog": changelog,
        "backend": backend,
    }


def get_optimizer_snapshot() -> Dict[str, Any]:
    """Return full state of the self-improving agent for the dashboard."""
    init_db()
    with get_conn() as conn:
        arms = [
            dict(r)
            for r in conn.execute(
                "SELECT dimension, arm_key, pulls, total_reward, alpha, beta, avg_views, avg_retention "
                "FROM bandit_arms ORDER BY dimension, (alpha / (alpha + beta)) DESC"
            ).fetchall()
        ]
        gens = [
            {
                "generation": r["generation"],
                "rules": json.loads(r["rules_json"]),
                "seo_keywords": json.loads(r["seo_keywords_json"]),
                "changelog": r["changelog"],
                "avg_fitness": r["avg_fitness"],
                "created_at": r["created_at"],
            }
            for r in conn.execute(
                "SELECT * FROM genome_generations ORDER BY generation DESC LIMIT 8"
            ).fetchall()
        ]
        agg = conn.execute(
            """
            SELECT COUNT(*) AS measured, COALESCE(SUM(views), 0) AS total_views,
                   COALESCE(AVG(avg_view_pct), 0) AS avg_ret,
                   COALESCE(AVG(viewed_vs_swiped), 0) AS avg_hook,
                   COALESCE(AVG(fitness_score), 0) AS avg_fitness
            FROM analytics
            """
        ).fetchone()

    grouped_arms: Dict[str, List[Dict[str, Any]]] = {}
    for a in arms:
        win_prob = round(float(a["alpha"]) / max(1.0, float(a["alpha"]) + float(a["beta"])) * 100.0, 1)
        a["expected_score"] = win_prob
        grouped_arms.setdefault(a["dimension"], []).append(a)

    return {
        "active_genome": gens[0] if gens else get_active_genome(),
        "history": gens,
        "bandit_arms": grouped_arms,
        "summary": {
            "measured_shorts": int(agg["measured"]),
            "total_views": int(agg["total_views"]),
            "avg_retention_pct": round(float(agg["avg_ret"]), 1),
            "avg_hook_rate_pct": round(float(agg["avg_hook"]) * 100.0, 1),
            "avg_fitness": round(float(agg["avg_fitness"]), 1),
        },
    }
