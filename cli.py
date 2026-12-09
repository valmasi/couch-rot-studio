"""CLI entrypoint for COUCH ROT Studio."""

from __future__ import annotations

import argparse
import json

from src.dashboard import run_dashboard
from src.db import init_db
from src.optimizer_agent import run_evolution_cycle, simulate_audience_feedback_for_staged, sync_live_youtube_analytics
from src.pipeline import publish_slot_to_tiktok, run_slot_pipeline
from src.scheduler import main as run_scheduler
from src.sprite_prep import prepare_all_sprites
from src.tiktok_client import TIKTOK
from src.youtube_client import YOUTUBE


def main() -> None:
    parser = argparse.ArgumentParser(description="COUCH ROT — Autonomous Dark-Comedy YouTube Shorts Studio")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("dashboard", help="Launch the Local Review & Analytics Command Center (http://127.0.0.1:8787)")
    sub.add_parser("schedule", help="Start the 3-videos-per-day (2 Couch + 1 Rotating Band Gig) autonomous daemon")
    sub.add_parser("prep-sprites", help="Rebuild transparent 2D cast sprites from assets/raw/")
    sub.add_parser("auth-youtube", help="Run one-time YouTube OAuth2 sign-in flow")
    sub.add_parser("auth-tiktok", help="Run one-time TikTok OAuth2 sign-in flow (enables hands-free posting)")

    tt_p = sub.add_parser("post-tiktok", help="Post a slot's rendered winning Short to TikTok immediately")
    tt_p.add_argument("--slot", type=int, required=True, help="Slot ID to post")

    gen_p = sub.add_parser("generate", help="Run a 3-candidate comedy tournament, render winner, and auto-post to TikTok")
    gen_p.add_argument("--topic", type=str, default=None, help="Optional custom topic or headline")
    gen_p.add_argument("--band-gig", action="store_true", help="Generate a Musical Band Gig Roast Song episode")
    gen_p.add_argument("--gig-style", type=str, default=None, choices=["punk_garage", "synth_club", "rooftop_cypher"], help="Concert stage & music style")
    gen_p.add_argument("--no-render", action="store_true", help="Only generate & judge scripts without rendering MP4")
    gen_p.add_argument("--no-tiktok", action="store_true", help="Skip automatic TikTok posting for this run")

    evo_p = sub.add_parser("evolve", help="Run the Self-Improving Growth, Topic & SEO Agent cycle")
    evo_p.add_argument("--simulate", action="store_true", help="Benchmark staged winners before evolving")

    args = parser.parse_args()
    init_db()

    if args.cmd == "dashboard":
        run_dashboard()
    elif args.cmd == "schedule":
        run_scheduler()
    elif args.cmd == "prep-sprites":
        print(json.dumps(prepare_all_sprites(force=True), indent=2))
    elif args.cmd == "auth-youtube":
        print(json.dumps(YOUTUBE.authenticate_interactive(), indent=2))
    elif args.cmd == "auth-tiktok":
        print(json.dumps(TIKTOK.authenticate_interactive_cli(), indent=2))
    elif args.cmd == "post-tiktok":
        print(json.dumps(publish_slot_to_tiktok(args.slot), indent=2))
    elif args.cmd == "generate":
        ep_type = "band_gig" if (args.band_gig or args.gig_style) else "couch"
        res = run_slot_pipeline(
            custom_topic=args.topic,
            render_winner=not args.no_render,
            auto_publish=False,
            auto_post_tiktok=False if args.no_tiktok else None,
            episode_type=ep_type,
            gig_style=args.gig_style,
        )
        winner = res.get("rendered_winner") or {}
        print(
            json.dumps(
                {
                    "slot_id": res["tournament"]["slot_id"],
                    "winner_id": res["tournament"]["winner_candidate_id"],
                    "winner_title": winner.get("title"),
                    "video_path": winner.get("video_path"),
                    "duration_sec": winner.get("duration_sec"),
                    "tiktok_result": res.get("tiktok_result"),
                    "candidates": [
                        {
                            "index": c["candidate_index"],
                            "title": c["title"],
                            "score": c["total_score"],
                            "winner": c["is_winner"],
                            "roast": c["judge_roast"],
                        }
                        for c in res["tournament"]["candidates"]
                    ],
                },
                indent=2,
            )
        )
    elif args.cmd == "evolve":
        yt = sync_live_youtube_analytics()
        sim = simulate_audience_feedback_for_staged() if args.simulate else []
        evo = run_evolution_cycle()
        print(json.dumps({"youtube_sync": yt, "simulated": len(sim), "evolution": evo}, indent=2))


if __name__ == "__main__":
    main()
