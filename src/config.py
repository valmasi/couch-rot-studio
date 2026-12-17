"""Central configuration, Cast Bible, Comedy Flavors, Genres, and Schedule settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
RAW_ASSETS_DIR = ASSETS_DIR / "raw"
SPRITES_DIR = ASSETS_DIR / "sprites"
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "output"
WEB_DIR = ROOT_DIR / "web"
DB_PATH = DATA_DIR / "couch_rot.db"


def load_dotenv_file(env_path: Path = ROOT_DIR / ".env") -> None:
    """Lightweight .env loader with zero extra dependency."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_dotenv_file()


@dataclass
class Settings:
    channel_name: str = "COUCH ROT"
    channel_tagline: str = "Three friends. Zero survival instincts. Three unhinged drops a day."
    target_audience: str = "18-25 Gen-Z & young millennials who love smart dark humor, chaotic friend banter, and rapid punchlines"

    llm_mode: str = os.getenv("LLM_MODE", "auto")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

    openai_compat_base_url: str = os.getenv("OPENAI_COMPAT_BASE_URL", "")
    openai_compat_api_key: str = os.getenv("OPENAI_COMPAT_API_KEY", "")
    openai_compat_model: str = os.getenv("OPENAI_COMPAT_MODEL", "")

    tts_engine: str = os.getenv("TTS_ENGINE", "pocket_tts")
    publish_mode: str = os.getenv("PUBLISH_MODE", "staging")
    schedule_slots: List[str] = None  # type: ignore[assignment]
    timezone: str = os.getenv("TIMEZONE", "local")

    dashboard_host: str = os.getenv("DASHBOARD_HOST", "127.0.0.1")
    dashboard_port: int = int(os.getenv("DASHBOARD_PORT", "8787"))

    youtube_client_secrets: Path = ROOT_DIR / os.getenv("YOUTUBE_CLIENT_SECRETS", "data/client_secrets.json")
    youtube_token_path: Path = ROOT_DIR / os.getenv("YOUTUBE_TOKEN_PATH", "data/youtube_token.json")

    tiktok_auto_post: bool = os.getenv("TIKTOK_AUTO_POST", "true").lower() in {"1", "true", "yes", "on"}
    tiktok_post_mode: str = os.getenv("TIKTOK_POST_MODE", "direct")
    tiktok_privacy_level: str = os.getenv("TIKTOK_PRIVACY_LEVEL", "PUBLIC_TO_EVERYONE")
    tiktok_client_key: str = os.getenv("TIKTOK_CLIENT_KEY", "")
    tiktok_client_secret: str = os.getenv("TIKTOK_CLIENT_SECRET", "")
    tiktok_redirect_uri: str = os.getenv("TIKTOK_REDIRECT_URI", "http://127.0.0.1:8787/api/tiktok/oauth/callback")
    tiktok_token_path: Path = ROOT_DIR / os.getenv("TIKTOK_TOKEN_PATH", "data/tiktok_token.json")
    tiktok_webhook_url: str = os.getenv("TIKTOK_WEBHOOK_URL", "")
    tiktok_webhook_secret: str = os.getenv("TIKTOK_WEBHOOK_SECRET", "")

    # Meta (Instagram Reels + Facebook Page Reels) Hands-Free Auto-Posting ($0 Official Graph API + Optional Webhooks)
    meta_graph_version: str = os.getenv("META_GRAPH_VERSION", "v22.0")
    meta_app_id: str = os.getenv("META_APP_ID", "")
    meta_app_secret: str = os.getenv("META_APP_SECRET", "")
    meta_redirect_uri: str = os.getenv("META_REDIRECT_URI", "http://localhost:8787/api/meta/oauth/callback")
    meta_token_path: Path = ROOT_DIR / os.getenv("META_TOKEN_PATH", "data/meta_token.json")
    meta_public_video_base_url: str = os.getenv("META_PUBLIC_VIDEO_BASE_URL", "")

    instagram_auto_post: bool = os.getenv("INSTAGRAM_AUTO_POST", "true").lower() in {"1", "true", "yes", "on"}
    instagram_post_mode: str = os.getenv("INSTAGRAM_POST_MODE", "official")  # official | webhook
    instagram_webhook_url: str = os.getenv("INSTAGRAM_WEBHOOK_URL", "")
    instagram_webhook_secret: str = os.getenv("INSTAGRAM_WEBHOOK_SECRET", "")

    facebook_auto_post: bool = os.getenv("FACEBOOK_AUTO_POST", "true").lower() in {"1", "true", "yes", "on"}
    facebook_post_mode: str = os.getenv("FACEBOOK_POST_MODE", "official")  # official | webhook
    facebook_webhook_url: str = os.getenv("FACEBOOK_WEBHOOK_URL", "")
    facebook_webhook_secret: str = os.getenv("FACEBOOK_WEBHOOK_SECRET", "")

    # Retry Control Gate Defaults (3 total attempts across staggered time windows: T+0m, T+15m, T+75m)
    deploy_max_attempts: int = int(os.getenv("DEPLOY_MAX_ATTEMPTS", "3"))
    deploy_retry_delays_minutes: str = os.getenv("DEPLOY_RETRY_DELAYS_MINUTES", "15,60")

    def __post_init__(self) -> None:
        raw_slots = os.getenv(
            "SCHEDULE_SLOTS",
            "10:00,16:00,22:00",
        )
        self.schedule_slots = [s.strip() for s in raw_slots.split(",") if s.strip()]


# 3 Videos/Day Mix: 2 Couch Banter (10:00, 22:00) + 1 Live Band Gig (16:00 rotating across all 3 unique stages!)
ROTATING_GIG_STYLES: List[str] = [
    "punk_garage",     # Gig Set #1: Jax's Pop-Punk Basement Rock Stage
    "synth_club",      # Gig Set #2: Milo's 80s Cyber-Synth Laser Club Stage
    "rooftop_cypher",  # Gig Set #3: Zoe's Late-Night Rooftop Funk-Rap Stage
]

DAILY_BAND_GIG_SLOTS: Dict[str, str] = {
    "16:00": "rotate",
}


def resolve_slot_gig_style(slot_hhmm: str, for_date: Optional[date] = None) -> Optional[str]:
    """Return None for Couch Banter slots, or the active Band Gig stage ('punk_garage'|'synth_club'|'rooftop_cypher')."""
    rule = DAILY_BAND_GIG_SLOTS.get(slot_hhmm)
    if not rule:
        return None
    if rule == "rotate":
        d = for_date or datetime.now().date()
        return ROTATING_GIG_STYLES[d.toordinal() % len(ROTATING_GIG_STYLES)]
    return rule


SETTINGS = Settings()


# =============================================================================
# THE CAST BIBLE — Three iconic 20-something friends on a 3 AM thrift couch
# =============================================================================
CAST: Dict[str, Dict] = {
    "JAX": {
        "name": "Jax",
        "archetype": "The Confident Sociopath / Chaos Instigator",
        "age": 22,
        "voice_pocket": "marius",
        "pocket_temp": 0.60,
        "pocket_pace": 0.99,
        "voice_kokoro": "am_puck",
        "kokoro_lang": "en-us",
        "kokoro_speed": 1.10,
        "voice_edge": "en-US-AndrewMultilingualNeural",
        "voice_rate": "+8%",
        "voice_pitch": "+0Hz",
        "color_hex": "#FFB020",
        "color_rgb": (255, 176, 32),
        "seat_x_ratio": 0.21,
        "seat_y_ratio": 0.56,
        "mouth_offset": (0.02, 0.08),
        "eye_offset": (0.02, -0.07),
        "sprite_file": "jax.png",
        "personality": (
            "Delusionally confident street-lawyer instigator. Finds insane loopholes in everything from "
            "self-checkout machines to historical treaties, treats catastrophic red flags like business "
            "opportunities, has hyper-specific lore (Roman siege engines, Waffle House diplomacy, discontinued "
            "2009 snacks), and commits 100% to terrible ideas. Never whiny—always offensively optimistic."
        ),
    },
    "MILO": {
        "name": "Milo",
        "archetype": "The Overeducated Nihilist / Deadpan Brain",
        "age": 23,
        "voice_pocket": "charles",
        "pocket_temp": 0.45,
        "pocket_pace": 0.98,
        "voice_kokoro": "bm_fable",
        "kokoro_lang": "en-gb",
        "kokoro_speed": 1.06,
        "voice_edge": "en-AU-WilliamMultilingualNeural",
        "voice_rate": "+5%",
        "voice_pitch": "+0Hz",
        "color_hex": "#38BDF8",
        "color_rgb": (56, 189, 248),
        "seat_x_ratio": 0.50,
        "seat_y_ratio": 0.55,
        "mouth_offset": (0.0, 0.08),
        "eye_offset": (0.0, -0.07),
        "sprite_file": "milo.png",
        "personality": (
            "Sleep-deprived night-shift lab tech & grad-school dropout with round glasses and surgical "
            "British-dry understatement. Drops unsettlingly specific real science, history, or economic "
            "receipts like casual small talk, gets pettily competitive over tiny technicalities, and "
            "quietly admits deeply weird personal habits with a totally straight face."
        ),
    },
    "ZOE": {
        "name": "Zoe",
        "archetype": "The Unfiltered Menace / Knockout Escalator",
        "age": 21,
        "voice_pocket": "cosette",
        "pocket_temp": 0.56,
        "pocket_pace": 0.99,
        "voice_kokoro": "af_bella",
        "kokoro_lang": "en-us",
        "kokoro_speed": 1.08,
        "voice_edge": "en-US-AvaMultilingualNeural",
        "voice_rate": "+8%",
        "voice_pitch": "+0Hz",
        "color_hex": "#FB7185",
        "color_rgb": (251, 113, 133),
        "seat_x_ratio": 0.79,
        "seat_y_ratio": 0.56,
        "mouth_offset": (-0.02, 0.08),
        "eye_offset": (-0.02, -0.07),
        "sprite_file": "zoe.png",
        "personality": (
            "Coolest, sharpest menace in the room. Never plays the boring nagging mom—instead she pretends "
            "to agree with Jax for three seconds just to escalate his terrible idea off a cliff ('Yes-And into Hell'), "
            "does spot-on character voice impressions (smiling HR executioners, cult gurus, billionaire PR coaches), "
            "and lands effortless psychological kill-shots."
        ),
    },
}

# =============================================================================
# ROTATING COMEDY FLAVORS (Combined & Dynamically Weighted by Optimizer Agent)
# =============================================================================
COMEDY_FLAVORS: Dict[str, Dict[str, str]] = {
    "smart_unhinged": {
        "label": "Smart Unhinged",
        "description": (
            "Clever, monetization-safe dark comedy: morbid hypotheticals, dark science/history, "
            "cynical current affairs, existential dread, and ruthless friend-group roasting with real brains behind the punchline."
        ),
        "pacing": "Punchy back-and-forth escalation with a sharp twist at the end.",
    },
    "maximum_chaos": {
        "label": "Maximum Chaos / Absurdist",
        "description": (
            "Smiling Friends / Adult Swim energy: rapid-fire tangents, unhinged character impressions, "
            "bizarre escalations, interruptions, and chaotic surreal imagery."
        ),
        "pacing": "Fast, interrupt-heavy, escalating absurdity every 4 seconds.",
    },
    "deadpan_razor": {
        "label": "Deadpan & Razor-Sharp",
        "description": (
            "Bone-dry cynical wit, brutal intellectual takedowns, dark philosophy, and ice-cold "
            "sarcasm where the funniest lines are delivered with zero emotion."
        ),
        "pacing": "Clean setup, icy pause, surgical knockout punchline.",
    },
}

# =============================================================================
# CONTENT GENRES (Wide smart range for 18-25 audience)
# =============================================================================
GENRES: Dict[str, str] = {
    "morbid_hypothetical": "Absurd or darkly funny 'would you rather / what if' scenarios among broke 20-somethings",
    "dark_science": "Horrifyingly true biology, physics, space, or psychology facts twisted into chaotic banter",
    "current_affairs_roast": "Cynical, smart Gen-Z takes on trending news, AI, economy, billionaires, or internet culture",
    "friend_roast": "Ruthless, affectionate-but-brutal teasing of each other's dating life, finances, or delusions",
    "character_impressions": "Mimicking billionaires, politicians, true-crime podcasters, medieval peasants, or toxic bosses",
    "dark_history": "Unhinged true historical moments told like messy 3 AM gossip",
    "existential_absurdism": "Late-night 3 AM brainrot about simulation theory, corporate life, rent, and mortality",
    "random_unhinged_bit": "Completely unexpected rapid-fire premise that spirals wildly out of control in 30 seconds",
}

# =============================================================================
# HOOK ARCHETYPES (First 1.5 seconds — designed to crush Shorts swipe-away)
# =============================================================================
HOOK_STYLES: Dict[str, str] = {
    "cold_accusation": "Opens mid-argument accusing a friend of something unhinged ('You would 100% sell my kidney for a PS5.')",
    "unhinged_question": "Drops an immediate jaw-dropping hypothetical ('If you died in an IKEA, how long before they price-tag you?')",
    "dark_fact_bomb": "Leads with a shocking 1-sentence true fact that sounds fake ('Fun fact: your brain knows you're broke before you do.')",
    "mid_impression": "Starts cold inside a ridiculous character impression before the other two roast them",
    "hot_take_grenade": "Opens with a nuclear opinion on modern life/current affairs that instantly triggers comments",
}

# =============================================================================
# NATURAL HUMAN SOCIAL INTERACTION DYNAMICS (Breaks robotic A-B-C turn-taking!)
# =============================================================================
INTERACTION_DYNAMICS: Dict[str, str] = {
    "two_on_one_dogpile": "Two friends unexpectedly unite to cross-examine or gaslight the third friend until their logic collapses.",
    "yes_and_escalation": "Nobody plays the boring scold—all three validate an awful premise and keep escalating it to absurd logical perfection.",
    "alliance_betrayal": "One friend backs another's wild take, until one extra unhinged detail makes them immediately bail ('Nope, you lost me, you're on your own').",
    "deadpan_confession": "Someone casually lets slip a deeply weird personal habit mid-topic and the other two stop everything to interrogate it.",
    "dueling_impressions": "Two friends commit to rival character voices inside a bizarre scenario while the third deadpan-narrates.",
    "cursed_receipts": "One friend drops a disturbingly real fact/headline and the trio spiral trying to exploit or survive it.",
}

# Banned AI clichés, Reddit-isms & monetization-safety guardrails
BANNED_AI_CLICHES = [
    "buckle up",
    "let's dive in",
    "delve",
    "in today's video",
    "hey guys",
    "what's up everyone",
    "don't forget to like and subscribe",
    "smash that like",
    "let's unpack",
    "picture this",
    "imagine a world",
    "plot twist:",
    "adulting",
    "living rent free",
    "main character energy",
    "wasn't on my bingo card",
    "sir this is a wendy",
    "chaos ensues",
    "tell me you're",
    "fun fact:",
    "fun biology fact",
    "did you know that",
    "say that to my face",
]

# Overused comedy crutches — penalized if repeated lazily outside actual finance topics
OVERUSED_TROPE_CRUTCHES = [
    "overdraft",
    "iced matcha",
    "planet fitness",
    "raid shadow legends",
    "credit score of seventeen",
    "rent app",
]

# Hard YouTube ToS / demonetization safety filter (keeps dark humor sharp, smart, and monetizable)
HARD_SAFETY_BLOCKLIST = [
    "kill yourself",
    "commit suicide",
    "how to make a bomb",
    "school shooting",
    "racial slur",
]

VALID_EMOTIONS = {"neutral", "smug", "deadpan", "shocked", "angry", "laughing", "unhinged"}
VALID_SFX = {
    "none", "boom", "scratch", "sting", "bleep", "rimshot", "crickets",
    "pop", "whoosh", "notif_ping", "stamp_thud", "riser",
}
VALID_CUTAWAY_STYLES = {"phone_notif", "breaking_news", "price_receipt", "comic_stamp", "meme_card"}
VALID_CAMERA_FX = {"none", "snap_zoom", "noir_freeze", "wide_chaos"}
VALID_ACTIONS = {
    "none",
    "slam_couch",
    "throw_at_jax",
    "throw_at_milo",
    "throw_at_zoe",
    "point_accuse",
    "glasses_push",
    "facepalm",
    "shrug",
    "guitar_drop",
    "mic_drop",
}
