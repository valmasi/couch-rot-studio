"""
Zero-cost live trend, dark-science, celebrity drama, and current-affairs topic harvester.

Upgraded with:
1. Full Google Trends `<ht:news_item_title>` story extraction (eliminates vague 1-2 word search queries!)
2. Comedy-Integrity & Vibe-Kill Filter (blocks real-world tragedies, war casualties, and grim downers
   so the channel always punches UP at absurdity, hubris, weird science, tech fails, and pop culture!)
3. Comedy Friction Scorer + SQLite Recent-Topic Deduplication so topics stay fresh, weird, and hilarious.
"""

from __future__ import annotations

import html
import random
import re
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Set, Tuple

import httpx

from .db import get_conn

_CACHE: Dict[str, Tuple[float, List[Dict[str, str]]]] = {}
CACHE_TTL_SEC = 900.0  # 15 minutes

# Grim real-world tragedy / war / fatal disaster filter — keeps dark comedy fun, cool, and punch-up!
VIBE_KILL_PATTERNS = [
    r"\bkilled\b", r"\bmurder", r"\bhomicide\b", r"\bshooting\b", r"\bgunman\b",
    r"\bmassacre\b", r"\bsuicide\b", r"\bfatal\b", r"\bdeadly\b", r"\bdeath toll\b",
    r"\bairstrike", r"\bbombing\b", r"\bhostage", r"\bwar crime", r"\bgenocide\b",
    r"\bnetanyahu\b", r"\bgaza\b", r"\bhamas\b", r"\bhezbollah\b", r"\bputin\b",
    r"\bsexual assault\b", r"\brape\b", r"\bchild abuse\b", r"\bkidnap", r"\btoddler\b",
    r"\bcancer\b", r"\bfuneral\b", r"\bmourns\b", r"\bobituary\b", r"\bearthquake\b",
]
_VIBE_KILL_RE = re.compile("|".join(VIBE_KILL_PATTERNS), re.IGNORECASE)

# High-comedy irony, hubris, weird science & cultural brainrot signal words
COMEDY_BOOST_WORDS = {
    "billionaire", "ceo", "millionaire", "luxury", "nanny", "etiquette", "private jet",
    "yacht", "ai", "robot", "chatbot", "smart", "brain", "scientists", "study",
    "bizarre", "weird", "florida", "mars", "nasa", "space", "alien", "octopus",
    "parasite", "fungus", "evolution", "medieval", "ancient", "tiktok", "viral",
    "influencer", "apology", "podcast", "dating", " ghost", "coffee", "caffeine",
    "airline", "tsa", "ikea", "subscription", "ad-tier", "crypto", "metaverse",
    "smoothie", "lobster", "wedding", "roommate", "landlord", "boss", "hr ",
}

FALLBACK_TOPICS: List[Dict[str, str]] = [
    {"topic": "Scientists discovering octopuses punch fish out of pure spite with zero survival benefit", "source": "evergreen_science"},
    {"topic": "Tech CEOs pitching AI clones to attend your own family dinners so you can keep coding", "source": "evergreen_current"},
    {"topic": "Nicky Hilton's nanny ordering a $55 lobster salad and sparking a billionaire etiquette meltdown", "source": "evergreen_current"},
    {"topic": "What happens if your group chat gets subpoenaed and read aloud by a 74-year-old federal judge", "source": "evergreen_hypothetical"},
    {"topic": "Your brain fabricating fake memories in 4K HD just to win an argument from 2019", "source": "evergreen_science"},
    {"topic": "Ancient Roman emperors appointing literal horses to the Senate out of pure pettiness", "source": "evergreen_history"},
    {"topic": "Airlines testing standing-only vertical economy seats while charging extra for overhead air", "source": "evergreen_current"},
    {"topic": "Being haunted by a Victorian ghost who just judges your screen-time report every night", "source": "evergreen_hypothetical"},
    {"topic": "Corporate HR ladies firing 400 people on Zoom with a ukulele and a mindfulness breathing exercise", "source": "evergreen_impression"},
    {"topic": "Crows holding 17-year generational grudges and teaching their grandkids your exact license plate", "source": "evergreen_science"},
    {"topic": "Waking up after anesthesia and realizing you confessed all your worst lore to the dental hygienist", "source": "evergreen_hypothetical"},
    {"topic": "1904 Olympic marathon runners surviving on rat poison, brandy, and wild dogs", "source": "evergreen_history"},
    {"topic": "Smart home appliances passive-aggressively locking the fridge after 11 PM based on your health data", "source": "evergreen_current"},
    {"topic": "Wellness influencers claiming sunburning your eyeballs at dawn replaces eight hours of sleep", "source": "evergreen_impression"},
]

FALLBACK_GIG_TRENDS: List[Dict[str, str]] = [
    {"topic": "Rich celebrity nanny ordering a $55 lobster salad and causing an upper-class etiquette crisis", "source": "celebrity_drama"},
    {"topic": "Viral TikTok 4 AM ice-bath sigma grindset bros dunking their heads in sink ice", "source": "viral_challenge"},
    {"topic": "Tech billionaires launching wearable AI pins that overheat and gaslight their owners", "source": "tech_news"},
    {"topic": "Celebrities taking 9-minute private jet hops right after posting save-the-planet selfies", "source": "celebrity_news"},
    {"topic": "Influencer apology videos with sad grey hoodies, four-second sighs, and zero actual tears", "source": "celebrity_roast"},
    {"topic": "Alpha podcast bros with clip-on mics selling radioactive elk-liver powder and fake boxing fights", "source": "internet_drama"},
    {"topic": "Airlines turning basic economy into medieval cattle cars while charging $18 for airport water", "source": "viral_trend"},
    {"topic": "People using AI chatbots to write breakup texts and accidentally leaving the prompt instructions in", "source": "viral_trend"},
]


def _clean_headline(raw_text: str) -> str:
    txt = html.unescape(raw_text or "").strip()
    txt = re.sub(r"<[^>]+>", "", txt)  # Strip any embedded HTML tags
    if " - " in txt:
        left, right = txt.rsplit(" - ", 1)
        if len(right) <= 32 and len(left) >= 18:
            txt = left.strip()
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _is_comedy_worthy(headline: str) -> bool:
    """Reject vague 1-3 word search queries and grim real-world tragedy/war downers."""
    words = headline.split()
    if len(words) < 4 or len(headline) < 22 or len(headline) > 165:
        return False
    if _VIBE_KILL_RE.search(headline):
        return False
    return True


def _comedy_potential_score(headline: str) -> float:
    low = headline.lower()
    score = 1.0
    for kw in COMEDY_BOOST_WORDS:
        if kw in low:
            score += 1.4
    if "$" in headline or any(ch.isdigit() for ch in headline):
        score += 0.8
    if "?" in headline or ":" in headline or "'" in headline or "’" in headline:
        score += 0.5
    return score + random.uniform(0.0, 1.2)


def _get_recent_used_topics(limit: int = 25) -> Set[str]:
    used: Set[str] = set()
    try:
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT trend_topic FROM slots WHERE trend_topic IS NOT NULL ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            for r in rows:
                if r["trend_topic"]:
                    used.add(r["trend_topic"].strip().lower()[:60])
    except Exception:
        pass
    return used


def _fetch_rss_titles(url: str, source_tag: str, max_items: int = 10) -> List[Dict[str, str]]:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) CouchRotStudio/3.0"}
    out: List[Dict[str, str]] = []
    try:
        r = httpx.get(url, headers=headers, timeout=4.5, follow_redirects=True)
        if r.status_code == 200:
            root = ET.fromstring(r.text)
            for item in root.findall(".//item")[:max_items]:
                raw_title = _clean_headline(item.findtext("title") or "")
                # Upgrade bare Google Trends query ('santa fe') to its full embedded news headline!
                if len(raw_title.split()) < 4:
                    for elem in item.iter():
                        if elem.tag.endswith("news_item_title") and elem.text:
                            candidate_hl = _clean_headline(elem.text)
                            if len(candidate_hl.split()) >= 5:
                                raw_title = candidate_hl
                                break
                if _is_comedy_worthy(raw_title):
                    out.append({"topic": raw_title, "source": source_tag})
    except Exception:
        pass
    return out


def harvest_live_topics(limit: int = 12) -> List[Dict[str, str]]:
    """Fetch fresh, comedy-filtered trending stories, bizarre science, tech hubris & weird human news."""
    now = time.time()
    recent_used = _get_recent_used_topics()
    cached = _CACHE.get("couch")
    if cached and (now - cached[0]) < CACHE_TTL_SEC:
        pool = [t for t in cached[1] if t["topic"].lower()[:60] not in recent_used] or list(cached[1])
        pool.sort(key=lambda t: _comedy_potential_score(t["topic"]), reverse=True)
        return pool[:limit]

    topics: List[Dict[str, str]] = []
    feeds = [
        ("https://trends.google.com/trending/rss?geo=US", "google_trends_us", 10),
        ("https://news.google.com/rss/headlines/section/topic/SCIENCE?hl=en-US&gl=US&ceid=US:en", "science_news", 8),
        ("https://news.google.com/rss/headlines/section/topic/TECHNOLOGY?hl=en-US&gl=US&ceid=US:en", "tech_news", 8),
        ("https://news.google.com/rss/search?q=weird+news+OR+bizarre+study+OR+billionaire&hl=en-US&gl=US&ceid=US:en", "weird_news", 8),
    ]
    for url, tag, cnt in feeds:
        topics.extend(_fetch_rss_titles(url, tag, cnt))

    seen = set()
    unique_topics = []
    for t in topics:
        k = t["topic"].lower()[:65]
        if k not in seen:
            seen.add(k)
            unique_topics.append(t)

    if unique_topics:
        _CACHE["couch"] = (now, unique_topics)

    fresh_live = [t for t in unique_topics if t["topic"].lower()[:60] not in recent_used]
    fresh_live.sort(key=lambda t: _comedy_potential_score(t["topic"]), reverse=True)

    fresh_fallbacks = [t for t in FALLBACK_TOPICS if t["topic"].lower()[:60] not in recent_used] or list(FALLBACK_TOPICS)
    random.shuffle(fresh_fallbacks)

    if not fresh_live:
        return fresh_fallbacks[:limit]

    live_quota = max(2, int(limit * 0.72))
    mix = fresh_live[:live_quota] + fresh_fallbacks[: max(2, limit - live_quota)]
    random.shuffle(mix)
    return mix[:limit]


def harvest_band_gig_trends(limit: int = 9) -> List[Dict[str, str]]:
    """Harvest comedy-filtered celebrity drama, viral challenges, pop-culture fails & hot trends for Band Gigs."""
    now = time.time()
    recent_used = _get_recent_used_topics()
    cached = _CACHE.get("band_gig")
    if cached and (now - cached[0]) < CACHE_TTL_SEC:
        pool = [t for t in cached[1] if t["topic"].lower()[:60] not in recent_used] or list(cached[1])
        pool.sort(key=lambda t: _comedy_potential_score(t["topic"]), reverse=True)
        return pool[:limit]

    trends: List[Dict[str, str]] = []
    feeds = [
        ("https://trends.google.com/trending/rss?geo=US", "google_trends_us", 10),
        ("https://news.google.com/rss/headlines/section/topic/ENTERTAINMENT?hl=en-US&gl=US&ceid=US:en", "entertainment_news", 8),
        ("https://news.google.com/rss/search?q=viral+trend+OR+TikTok+challenge+OR+celebrity+etiquette&hl=en-US&gl=US&ceid=US:en", "viral_search", 8),
    ]
    for url, tag, cnt in feeds:
        trends.extend(_fetch_rss_titles(url, tag, cnt))

    seen = set()
    unique_trends = []
    for t in trends:
        k = t["topic"].lower()[:65]
        if k not in seen:
            seen.add(k)
            unique_trends.append(t)

    if unique_trends:
        _CACHE["band_gig"] = (now, unique_trends)

    fresh_live = [t for t in unique_trends if t["topic"].lower()[:60] not in recent_used]
    fresh_live.sort(key=lambda t: _comedy_potential_score(t["topic"]), reverse=True)

    fresh_fb = [t for t in FALLBACK_GIG_TRENDS if t["topic"].lower()[:60] not in recent_used] or list(FALLBACK_GIG_TRENDS)
    random.shuffle(fresh_fb)

    combined = fresh_live[: max(3, limit - 3)] + fresh_fb[:3]
    random.shuffle(combined)
    return combined[:limit] if combined else fresh_fb[:limit]
