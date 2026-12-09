"""Zero-cost live trend, dark-science, celebrity drama, and current-affairs topic harvester (with TTL cache & redirect support)."""

from __future__ import annotations

import random
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple

import httpx

_CACHE: Dict[str, Tuple[float, List[Dict[str, str]]]] = {}
CACHE_TTL_SEC = 900.0  # 15 minutes

FALLBACK_TOPICS: List[Dict[str, str]] = [
    {"topic": "AI CEOs claiming robots will free humans while laying off everyone", "source": "evergreen_current"},
    {"topic": "Rent prices requiring 4 roommates and a haunted attic", "source": "evergreen_current"},
    {"topic": "Dying inside an IKEA and becoming store furniture", "source": "evergreen_hypothetical"},
    {"topic": "Your brain staying conscious for seconds after bad decisions", "source": "evergreen_science"},
    {"topic": "Billionaires building luxury apocalypse bunkers with armed guards", "source": "evergreen_current"},
    {"topic": "Victorian doctors prescribing cocaine and ghosts for mild headaches", "source": "evergreen_history"},
    {"topic": "Deep sea anglerfish having the worst dating life in biology", "source": "evergreen_science"},
    {"topic": "Selling your own browser history for ten million dollars", "source": "evergreen_hypothetical"},
    {"topic": "Subscription fees for heated car seats and oxygen by 2035", "source": "evergreen_current"},
    {"topic": "Medieval peasants surviving on beer and sheer spite until age 29", "source": "evergreen_history"},
    {"topic": "True-crime podcasters narrating minor roommate crimes", "source": "evergreen_impression"},
    {"topic": "Parasitic fungi turning ants into corporate middle-managers", "source": "evergreen_science"},
]

FALLBACK_GIG_TRENDS: List[Dict[str, str]] = [
    {"topic": "Viral TikTok 4 AM ice-bath millionaire morning routine challenge while broke", "source": "viral_challenge"},
    {"topic": "Celebrity apology videos with grey hoodies, fake tears, and an acoustic ukulele", "source": "celebrity_roast"},
    {"topic": "Tech billionaires launching wearable AI pins that hallucinate and overheat", "source": "tech_news"},
    {"topic": "A-list celebrities taking 9-minute private jet flights right after climate speeches", "source": "celebrity_news"},
    {"topic": "Viral TikTok Girl Math & Crypto Bro Math justifying $19 smoothies on -$4 balance", "source": "viral_trend"},
    {"topic": "Influencer boxing matches and podcast bros selling sketchy beef-liver supplements", "source": "internet_drama"},
]


def _fetch_rss_titles(url: str, source_tag: str, max_items: int = 6) -> List[Dict[str, str]]:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) CouchRotStudio/2.0"}
    out: List[Dict[str, str]] = []
    try:
        r = httpx.get(url, headers=headers, timeout=4.5, follow_redirects=True)
        if r.status_code == 200:
            root = ET.fromstring(r.text)
            for item in root.findall(".//item")[:max_items]:
                raw = (item.findtext("title") or "").strip()
                # Strip trailing publisher name from Google News titles ("Headline - Publisher")
                title = raw.rsplit(" - ", 1)[0].strip() if " - " in raw else raw
                if 8 <= len(title) <= 140:
                    out.append({"topic": title, "source": source_tag})
    except Exception:
        pass
    return out


def harvest_live_topics(limit: int = 12) -> List[Dict[str, str]]:
    """Fetch fresh trending headlines, tech/science news & weird stories from reliable 200-OK feeds."""
    now = time.time()
    cached = _CACHE.get("couch")
    if cached and (now - cached[0]) < CACHE_TTL_SEC:
        pool = list(cached[1])
        random.shuffle(pool)
        return pool[:limit]

    topics: List[Dict[str, str]] = []
    feeds = [
        ("https://trends.google.com/trending/rss?geo=US", "google_trends_us", 6),
        ("https://news.google.com/rss/headlines/section/topic/SCIENCE?hl=en-US&gl=US&ceid=US:en", "science_news", 5),
        ("https://news.google.com/rss/headlines/section/topic/TECHNOLOGY?hl=en-US&gl=US&ceid=US:en", "tech_news", 5),
        ("https://news.google.com/rss/search?q=weird+news+OR+bizarre+study&hl=en-US&gl=US&ceid=US:en", "weird_news", 5),
    ]
    for url, tag, cnt in feeds:
        topics.extend(_fetch_rss_titles(url, tag, cnt))

    # Deduplicate while preserving variety
    seen = set()
    unique_topics = []
    for t in topics:
        k = t["topic"].lower()
        if k not in seen:
            seen.add(k)
            unique_topics.append(t)

    if unique_topics:
        _CACHE["couch"] = (now, unique_topics)

    if not unique_topics:
        shuffled = list(FALLBACK_TOPICS)
        random.shuffle(shuffled)
        return shuffled[:limit]

    random.shuffle(unique_topics)
    live_quota = max(1, int(limit * 0.7))
    mix = unique_topics[:live_quota] + random.sample(
        FALLBACK_TOPICS, min(len(FALLBACK_TOPICS), max(2, limit - live_quota))
    )
    random.shuffle(mix)
    return mix[:limit]


def harvest_band_gig_trends(limit: int = 9) -> List[Dict[str, str]]:
    """Harvest fresh daily/weekly news, celebrity drama, viral challenges & hot trends for musical roast gigs."""
    now = time.time()
    cached = _CACHE.get("band_gig")
    if cached and (now - cached[0]) < CACHE_TTL_SEC:
        pool = list(cached[1])
        random.shuffle(pool)
        return pool[:limit]

    trends: List[Dict[str, str]] = []
    feeds = [
        ("https://trends.google.com/trending/rss?geo=US", "google_trends_us", 6),
        ("https://news.google.com/rss/headlines/section/topic/ENTERTAINMENT?hl=en-US&gl=US&ceid=US:en", "entertainment_news", 6),
        ("https://news.google.com/rss/search?q=viral+trend+OR+TikTok+challenge+OR+celebrity+drama&hl=en-US&gl=US&ceid=US:en", "viral_search", 6),
    ]
    for url, tag, cnt in feeds:
        trends.extend(_fetch_rss_titles(url, tag, cnt))

    seen = set()
    unique_trends = []
    for t in trends:
        k = t["topic"].lower()
        if k not in seen:
            seen.add(k)
            unique_trends.append(t)

    if unique_trends:
        _CACHE["band_gig"] = (now, unique_trends)

    random.shuffle(unique_trends)
    fallback_sample = random.sample(FALLBACK_GIG_TRENDS, min(len(FALLBACK_GIG_TRENDS), 3))
    combined = unique_trends[: max(3, limit - 3)] + fallback_sample
    random.shuffle(combined)
    return combined[:limit] if combined else list(FALLBACK_GIG_TRENDS)[:limit]
