"""Zero-cost live trend, dark-science, and current-affairs topic harvester."""

from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from typing import Dict, List

import httpx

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


def harvest_live_topics(limit: int = 12) -> List[Dict[str, str]]:
    """Fetch fresh trending headlines & weird facts from free public feeds (no API key needed)."""
    topics: List[Dict[str, str]] = []
    headers = {"User-Agent": "CouchRotStudio/1.0 (ComedyTrendHarvester)"}

    # 1. Google Trends Daily RSS (US)
    try:
        r = httpx.get("https://trends.google.com/trending/rss?geo=US", headers=headers, timeout=4.0)
        if r.status_code == 200:
            root = ET.fromstring(r.text)
            for item in root.findall(".//item")[:6]:
                title = (item.findtext("title") or "").strip()
                if title:
                    topics.append({"topic": title, "source": "google_trends"})
    except Exception:
        pass

    # 2. Reddit free public JSON feeds (weird news + TIL + showerthoughts)
    for sub in ["nottheonion", "todayilearned", "Showerthoughts"]:
        try:
            r = httpx.get(
                f"https://www.reddit.com/r/{sub}/hot.json?limit=5",
                headers=headers,
                timeout=4.0,
            )
            if r.status_code == 200:
                posts = r.json().get("data", {}).get("children", [])
                for p in posts:
                    d = p.get("data", {})
                    if d.get("stickied"):
                        continue
                    title = (d.get("title") or "").strip()
                    if 18 <= len(title) <= 140:
                        topics.append({"topic": title, "source": f"reddit:{sub}"})
        except Exception:
            pass

    if not topics:
        shuffled = list(FALLBACK_TOPICS)
        random.shuffle(shuffled)
        return shuffled[:limit]

    # Mix 70% fresh live trends + 30% evergreen comedy triggers so Shorts aren't purely news
    random.shuffle(topics)
    mix = topics[: max(1, int(limit * 0.7))] + random.sample(
        FALLBACK_TOPICS, min(len(FALLBACK_TOPICS), max(2, limit - int(limit * 0.7)))
    )
    random.shuffle(mix)
    return mix[:limit]


FALLBACK_GIG_TRENDS: List[Dict[str, str]] = [
    {"topic": "Viral TikTok 4 AM ice-bath millionaire morning routine challenge while broke", "source": "viral_challenge"},
    {"topic": "Celebrity apology videos with grey hoodies, fake tears, and an acoustic ukulele", "source": "celebrity_roast"},
    {"topic": "Tech billionaires launching wearable AI pins that hallucinate and overheat", "source": "tech_news"},
    {"topic": "A-list celebrities taking 9-minute private jet flights right after climate speeches", "source": "celebrity_news"},
    {"topic": "Viral TikTok Girl Math & Crypto Bro Math justifying $19 smoothies on -$4 balance", "source": "viral_trend"},
    {"topic": "Influencer boxing matches and podcast bros selling sketchy beef-liver supplements", "source": "internet_drama"},
]


def harvest_band_gig_trends(limit: int = 9) -> List[Dict[str, str]]:
    """Harvest fresh daily/weekly news, celebrity drama, viral challenges & hot trends for musical roast gigs."""
    trends: List[Dict[str, str]] = []
    headers = {"User-Agent": "CouchRotStudio/1.0 (MusicalTrendHarvester)"}

    rss_feeds = [
        ("https://trends.google.com/trending/rss?geo=US", "google_trends_us"),
        ("https://news.google.com/rss/headlines/section/topic/ENTERTAINMENT?hl=en-US&gl=US&ceid=US:en", "entertainment_news"),
        ("https://news.google.com/rss/search?q=viral+trend+OR+TikTok+challenge+OR+celebrity+drama&hl=en-US&gl=US&ceid=US:en", "viral_search"),
    ]
    for url, src in rss_feeds:
        try:
            r = httpx.get(url, headers=headers, timeout=4.5)
            if r.status_code == 200:
                root = ET.fromstring(r.text)
                for item in root.findall(".//item")[:5]:
                    title = (item.findtext("title") or "").split(" - ")[0].strip()
                    if 10 <= len(title) <= 130:
                        trends.append({"topic": title, "source": src})
        except Exception:
            continue

    random.shuffle(trends)
    fallback_sample = random.sample(FALLBACK_GIG_TRENDS, min(len(FALLBACK_GIG_TRENDS), 4))
    combined = trends[: max(3, limit - 3)] + fallback_sample
    random.shuffle(combined)
    return combined[:limit] if combined else list(FALLBACK_GIG_TRENDS)[:limit]
