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
