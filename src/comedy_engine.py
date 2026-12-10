"""3-Candidate Comedy Tournament Engine + 7-Dimension Ruthless Roast Judge."""

from __future__ import annotations

import json
import math
import random
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from .config import (
    BANNED_AI_CLICHES,
    CAST,
    COMEDY_FLAVORS,
    GENRES,
    HARD_SAFETY_BLOCKLIST,
    HOOK_STYLES,
    INTERACTION_DYNAMICS,
    OVERUSED_TROPE_CRUTCHES,
    VALID_ACTIONS,
    VALID_EMOTIONS,
    VALID_SFX,
)
from .db import get_active_genome, get_conn, init_db, utc_now
from .llm_router import ROUTER
from .music_engine import GIG_SETS
from .seed_scripts import SEED_BAND_SONGS, SEED_SCRIPTS
from .trend_harvester import harvest_band_gig_trends, harvest_live_topics


# =============================================================================
# THOMPSON SAMPLING ARM SELECTION (Exploit winners + Explore wild comedy angles)
# =============================================================================
def sample_arm(dimension: str, exclude: Optional[List[str]] = None) -> str:
    exclude = exclude or []
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT arm_key, alpha, beta FROM bandit_arms WHERE dimension = ?",
            (dimension,),
        ).fetchall()
    candidates = [r for r in rows if r["arm_key"] not in exclude]
    if not candidates:
        candidates = list(rows)
    best_key = candidates[0]["arm_key"]
    best_draw = -1.0
    for r in candidates:
        # Beta distribution draw for Thompson Sampling
        draw = random.betavariate(max(0.5, float(r["alpha"])), max(0.5, float(r["beta"])))
        if draw > best_draw:
            best_draw = draw
            best_key = r["arm_key"]
    return best_key


def select_three_distinct_angles() -> List[Dict[str, str]]:
    """Pick 3 genuinely different comedy combos across genre, flavor, hook, lead, AND human social dynamic."""
    used_genres: List[str] = []
    used_flavors: List[str] = []
    used_hooks: List[str] = []
    used_leads: List[str] = []
    dyn_keys = list(INTERACTION_DYNAMICS.keys())
    random.shuffle(dyn_keys)
    angles: List[Dict[str, str]] = []

    for idx in range(3):
        genre = sample_arm("genre", exclude=used_genres)
        flavor = sample_arm("flavor", exclude=used_flavors)
        hook = sample_arm("hook_style", exclude=used_hooks)
        lead = sample_arm("lead_character", exclude=used_leads)
        used_genres.append(genre)
        used_flavors.append(flavor)
        used_hooks.append(hook)
        used_leads.append(lead)
        angles.append(
            {
                "genre": genre,
                "flavor": flavor,
                "hook_style": hook,
                "lead_character": lead,
                "interaction_dynamic": dyn_keys[idx % len(dyn_keys)],
            }
        )
    return angles


# =============================================================================
# SCRIPT NORMALIZATION & DETERMINISTIC COMEDY/SAFETY SCORING
# =============================================================================
def normalize_script(raw: Dict[str, Any], fallback_meta: Dict[str, str]) -> Dict[str, Any]:
    ep_type = str(raw.get("episode_type") or fallback_meta.get("episode_type", "couch"))
    gig_style = raw.get("gig_style") or fallback_meta.get("gig_style")
    lines_out: List[Dict[str, Any]] = []
    for item in raw.get("lines", []):
        speaker = str(item.get("speaker", "JAX")).upper().strip()
        if speaker not in CAST and not (ep_type == "band_gig" and speaker == "ALL"):
            speaker = "ALL" if (ep_type == "band_gig" and item.get("section") == "chorus") else "JAX"
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        emotion = str(item.get("emotion", "neutral")).lower().strip()
        if emotion not in VALID_EMOTIONS:
            emotion = "neutral"
        sfx = str(item.get("sfx", "none")).lower().strip()
        if sfx not in VALID_SFX:
            sfx = "none"
        action = str(item.get("action", "none")).lower().strip()
        if action not in VALID_ACTIONS:
            action = "none"
        entry: Dict[str, Any] = {
            "speaker": speaker,
            "text": text,
            "emotion": emotion,
            "sfx": sfx,
            "action": action,
            "interrupt": bool(item.get("interrupt", False)),
        }
        if ep_type == "band_gig":
            entry["section"] = str(item.get("section") or ("chorus" if speaker == "ALL" else "verse"))
        cutaway = item.get("cutaway")
        if cutaway and isinstance(cutaway, str) and cutaway.strip():
            entry["cutaway"] = cutaway.strip()[:56]
        lines_out.append(entry)

    seo = raw.get("seo", {}) or {}
    title = str(raw.get("title") or seo.get("title") or "3 AM Couch Rot").strip()[:85]
    seo_out = {
        "title": str(seo.get("title") or f"{title} #shorts #darkhumor").strip()[:95],
        "description": str(
            seo.get("description")
            or f"{title} — Jax, Milo, and Zoe ruin your sleep schedule. 3 new COUCH ROT animated dark-comedy drops every day."
        ).strip(),
        "tags": list(seo.get("tags") or ["dark humor", "dark comedy", "animated shorts", "couch rot", "funny friends"])[:15],
        "pinned_comment": str(
            seo.get("pinned_comment") or "Who won this argument — Jax, Milo, or Zoe? Drop your verdict 👇"
        ).strip(),
    }

    return {
        "title": title,
        "episode_type": ep_type,
        "gig_style": gig_style,
        "genre": raw.get("genre", fallback_meta["genre"]),
        "flavor": raw.get("flavor", fallback_meta["flavor"]),
        "hook_style": raw.get("hook_style", fallback_meta["hook_style"]),
        "lead_character": raw.get("lead_character", fallback_meta["lead_character"]),
        "topic": str(raw.get("topic") or fallback_meta.get("topic", "3 AM dark banter")),
        "lines": lines_out,
        "seo": seo_out,
    }


def _rhyme_tail(line_text: str) -> str:
    """Extract phonetic vowel-consonant ending of the last word to score couplet rhymes in Band Gig songs."""
    import re
    words = re.findall(r"[a-zA-Z]+", line_text.lower())
    if not words:
        return ""
    last = words[-1]
    # Strip silent trailing 'e' on 4+ char words and match final vowel cluster + coda
    if len(last) >= 4 and last.endswith("e") and not last.endswith(("ee", "le", "ie")):
        last = last[:-1]
    m = re.search(r"[aeiouy]+[bcdfghjklmnpqrstvwxz]*$", last)
    return m.group(0) if m else last[-2:]


def deterministic_score_candidate(script: Dict[str, Any]) -> Tuple[Dict[str, float], List[str]]:
    """Fast, ruthless heuristic scorer covering Shorts retention mechanics, rhyme/cadence, pacing, and safety."""
    lines = script.get("lines", [])
    full_text = " ".join(l["text"] for l in lines)
    lower_text = full_text.lower()
    words = full_text.split()
    word_count = len(words)
    is_gig = script.get("episode_type") == "band_gig"
    notes: List[str] = []

    # 1. Monetization & ToS safety guardrail
    safety = 9.5
    for bad in HARD_SAFETY_BLOCKLIST:
        if bad in lower_text:
            safety = 0.0
            notes.append(f"BLOCKED_SAFETY:{bad}")

    # 2. Hook punch (first line length, immediate tension & curiosity)
    hook_score = 6.8
    if lines:
        first = lines[0]["text"]
        first_words = len(first.split())
        if 7 <= first_words <= 15:
            hook_score += 1.7
        elif 5 <= first_words <= 19:
            hook_score += 1.1
        elif first_words > 24:
            hook_score -= 1.8
            notes.append("Hook too wordy (>24 words)")
        if "?" in first:
            hook_score += 0.85
        elif "!" in first or "—" in first or ":" in first:
            hook_score += 0.65
        # Reward concrete numbers / specificity in hook
        if any(ch.isdigit() for ch in first) or any(w in first.lower() for w in ("billionaire", "died", "four", "nine", "1885", "kidney", "immune")):
            hook_score += 0.45
        for cliche in BANNED_AI_CLICHES:
            if cliche in first.lower():
                hook_score -= 3.5
                notes.append(f"AI cliché in hook: '{cliche}'")

    # 3. Banter / Band harmony chemistry & natural human conversational rhythm
    speakers_present = {l["speaker"] for l in lines if l["speaker"] in CAST}
    has_all_chorus = any(l["speaker"] == "ALL" for l in lines)
    chemistry = 6.1 + (1.2 if len(speakers_present) == 3 else (0.7 if has_all_chorus else -1.5))
    if is_gig:
        chorus_lines = sum(1 for l in lines if l["speaker"] == "ALL")
        chemistry += min(1.3, chorus_lines * 0.42)
    if 7 <= len(lines) <= 10:
        chemistry += 1.05
    interrupt_count = sum(1 for l in lines if l.get("interrupt"))
    chemistry += min(0.85, interrupt_count * 0.42)

    # Reward human conversational burstiness (mixing crisp 2-6 word reactions with 11-18 word escalations!)
    line_wc = [len(l["text"].split()) for l in lines]
    if not is_gig and len(line_wc) >= 5:
        mean_wc = sum(line_wc) / len(line_wc)
        std_wc = math.sqrt(sum((x - mean_wc) ** 2 for x in line_wc) / len(line_wc))
        has_short_dagger = any(2 <= x <= 6 for x in line_wc)
        if std_wc >= 2.6:
            chemistry += 0.55
        if has_short_dagger:
            chemistry += 0.45

    # 4. Laugh density, rhyme punch (for songs), motivated physical actions & production dynamics
    sfx_count = sum(1 for l in lines if l.get("sfx", "none") != "none")
    cutaway_count = sum(1 for l in lines if l.get("cutaway"))
    action_count = sum(1 for l in lines if l.get("action", "none") not in {"none", ""})
    avg_line_words = word_count / max(1, len(lines))
    laugh_density = 6.35
    if 7.0 <= avg_line_words <= 15.5:
        laugh_density += 1.15
    laugh_density += min(0.90, sfx_count * 0.24)
    laugh_density += min(1.00, cutaway_count * 0.48)
    if 1 <= action_count <= 3:
        laugh_density += 0.45

    if is_gig and len(lines) >= 4:
        # Score couplet phonetic rhyme tightness + meter consistency!
        rhyme_hits = 0
        pairs = 0
        for p_idx in range(0, len(lines) - 1, 2):
            t1 = _rhyme_tail(lines[p_idx]["text"])
            t2 = _rhyme_tail(lines[p_idx + 1]["text"])
            pairs += 1
            if t1 and t2 and (t1 == t2 or t1[-2:] == t2[-2:]):
                rhyme_hits += 1
        rhyme_ratio = rhyme_hits / max(1, pairs)
        laugh_density += rhyme_ratio * 1.15

    # 5. Dark wit originality, topical integrity & anti-crutch guardrails
    unique_ratio = len({w.lower().strip(".,!?\"'") for w in words}) / max(1, word_count)
    originality = 7.0 + min(1.4, max(0.0, (unique_ratio - 0.55) * 4.2))
    cliche_hits = sum(1 for c in BANNED_AI_CLICHES if c in lower_text)
    originality -= cliche_hits * 1.9

    # Penalize catchphrase spam ('bro' > 2x, 'statistically' > 1x) & recycled 'overdraft/iced matcha' crutches
    import re as _re
    bro_cnt = len(_re.findall(r"\bbro\b", lower_text))
    stat_cnt = len(_re.findall(r"\bstatistically\b", lower_text))
    if bro_cnt > 2:
        originality -= (bro_cnt - 2) * 0.55
        notes.append(f"Overused 'bro' ({bro_cnt}x)")
    if stat_cnt > 1:
        originality -= (stat_cnt - 1) * 0.65
    topic_low = str(script.get("topic", "")).lower()
    is_finance_topic = any(k in topic_low for k in ("bank", "rent", "crypto", "math", "money", "dollar", "$"))
    for crutch in OVERUSED_TROPE_CRUTCHES:
        if crutch in lower_text and not is_finance_topic:
            originality -= 0.75
            notes.append(f"Recycled crutch: '{crutch}'")

    # Reward actual engagement with the assigned topic keywords!
    topic_kws = [w.strip(".,!?\"'’s").lower() for w in topic_low.split() if len(w) >= 5]
    if topic_kws and any(tk[:5] in lower_text for tk in topic_kws):
        originality += 0.45

    if 70 <= word_count <= 128:
        originality += 0.80
    elif word_count < 52 or word_count > 158:
        originality -= 1.4
        notes.append(f"Duration out of Shorts sweet spot ({word_count} words)")

    # 6. Loop & comment-bait retention
    loop_score = 7.2
    seo = script.get("seo", {})
    if seo.get("pinned_comment") and "?" in seo["pinned_comment"]:
        loop_score += 1.1
    if lines and lines[-1].get("sfx") in {"boom", "rimshot", "sting"}:
        loop_score += 0.8
    if lines and len(lines[-1]["text"].split()) <= 16:
        loop_score += 0.5

    # 7. SEO virality
    seo_score = 7.0
    title = seo.get("title", "")
    if 20 <= len(title) <= 68:
        seo_score += 1.2
    if "#shorts" in title.lower():
        seo_score += 0.5
    if len(seo.get("tags", [])) >= 5:
        seo_score += 0.8

    def clamp(v: float) -> float:
        return round(max(0.0, min(10.0, v)), 2)

    scores = {
        "hook_punch": clamp(hook_score),
        "laugh_density": clamp(laugh_density),
        "banter_chemistry": clamp(chemistry),
        "dark_wit_originality": clamp(originality),
        "loop_retention": clamp(loop_score),
        "seo_virality": clamp(seo_score),
        "monetization_safety": clamp(safety),
    }
    return scores, notes


def compute_weighted_total(scores: Dict[str, float]) -> float:
    if scores.get("monetization_safety", 10.0) < 5.0:
        return 0.0
    weights = {
        "hook_punch": 0.24,
        "laugh_density": 0.24,
        "banter_chemistry": 0.16,
        "dark_wit_originality": 0.16,
        "loop_retention": 0.10,
        "seo_virality": 0.06,
        "monetization_safety": 0.04,
    }
    total = sum(scores.get(k, 5.0) * w for k, w in weights.items())
    return round(total * 10.0, 2)  # 0 to 100 scale


# =============================================================================
# GENERATION + HEAD-TO-HEAD LLM ROAST JUDGE
# =============================================================================
def _build_writer_system_prompt(genome: Dict[str, Any]) -> str:
    cast_desc = "\n".join(
        f"- {k} ({v['archetype']}): {v['personality']}" for k, v in CAST.items()
    )
    rules_desc = "\n".join(f"  {i+1}. {r}" for i, r in enumerate(genome["rules"]))
    return f"""You are the head comedy showrunner for "COUCH ROT" (Adult Swim / Smiling Friends / Atlanta / It's Always Sunny energy), the coolest, sharpest dark-humor animated Shorts channel for 18-25 year olds.

THE TRIO (Three razor-sharp 20-something best friends on a thrift couch at 3 AM):
{cast_desc}

EVOLVED WRITING DNA (Generation {genome['generation']}):
{rules_desc}

NATURAL HUMAN INTERACTION & ANTI-CRINGE LAWS:
- Sound like REAL funny friends caught on a hot mic at 3 AM—NEVER like ChatGPT writing 'relatable Gen-Z tweets'.
- VARY LINE RHYTHM: Mix 11-16 word crazy setups with razor-sharp 2-6 word human reaction daggers ("Say that again.", "Who hurt you?", "Hold on, let him cook.", "That is a felony."). Never write 8 identical-length fortune-cookie lines!
- BREAK A-B-C PING-PONG: Let two friends gang up 2-on-1, validate a terrible idea and make it worse ('Yes-And into Hell'), or betray an alliance mid-argument.
- ZERO RECYCLED CRUTCHES: Do NOT default every ending to "we can't pay rent / overdraft fee / iced matcha / credit score 17". Do NOT start every Jax line with "Bro" (max once per script) or every Milo line with "Statistically" / "Fun fact". Find fresh, specific, bizarre comedic imagery inside the actual topic!
- Stay YouTube/TikTok monetizable: NO slurs, NO self-harm, NO punching down at real tragedy victims. Punch UP at hubris, weird science, history, corporate absurdity, and each other.
- Write 7 to 9 dialogue lines (total 75 to 118 spoken words = ~27-36 seconds).
- Include 2 punchy `cutaway` graphic card gags (3-6 word meme receipts).
- Choreograph 1-2 motivated physical `action` stunts on peak lines from: `none`, `slam_couch`, `throw_at_jax`, `throw_at_milo`, `throw_at_zoe`, `point_accuse`, `glasses_push`, `facepalm`, `shrug` (leave other lines `"none"`).
- Use `sfx` from: none, boom, scratch, sting, bleep, rimshot, crickets, pop, whoosh (3-4 surgical hits).
- Use `emotion` from: neutral, smug, deadpan, shocked, angry, laughing, unhinged.
- Set `"interrupt": true` on 1-2 lines where a friend cuts in mid-thought.

Return ONLY valid JSON matching this exact schema:
{{
  "title": "Short punchy title under 52 chars",
  "topic": "Specific premise",
  "lines": [
    {{"speaker": "JAX|MILO|ZOE", "text": "...", "emotion": "...", "sfx": "none", "action": "none", "interrupt": false, "cutaway": "OPTIONAL 3-6 WORD CARD"}}
  ],
  "seo": {{
    "title": "Viral clickable Shorts title <= 65 chars with #shorts",
    "description": "2-sentence description with searchable keywords",
    "tags": ["8-12 targeted SEO tags"],
    "pinned_comment": "Funny provocative question to trigger comment wars"
  }}
}}"""


def _build_band_songwriter_system_prompt(genome: Dict[str, Any], gig_style: str) -> str:
    gig_cfg = GIG_SETS.get(gig_style, GIG_SETS["punk_garage"])
    cast_desc = "\n".join(f"- {k} ({v['archetype']}): {v['personality']}" for k, v in CAST.items())
    drop_cue = "mic_drop" if gig_style == "rooftop_cypher" else "guitar_drop"
    return f"""You are the head musical comedy songwriter (Lonely Island meets Bo Burnham meets Flight of the Conchords meets Gorillaz) for "COUCH ROT", a viral 2D-animated dark-comedy Shorts & TikTok band for 18-25s.

LIVE CONCERT SET: "{gig_cfg['label']}" ({gig_cfg['bpm']} BPM, Frontman: {gig_cfg['frontman']}).
Jax shreds crimson Explorer guitar, Milo plays neon keytar synth, and Zoe rocks the vintage gold microphone!

THE BAND:
{cast_desc}

SONGWRITING, COOLNESS & RHYME INTEGRITY RULES:
- Write an EXTREMELY FUNNY, high-swagger, tightly rhyming roast song specifically mocking the assigned headline/trend!
- Every couplet (1-2, 3-4, 5-6, 7-8) MUST RHYME cleanly with punchy multisyllabic or hard-consonant rhymes (8 to 13 words per line so it rides {gig_cfg['bpm']} BPM effortlessly without rushing!).
- Structure (exactly 8 lines = ~30-35 seconds):
  * Lines 1-3: Solo `verse` lines (`JAX`, `ZOE`, `MILO` trading hyper-specific rhyming setups mocking the story)
  * Lines 4-5: Explosive 3-part `chorus` where ALL THREE BELT TOGETHER (`"speaker": "ALL"`, `"section": "chorus"`) — infectious anthem hook!
  * Lines 6-7: Solo `verse` lines escalating the absurdity + sneaking in a dry personal stray at one of the bandmates
  * Line 8: Final knockout `chorus` punchline sung by `"ALL"` (`"section": "chorus"`, `"action": "{drop_cue}"`) where the band drops the guitar/mic on stage!
- ZERO lazy generic rhymes ("day/way/pay" three times in a row) and ZERO recycled "my debit card declined / rent is high" filler unless the news story itself is about finance!
- Include 2-3 hilarious `cutaway` stage jumbotron gags (3-6 words).

Return ONLY valid JSON:
{{
  "title": "Catchy song title under 48 chars",
  "topic": "Specific news/celebrity/trend being roasted",
  "lines": [
    {{"speaker": "JAX|MILO|ZOE|ALL", "section": "verse|chorus", "text": "Rhyming lyric line...", "emotion": "unhinged|laughing|smug|deadpan|angry", "sfx": "none|boom|pop|scratch|rimshot", "action": "none|{drop_cue}|throw_at_milo", "cutaway": "OPTIONAL JUMBOTRON GAG"}}
  ],
  "seo": {{
    "title": "Viral song title <= 65 chars with #shorts #parodysong",
    "description": "2-sentence description",
    "tags": ["8-12 targeted music & comedy tags"],
    "pinned_comment": "Funny comment-bait question"
  }}
}}"""


def _generate_single_candidate_llm(
    angle: Dict[str, str],
    topic: str,
    genome: Dict[str, Any],
    candidate_num: int,
    episode_type: str = "couch",
    gig_style: Optional[str] = None,
    recent_titles: Optional[List[str]] = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    flavor_info = COMEDY_FLAVORS[angle["flavor"]]
    genre_desc = GENRES[angle["genre"]]
    hook_desc = HOOK_STYLES[angle["hook_style"]]
    dyn_key = angle.get("interaction_dynamic", "yes_and_escalation")
    dyn_desc = INTERACTION_DYNAMICS.get(dyn_key, INTERACTION_DYNAMICS["yes_and_escalation"])
    seo_kw = ", ".join(genome["seo_keywords"][:8])
    avoid_str = ", ".join((recent_titles or [])[:8]) or "None"

    if episode_type == "band_gig":
        g_style = gig_style or "punk_garage"
        g_info = GIG_SETS.get(g_style, GIG_SETS["punk_garage"])
        sys_p = _build_band_songwriter_system_prompt(genome, g_style)
        user_prompt = f"""Write Musical Roast Song Candidate #{candidate_num} for our live gig!
- Stage & Musical Style: {g_info['label']} ({g_info['bpm']} BPM)
- Specific News / Celebrity / Trend to Roast: "{topic}"
- Comedy Flavor: {flavor_info['label']} — {flavor_info['description']}
- Band Dynamic: {dyn_key.replace('_', ' ')} — {dyn_desc}
- Opening Solo Singer: {g_info['frontman']}
- Recently Covered Titles (DO NOT REPEAT THESE): {avoid_str}
- Remember: Lines 4, 5, and 8 MUST have `"speaker": "ALL"` and `"section": "chorus"`. Make the specific imagery, lyrics, and rhymes wildly funny and original. Return strict JSON only."""
    else:
        sys_p = _build_writer_system_prompt(genome)
        user_prompt = f"""Write Candidate #{candidate_num} for our next animated Short.

ASSIGNED COMEDY BRIEF:
- Genre: {angle['genre']} — {genre_desc}
- Comedy Flavor: {flavor_info['label']} — {flavor_info['description']} (Pacing: {flavor_info['pacing']})
- Human Group Dynamic: {dyn_key.replace('_', ' ')} — {dyn_desc}
- Hook Style: {angle['hook_style']} — {hook_desc}
- Lead Speaker (delivers Line 1): {angle['lead_character']}
- Specific Topic / Headline to Riff On: "{topic}"
- Recently Covered Episodes (DO NOT REPEAT THESE JOKES OR ENDINGS): {avoid_str}
- Target SEO Keywords: {seo_kw}

Make the interaction feel genuinely human, effortlessly cool, and unpredictably funny—include at least one crisp 2-6 word deadpan reaction beat and 1-2 motivated physical `action` cues. Return strict JSON only."""

    data, backend = ROUTER.generate_json(
        system_prompt=sys_p,
        user_prompt=user_prompt,
        operation=f"write_{episode_type}_cand_{candidate_num}",
        temperature=0.98,
    )
    if isinstance(data, dict) and data.get("lines"):
        meta = {**angle, "topic": topic, "episode_type": episode_type, "gig_style": gig_style or ""}
        return normalize_script(data, meta), backend
    return None, backend


def _pick_seed_candidate(
    angle: Dict[str, str],
    used_titles: List[str],
    episode_type: str = "couch",
    gig_style: Optional[str] = None,
) -> Dict[str, Any]:
    """Select an unused high-craft pilot script or band song matching genre/gig_style if offline."""
    bank = SEED_BAND_SONGS if episode_type == "band_gig" else SEED_SCRIPTS
    pool = [s for s in bank if s["title"] not in used_titles]
    if not pool:
        pool = list(bank)

    if episode_type == "band_gig" and gig_style:
        style_matches = [s for s in pool if s.get("gig_style") == gig_style]
        chosen = random.choice(style_matches if style_matches else pool)
        copied = json.loads(json.dumps(chosen))
        copied["gig_style"] = gig_style
        copied["episode_type"] = "band_gig"
        return copied

    exact = [s for s in pool if s["genre"] == angle["genre"] or s["flavor"] == angle["flavor"]]
    chosen = random.choice(exact if exact else pool)
    return json.loads(json.dumps(chosen))


def _llm_judge_tournament(candidates: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Ask LLM Roast-Judge to compare all 3 candidates head-to-head and pick the genuinely funniest one."""
    compact = []
    for idx, c in enumerate(candidates, start=1):
        dialogue = "\n".join(f"  {l['speaker']}: {l['text']}" for l in c["lines"])
        compact.append(
            f"=== CANDIDATE {idx}: {c['title']} ({c['genre']} / {c['flavor']}) ===\n{dialogue}\nTitle SEO: {c['seo']['title']}"
        )

    system_prompt = """You are a brutally honest comedy showrunner (Adult Swim / Smiling Friends / stand-up roast comic + viral Shorts director for ages 18-25).
You are judging 3 candidate scripts head-to-head. Only the FUNNIEST, COOLEST, most HUMAN-SOUNDING one gets produced.
Be ruthless:
- Punish corny AI-sounding tweets, polite robotic A-B-C turn-taking, catchphrase spam ('Bro...' every line), or lazy recycled endings ('haha our rent is high / overdraft fee').
- Reward natural human chemistry (short deadpan reaction beats, 2-on-1 dogpiles, 'Yes-And' spirals, sudden betrayals), hyper-specific bizarre imagery, effortless coolness, and genuine laugh-out-loud surprise.
Return ONLY valid JSON:
{
  "winner_index": 1,
  "evaluations": [
    {
      "candidate_index": 1,
      "hook_punch": 8.5,
      "laugh_density": 8.8,
      "banter_chemistry": 9.0,
      "dark_wit_originality": 8.7,
      "loop_retention": 8.2,
      "seo_virality": 8.0,
      "monetization_safety": 9.5,
      "roast_verdict": "Sharp 1-2 sentence showrunner verdict explaining why this hits or flops."
    }
  ]
}"""

    user_prompt = "Judge these 3 candidates head-to-head and rank them honestly:\n\n" + "\n\n".join(compact)
    res, _ = ROUTER.generate_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        operation="judge_tournament",
        temperature=0.35,
    )
    if isinstance(res, dict) and isinstance(res.get("evaluations"), list):
        return res
    return None


def _build_local_roast_verdict(script: Dict[str, Any], scores: Dict[str, float], rank: int) -> str:
    strongest = max(
        ((k, v) for k, v in scores.items() if k != "monetization_safety"),
        key=lambda x: x[1],
    )[0].replace("_", " ")
    weakest = min(
        ((k, v) for k, v in scores.items() if k != "monetization_safety"),
        key=lambda x: x[1],
    )[0].replace("_", " ")
    if rank == 1:
        return (
            f"WINNER: Crushes on {strongest} ({scores[strongest.replace(' ', '_')]:.1f}/10) with sharp "
            f"{script['flavor'].replace('_', ' ')} energy across all 3 friends. Tightest rewatch loop."
        )
    return (
        f"Runner-up #{rank}: Solid {strongest}, but edged out on {weakest} "
        f"({scores[weakest.replace(' ', '_')]:.1f}/10) in head-to-head Shorts retention pacing."
    )


def run_comedy_tournament(
    slot_key: Optional[str] = None,
    scheduled_for: Optional[str] = None,
    custom_topic: Optional[str] = None,
    episode_type: str = "couch",
    gig_style: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate 3 diverse candidates (couch banter OR live band roast song), judge head-to-head, and crown Winner #1."""
    init_db()
    now = utc_now()
    slot_key = slot_key or datetime.now(timezone.utc).strftime("slot_%Y%m%d_%H%M%S")
    scheduled_for = scheduled_for or now
    if episode_type == "band_gig" and not gig_style:
        gig_style = random.choice(list(GIG_SETS.keys()))

    genome = get_active_genome()
    topics = harvest_band_gig_trends(limit=9) if episode_type == "band_gig" else harvest_live_topics(limit=9)
    angles = select_three_distinct_angles()

    # Check recently crowned winner titles so offline fallback never repeats a winning script/song back-to-back
    with get_conn() as conn:
        recent_rows = conn.execute(
            "SELECT title FROM candidates WHERE is_winner = 1 ORDER BY id DESC LIMIT 12"
        ).fetchall()
    used_titles = [r["title"] for r in recent_rows]

    generated: List[Dict[str, Any]] = []
    backends: List[str] = []

    for idx in range(3):
        angle = angles[idx]
        topic_seed = custom_topic if (custom_topic and idx == 0) else topics[idx % len(topics)]["topic"]
        if custom_topic and idx > 0:
            twists = [
                f"{custom_topic} (angle: unhinged hypothetical escalation)",
                f"{custom_topic} (angle: ruthless friend roast + dark twist)",
            ]
            topic_seed = twists[idx - 1]

        script, backend = _generate_single_candidate_llm(
            angle,
            topic_seed,
            genome,
            idx + 1,
            episode_type=episode_type,
            gig_style=gig_style,
            recent_titles=used_titles,
        )
        if script is None:
            script = _pick_seed_candidate(angle, used_titles, episode_type=episode_type, gig_style=gig_style)
            used_titles.append(script["title"])
            backend = "local_seed"
        generated.append(script)
        backends.append(backend)

    # Phase 2: Judge all 3 candidates (deterministic + LLM roast judge blend)
    det_results = [deterministic_score_candidate(c) for c in generated]
    llm_judge = _llm_judge_tournament(generated) if any(b != "local_seed" for b in backends) else None

    eval_by_idx: Dict[int, Dict[str, Any]] = {}
    if llm_judge:
        for ev in llm_judge.get("evaluations", []):
            try:
                eval_by_idx[int(ev["candidate_index"])] = ev
            except Exception:
                continue

    scored_candidates: List[Dict[str, Any]] = []
    for i, script in enumerate(generated):
        det_scores, det_notes = det_results[i]
        ev = eval_by_idx.get(i + 1)
        if ev:
            merged_scores: Dict[str, float] = {}
            for k, dv in det_scores.items():
                if k == "monetization_safety":
                    merged_scores[k] = min(dv, float(ev.get(k, dv)))
                else:
                    lv = float(ev.get(k, dv))
                    merged_scores[k] = round(0.35 * dv + 0.65 * max(0.0, min(10.0, lv)), 2)
            roast = str(ev.get("roast_verdict", "")).strip()
        else:
            # Add tiny natural tie-breaker jitter so deterministic seed scores clearly separate
            merged_scores = dict(det_scores)
            roast = ""

        total = compute_weighted_total(merged_scores)
        scored_candidates.append(
            {
                "candidate_index": i + 1,
                "script": script,
                "scores": merged_scores,
                "total_score": total,
                "judge_roast": roast,
                "notes": det_notes,
                "llm_backend": backends[i],
            }
        )

    # Rank descending by total_score, preferring fresh live-LLM topical scripts over static local_seed fallbacks
    ranked = sorted(
        scored_candidates,
        key=lambda x: (1 if (x["llm_backend"] != "local_seed" and x["total_score"] >= 65.0) else 0, x["total_score"]),
        reverse=True,
    )
    winner_idx = ranked[0]["candidate_index"]
    for rank_pos, item in enumerate(ranked, start=1):
        if not item["judge_roast"]:
            item["judge_roast"] = _build_local_roast_verdict(item["script"], item["scores"], rank_pos)

    # Persist slot & all 3 candidates
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO slots (slot_key, scheduled_for, status, trend_topic, episode_type, gig_style, created_at, updated_at)
            VALUES (?, ?, 'staged', ?, ?, ?, ?, ?)
            """,
            (slot_key, scheduled_for, custom_topic or topics[0]["topic"], episode_type, gig_style, now, now),
        )
        slot_id = cur.lastrowid

        winner_candidate_id = None
        saved_candidates = []
        for item in scored_candidates:
            s = item["script"]
            is_win = 1 if item["candidate_index"] == winner_idx else 0
            c_cur = conn.execute(
                """
                INSERT INTO candidates (
                    slot_id, candidate_index, title, episode_type, gig_style, genre, flavor, hook_style, lead_character,
                    topic, script_json, seo_json, scores_json, total_score, judge_roast,
                    is_winner, llm_backend, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    slot_id,
                    item["candidate_index"],
                    s["title"],
                    s.get("episode_type", episode_type),
                    s.get("gig_style", gig_style),
                    s["genre"],
                    s["flavor"],
                    s["hook_style"],
                    s["lead_character"],
                    s["topic"],
                    json.dumps(s["lines"]),
                    json.dumps(s["seo"]),
                    json.dumps(item["scores"]),
                    item["total_score"],
                    item["judge_roast"],
                    is_win,
                    item["llm_backend"],
                    now,
                ),
            )
            cid = c_cur.lastrowid
            if is_win:
                winner_candidate_id = cid
            saved_candidates.append(
                {
                    "id": cid,
                    "candidate_index": item["candidate_index"],
                    "title": s["title"],
                    "episode_type": s.get("episode_type", episode_type),
                    "gig_style": s.get("gig_style", gig_style),
                    "genre": s["genre"],
                    "flavor": s["flavor"],
                    "hook_style": s["hook_style"],
                    "lead_character": s["lead_character"],
                    "total_score": item["total_score"],
                    "scores": item["scores"],
                    "judge_roast": item["judge_roast"],
                    "is_winner": bool(is_win),
                    "llm_backend": item["llm_backend"],
                    "lines": s["lines"],
                    "seo": s["seo"],
                }
            )

        conn.execute(
            "UPDATE slots SET winner_candidate_id = ?, updated_at = ? WHERE id = ?",
            (winner_candidate_id, utc_now(), slot_id),
        )

    return {
        "slot_id": slot_id,
        "slot_key": slot_key,
        "scheduled_for": scheduled_for,
        "winner_candidate_id": winner_candidate_id,
        "candidates": saved_candidates,
    }
