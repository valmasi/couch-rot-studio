"""Conversational Speech Humanizer: shapes text for natural human prosody, breath pauses, and clean TTS pronunciation."""

from __future__ import annotations

import re
import zlib

# Explicit pronunciations for terms TTS models commonly spell out robotically or mangle
PRONUNCIATION_MAP = [
    (r"\bA-M\b", "A.M."),
    (r"\bP-M\b", "P.M."),
    (r"\bL-A\b", "L.A."),
    (r"\bA-I\b", "A.I."),
    (r"\bAI\b", "A.I."),
    (r"\bCEO\b", "C.E.O."),
    (r"\bCEOs\b", "C.E.O.s"),
    (r"\bPS5\b", "PlayStation 5"),
    (r"\bNPC\b", "N.P.C."),
    (r"\bNPCs\b", "N.P.C.s"),
    (r"\bPOV:\s*", "Point of view: "),
    (r"\bPOV\b", "point of view"),
    (r"\b300MG\b", "three hundred milligrams"),
    (r"\bMG\b", "milligrams"),
    (r"\bSKÖRPSE\b", "Skorpse"),
    (r"\bBLÅHAJ\b", "Blah-high"),
    (r"\bIKEA\b", "Eye-kee-ah"),
    (r"\bFICO\b", "Fye-koh"),
    (r"\bCO2\b", "C.O. two"),
    (r"\bJPEGs\b", "jay-pegs"),
    (r"\bJPEG\b", "jay-peg"),
    (r"\bwifi\b", "why-fye"),
    (r"\bWi-Fi\b", "why-fye"),
    (r"\bChatGPT\b", "Chat G.P.T."),
    (r"\bTikTok\b", "Tick Tock"),
    (r"\bTrader Joe'?s\b", "Trader Joe's"),
    (r"\bMcDonald'?s\b", "McDonald's"),
]

# Stiff formal phrases -> natural spoken contractions so 20-something friends sound human
CONTRACTION_MAP = [
    (r"\bdo not\b", "don't"),
    (r"\bcannot\b", "can't"),
    (r"\bwill not\b", "won't"),
    (r"\bshould not\b", "shouldn't"),
    (r"\bwould not\b", "wouldn't"),
    (r"\bcould not\b", "couldn't"),
    (r"\bit is\b", "it's"),
    (r"\bthat is\b", "that's"),
    (r"\bthere is\b", "there's"),
    (r"\bwhat is\b", "what's"),
    (r"\byou are\b", "you're"),
    (r"\bwe are\b", "we're"),
    (r"\bthey are\b", "they're"),
    (r"\bI am\b", "I'm"),
]


def _expand_currency(match: re.Match) -> str:
    sign = "negative " if match.group(1) == "-" else ""
    dollars = match.group(2).replace(",", "")
    cents = match.group(3)
    if cents and cents != "00":
        return f"{sign}{dollars} dollars and {int(cents)} cents"
    return f"{sign}{dollars} bucks"


_KEEP_CAP_STARTS = (
    "I ",
    "I'",
    "Jax",
    "Zoe",
    "Milo",
    "A.I.",
    "C.E.O.",
    "FEMA",
    "NASA",
    "IKEA",
    "Emperor",
    "Tick Tock",
    "Trader Joe",
    "McDonald",
    "Honda",
    "London",
    "Britain",
    "British",
    "University",
    "PlayStation",
)


def _lc_lead(s: str) -> str:
    if not s or s.startswith(_KEEP_CAP_STARTS):
        return s
    first_word = s.split()[0]
    if len(first_word) > 1 and any(ch.isupper() for ch in first_word[1:]):
        return s
    return f"{s[0].lower()}{s[1:]}"


def _inject_milo_nervous_laughs(s: str, emotion: str) -> str:
    """
    Give Milo his signature upbeat, energetic, nervously-laughing British comedian delivery!
    - Uses ear-verified spaced laugh tokens ('Ha ha!', ', ha ha, ', 'Ha ha ha,') that Pocket-TTS
      stuart_bell renders as genuine bubbly nervous chuckles (never collapsed sighs or harsh grunts!).
    - Inserts crisp nervous chuckles AS he speaks (mid-sentence clause breaks, playful openers, and
      cheeky trailing giggles) across a 5-way deterministic CRC spread so he never repeats himself.
    - Lifts flat trailing periods into bright comedic exclamation energy so his pitch rises on punchlines!
    """
    words = s.split()
    if len(words) < 3:
        return s.rstrip(".") + "!" if not s.endswith(("!", "?")) else s

    low = s.lower()
    already_laughs = any(tok in low for tok in ("ha ha", "haha", "hehe"))
    variant = zlib.crc32(s.encode("utf-8")) % 5

    if not already_laughs:
        if len(words) <= 5:
            # Crisp upbeat short quip with a quick cheeky chuckle
            if not low.startswith(("oh ", "no ", "yes")):
                s = f"Ha ha! {s}"
        elif variant == 0:
            # Mid-sentence nervous chuckle right as he speaks (first clause break)
            inserted = False
            for sep_pat, repl_fn in [
                (r"([.?!])\s+([A-Z])", lambda m: f"! Ha ha, {m.group(2)}"),
                (r",\s+([a-zA-Z])", lambda m: f", ha ha, {m.group(1)}"),
            ]:
                new_s, n_sub = re.subn(sep_pat, repl_fn, s, count=1)
                if n_sub > 0:
                    s = new_s
                    inserted = True
                    break
            if not inserted:
                s = f"Ha ha! {s}"
        elif variant == 1:
            # Bright three-beat nervous chuckle right between sentences/clauses!
            if ". " in s:
                head, tail = s.split(". ", 1)
                s = f"{head}! Ha ha ha, {_lc_lead(tail)}"
            elif ", " in s:
                head, tail = s.split(", ", 1)
                s = f"{head}, ha ha, {tail}"
            else:
                s = f"Ha ha ha! {s}"
        elif variant == 2:
            # Nervous chuckle right before the final clause / punchline!
            if ", " in s:
                head, tail = s.rsplit(", ", 1)
                s = f"{head}, ha ha, {tail}"
            elif ". " in s:
                head, tail = s.rsplit(". ", 1)
                s = f"{head}! Ha ha, {_lc_lead(tail)}"
            else:
                s = f"Ha ha! {s}"
        elif variant == 3:
            # Energetic upbeat laugh lead-in (never doubles up 'Wait')
            if low.startswith(("wait", "look", "honestly")):
                s = f"Ha ha! {s}"
            else:
                s = f"Ha ha! Wait, {_lc_lead(s)}"
        else:
            # Mid-sentence giggle OR cheeky trailing nervous laugh after an absurd confession!
            if ", " in s:
                head, tail = s.split(", ", 1)
                s = f"{head}, ha ha, {tail}"
            elif ". " in s:
                head, tail = s.split(". ", 1)
                s = f"{head}! {tail.rstrip('.')}! Ha ha!"
            else:
                s = f"{s.rstrip('.')}! Ha ha!"

    # Uplift flat gloomy sentence-ending periods into bright upbeat comedic exclamation cadence!
    if not s.endswith(("!", "?")):
        s = s.rstrip(".") + "!"
    return s


def humanize_spoken_text(
    text: str,
    emotion: str = "neutral",
    is_singing: bool = False,
    speaker: str = "",
) -> str:
    """
    Transform raw script text into natural, human-sounding TTS input while leaving
    the original display text untouched for on-screen kinetic subtitles.
    """
    s = (text or "").strip()
    if not s:
        return s

    # 1. Expand currency like -$14.82 or $2,400 cleanly
    s = re.sub(r"(-?)\$(\d[\d,]*)(?:\.(\d{2}))?", _expand_currency, s)

    # 2. Apply natural contractions (case-preserving for sentence start)
    for pat, repl in CONTRACTION_MAP:
        s = re.sub(pat, repl, s)

    # 3. Fix acronyms & brand names so neural TTS never spells or clips them
    for pat, repl in PRONUNCIATION_MAP:
        s = re.sub(pat, repl, s, flags=re.IGNORECASE if pat.lower() == r"\bwifi\b" else 0)

    # 4. Normalize shouting ALL-CAPS blocks to natural sentence-case so neural actors inflect organically
    def _normalize_caps(m: re.Match) -> str:
        w = m.group(0)
        if w in {"A.I.", "A.M.", "P.M.", "L.A.", "C.E.O.", "N.P.C."}:
            return w
        return w.lower() if m.start() > 0 else w.capitalize()

    s = re.sub(r"\b[A-Z]{4,}\b", _normalize_caps, s)

    # 5. Shape em-dashes and expressive pauses cleanly for natural human breath cadence
    s = s.replace("—", ", ")
    s = re.sub(r"\s*\.\.\.\s*", "... ", s)

    # 6. Natural human breath commas + Milo's signature uplifted British nervous-laugh cadence!
    spk_up = (speaker or "").upper().strip()
    if not is_singing:
        s = re.sub(r"^(Honestly|Statistically|Realistically|Wait|Hold on|Bro|Listen|Look|See)\s+(?=[a-zA-Z])", r"\1, ", s)
        if spk_up == "MILO":
            s = _inject_milo_nervous_laughs(s, emotion)
        elif emotion in {"unhinged", "angry"} and not s.endswith(("!", "?")):
            s = s.rstrip(".") + "!"
    else:
        # Keep lyric punctuation energetic so flow-matching delivery punches rhythmically
        if not s.endswith(("!", "?", ".")):
            s = s + "!"

    s = re.sub(r"\s{2,}", " ", s).strip()
    return s
