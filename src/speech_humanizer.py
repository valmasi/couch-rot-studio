"""Conversational Speech Humanizer: shapes text for natural human prosody, breath pauses, and clean TTS pronunciation."""

from __future__ import annotations

import re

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


def humanize_spoken_text(text: str, emotion: str = "neutral", is_singing: bool = False) -> str:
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

    # 4. Preserve ALL-CAPS emphasis words for expressive neural actors (only normalize weird >10-char blocks)
    def _preserve_expressive_caps(m: re.Match) -> str:
        w = m.group(0)
        if w in {"A.I.", "A.M.", "P.M.", "L.A.", "C.E.O.", "N.P.C.", "WHY", "STILL", "WORSE", "ZERO", "NEVER", "NOT", "ALL", "WAIT"}:
            return w
        if len(w) <= 8 and emotion in {"angry", "shocked", "unhinged", "laughing"}:
            return w
        return w.capitalize()

    s = re.sub(r"\b[A-Z]{4,}\b", _preserve_expressive_caps, s)

    # 5. Shape em-dashes and expressive pauses without flattening exclamation energy!
    s = s.replace("—", " — ")
    s = re.sub(r"\s*\.\.\.\s*", "... ", s)

    # 6. Natural human energy cues (conversational breath commas + genuine chuckle lead-in on laughing lines)
    if not is_singing:
        s = re.sub(r"^(Honestly|Statistically|Realistically|Wait|Hold on|Bro|Listen|Look|See)\s+(?=[a-zA-Z])", r"\1, ", s)
        low_s = s.lower()
        if emotion == "laughing" and not low_s.startswith(("ha", "lol", "oh ", "okay", "bro", "wait")):
            s = f"Haha, {s[0].lower()}{s[1:]}" if len(s) > 2 and not s.startswith(("I ", "I'")) else f"Haha, {s}"
        elif emotion in {"unhinged", "angry"} and not s.endswith(("!", "?")):
            s = s.rstrip(".") + "!"

    s = re.sub(r"\s{2,}", " ", s).strip()
    return s
