# COUCH ROT Studio — Autonomous Dark-Comedy YouTube Shorts Factory

> **"Three friends. Zero survival instincts. Three unhinged drops a day."**

An ultra-lean (**$0–$1/mo**), fully autonomous 2D-animated YouTube Shorts & TikTok studio built for the **18–25 dark-comedy audience**. **3 times every day** (`10:00` Couch Banter, `16:00` Rotating Live Band Gig Song across 3 unique concert stages, `22:00` Couch Banter), the studio:

1. **Harvests live trends** (Google Trends, Reddit weird news/TIL, dark science/history) + samples 3 distinct comedy angles via **Thompson Sampling Multi-Armed Bandits**.
2. **Writes 3 competing candidate scripts** across rotating comedy flavors (*Smart Unhinged*, *Maximum Chaos / Absurdist*, *Deadpan & Razor-Sharp*) and 8 smart genres.
3. **Runs a ruthless 7-dimension Comedy Judge + Monetization Safety Filter** to crown Candidate #1 (while keeping #2 and #3 one-click overridable in the local dashboard).
4. **Renders a broadcast-grade 1080×1920 30fps animated MP4 Short for $0.00**:
   - Illustrated 2D cast (**Jax**, **Milo**, **Zoe**) on a 3 AM neon apartment couch
   - Free neural voices (`edge-tts`) with emotion-driven pitch/rate modulation, tight interruption overlaps, and stereo couch panning
   - Live audio-RMS **cel-shaded mouth animation**, active-speaker bounce/squash-stretch, comic emotion FX, dynamic wide/close-up camera cuts, SFX screen shake, Neo-Brutalist cutaway gag cards, and Gen-Z kinetic word-by-word subtitles
   - Pure-NumPy procedural comedy SFX (`boom`, `scratch`, `sting`, `bleep`, `rimshot`, `pop`, `crickets`) + copyright-free late-night lo-fi bed
5. **Self-Improves Continuously**: Tracks YouTube Analytics (scroll-stop rate, >100% loop retention, shares, comments, search impressions), updates Bandit probabilities, and evolves its own **Prompt DNA + SEO keyword pool** across generations.

---

## Quick Start

```powershell
cd C:\Users\siral\.gemini\antigravity\scratch\couch-rot-studio
.\.venv\Scripts\python.exe cli.py dashboard
```
Open **http://127.0.0.1:8787** in your browser!

### Useful CLI Commands
```powershell
# Generate a 3-candidate tournament & render the winning Short right now
.\.venv\Scripts\python.exe cli.py generate

# Generate around a specific topic or breaking news headline
.\.venv\Scripts\python.exe cli.py generate --topic "AI replacing entry-level jobs"

# Run the 3-Shorts/day (10:00 Couch, 16:00 Rotating Band Gig, 22:00 Couch) autonomous background daemon
.\.venv\Scripts\python.exe cli.py schedule

# Trigger a Self-Improving Agent evolution cycle
.\.venv\Scripts\python.exe cli.py evolve --simulate

# Connect YouTube OAuth (after placing data/client_secrets.json)
.\.venv\Scripts\python.exe cli.py auth-youtube

# Connect TikTok OAuth once for 100% hands-free auto-posting on every run
.\.venv\Scripts\python.exe cli.py auth-tiktok

# Post a specific slot's rendered Short to TikTok on demand
.\.venv\Scripts\python.exe cli.py post-tiktok --slot 1
```

### Hands-Free TikTok Auto-Posting (Zero Clicks Per Run)
Every scheduled 2-hour run (and every manual `generate` run when `TIKTOK_AUTO_POST=true`) automatically publishes the winning rendered `short.mp4` to TikTok with TikTok-native captions & hashtags, plus an automatic **30-minute retry sweep** for any transient network errors:
1. **Option A — Official TikTok Content Posting API v2 (`direct` or `inbox`, `$0/mo`):**
   - Create a free app at [developers.tiktok.com](https://developers.tiktok.com/) and enable **Login Kit** + **Content Posting API** (`video.publish`, `video.upload`).
   - Add Redirect URI `http://127.0.0.1:8787/api/tiktok/oauth/callback`.
   - Paste your **Client Key** & **Client Secret** in the Dashboard **Settings** tab (or `.env`) and click **Connect TikTok Account (OAuth)** once. Refresh tokens renew automatically for up to 365 days.
2. **Option B — Zero-Audit Webhook Bridge (`webhook`):**
   - Paste any **n8n / Make.com / Zapier / Upload-Post** webhook URL in Settings. Every run automatically POSTs `multipart/form-data` with the final `short.mp4`, formatted TikTok caption, title, and tags.

### Budget Breakdown (3 Videos/Day = 90 Published Videos/Month, 270 Candidates/Month)
| Mode | LLM Cost | Voice & Band Music | 2D Video Render | Monthly Total |
| :--- | :--- | :--- | :--- | :--- |
| **100% Free Local-First (Ollama)** | `$0.00` | `$0.00` (`edge-tts` + procedural DSP) | `$0.00` (local FFmpeg/Pillow) | **`$0.00/mo`** |
| **Ultra-Lean Cloud (Gemini 2.5 Flash)** | `~$0.20 – $0.80` | `$0.00` (`edge-tts` + procedural DSP) | `$0.00` (local FFmpeg/Pillow) | **`<$1/mo`** |

### Enable 24/7 Auto-Start on Windows
```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_windows_schedule.ps1
```
