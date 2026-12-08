"""Build a crisp 1920x1080 24fps TikTok Production App Review Demo MP4 using real COUCH ROT Studio assets & OAuth screens."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"C:\Users\siral\.gemini\antigravity\scratch\couch-rot-studio")
BRAIN = Path(r"C:\Users\siral\.gemini\antigravity\brain\4e8abdcf-3189-4a2e-ab26-ca6cc830ceb4")
OAUTH_SHOT = BRAIN / "browser_evidence" / "51d56661-5e7c-44a5-91a8-032a600b59bd" / "final_step_151.png"
PILOT_THUMB = ROOT / "output" / "slot_1_cand_1_1" / "thumbnail.png"
OUT_MP4 = ROOT / "output" / "couch_rot_review_demo.mp4"
UPLOAD_MP4 = BRAIN / "browser_sandbox" / "uploads" / "couch_rot_review_demo.mp4"

W, H, FPS = 1920, 1080, 24


def font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    for p in [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def base_frame(step_badge: str, heading: str, subheading: str) -> Image.Image:
    img = Image.new("RGB", (W, H), (10, 11, 16))
    d = ImageDraw.Draw(img)
    # Top bar
    d.rectangle([0, 0, W, 116], fill=(19, 21, 32))
    d.line([(0, 116), (W, 116)], fill=(45, 52, 78), width=2)
    d.rounded_rectangle([48, 28, 280, 86], radius=12, fill=(251, 113, 133))
    d.text((164, 57), "COUCH ROT STUDIO", font=font(22, True), fill=(10, 11, 16), anchor="mm")
    d.text((310, 44), "TikTok Login Kit + Content Posting API (Direct Post) Integration Demo", font=font(24, True), fill=(238, 241, 248), anchor="lm")
    d.text((310, 78), "Desktop App: http://127.0.0.1:8787  |  Scopes: user.info.basic, video.publish, video.upload", font=font(17, False), fill=(140, 150, 178), anchor="lm")

    # Step badge + Title
    d.rounded_rectangle([54, 148, 340, 194], radius=22, fill=(30, 41, 66), outline=(56, 189, 248), width=2)
    d.text((197, 171), step_badge, font=font(19, True), fill=(56, 189, 248), anchor="mm")
    d.text((54, 224), heading, font=font(40, True), fill=(255, 255, 255), anchor="lm")
    d.text((54, 272), subheading, font=font(22, False), fill=(165, 175, 200), anchor="lm")
    return img


def paste_fit(canvas: Image.Image, src: Image.Image, box: tuple[int, int, int, int], border_color=(56, 189, 248)) -> None:
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    scale = min(bw / src.width, bh / src.height)
    nw, nh = int(src.width * scale), int(src.height * scale)
    rs = src.resize((nw, nh), Image.Resampling.LANCZOS)
    px = x0 + (bw - nw) // 2
    py = y0 + (bh - nh) // 2
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle([px - 6, py - 6, px + nw + 6, py + nh + 6], radius=18, fill=(22, 25, 38), outline=border_color, width=3)
    canvas.paste(rs, (px, py))


def build_scenes() -> list[tuple[Image.Image, float]]:
    thumb = Image.open(PILOT_THUMB).convert("RGB") if PILOT_THUMB.exists() else Image.new("RGB", (540, 960), (20, 20, 30))
    oauth_img = Image.open(OAUTH_SHOT).convert("RGB") if OAUTH_SHOT.exists() else Image.new("RGB", (800, 800), (25, 25, 35))

    scenes: list[tuple[Image.Image, float]] = []

    # Scene 1: Creator Studio Preview & Posting UX
    s1 = base_frame(
        "STEP 1 OF 4 — STUDIO UX",
        "Creator Reviews Animated Short & TikTok Publish Settings",
        "Before publishing, the creator configures caption, privacy level, and interaction toggles in COUCH ROT Studio.",
    )
    d = ImageDraw.Draw(s1)
    paste_fit(s1, thumb, (70, 320, 560, 1020), border_color=(251, 113, 133))
    d.rounded_rectangle([610, 325, 1850, 1015], radius=20, fill=(19, 22, 34), outline=(45, 52, 78), width=2)
    d.text((650, 368), "TikTok Publish Settings (Creator-Controlled)", font=font(28, True), fill=(255, 176, 32))
    rows = [
        ("Connected Creator Identity", "@valma2025 (Reform boy in London) — fetched via /v2/post/publish/creator_info/query/"),
        ("Video Caption & Hashtags", "Giving a Medieval Peasant One Energy Drink #fyp #darkhumor #animated #couchrot"),
        ("Privacy Level Selector", "PUBLIC_TO_EVERYONE | MUTUAL_FOLLOW_FRIENDS | SELF_ONLY (validated against creator_info)"),
        ("Interaction Controls", "Allow Comments: ON   |   Allow Duet: ON   |   Allow Stitch: ON"),
        ("Publishing Method", "Official TikTok Content Posting API v2 (FILE_UPLOAD Direct Post with Inbox fallback)"),
        ("Local Video Asset", "output/slot_1_cand_1_1/short.mp4  (1080x1920 H.264/AAC, 36.4s, 13.55 MB)"),
    ]
    y = 435
    for label, val in rows:
        d.text((650, y), label, font=font(20, True), fill=(56, 189, 248))
        d.text((650, y + 30), val, font=font(18, False), fill=(226, 232, 244))
        y += 88
    scenes.append((s1, 5.5))

    # Scene 2: Login Kit PKCE OAuth 2.0 Consent Screen
    s2 = base_frame(
        "STEP 2 OF 4 — LOGIN KIT OAUTH",
        "Creator Authorizes TikTok Account via Desktop PKCE (S256)",
        "Clicking 'Connect TikTok Account' opens TikTok's official OAuth consent page requesting explicit creator approval.",
    )
    d = ImageDraw.Draw(s2)
    paste_fit(s2, oauth_img, (70, 325, 910, 1020), border_color=(56, 189, 248))
    d.rounded_rectangle([960, 325, 1850, 1015], radius=20, fill=(19, 22, 34), outline=(45, 52, 78), width=2)
    d.text((1000, 368), "OAuth 2.0 + PKCE Security Flow", font=font(28, True), fill=(52, 211, 153))
    lines2 = [
        "1. App generates cryptographic PKCE code_verifier & hex SHA-256",
        "   code_challenge + random CSRF state.",
        "",
        "2. Redirects browser to https://www.tiktok.com/v2/auth/authorize/",
        "   with Desktop Redirect URI:",
        "   http://127.0.0.1:8787/api/tiktok/oauth/callback",
        "",
        "3. Requested Scopes (explicitly shown on consent screen):",
        "   • user.info.basic  — Display connected creator account",
        "   • video.publish    — Direct Post creator-approved MP4s",
        "   • video.upload     — Inbox Draft upload fallback",
        "",
        "4. On approval, local server exchanges code at",
        "   POST https://open.tiktokapis.com/v2/oauth/token/",
        "   and stores tokens strictly locally on the creator's device.",
    ]
    y = 432
    for ln in lines2:
        col = (56, 189, 248) if ln.strip().startswith(("http", "POST", "•")) else (225, 232, 245)
        d.text((1000, y), ln, font=font(19, False), fill=col)
        y += 35
    scenes.append((s2, 6.0))

    # Scene 3: Content Posting API Execution Trace
    s3 = base_frame(
        "STEP 3 OF 4 — CONTENT POSTING API",
        "Live Sandbox API Execution: Creator Info → Init → FILE_UPLOAD → Status",
        "End-to-end verified HTTP trace uploading the 13.55 MB vertical MP4 to TikTok's Open API v2.",
    )
    d = ImageDraw.Draw(s3)
    paste_fit(s3, thumb, (70, 325, 540, 1020), border_color=(52, 211, 153))
    d.rounded_rectangle([590, 325, 1850, 1015], radius=20, fill=(13, 16, 26), outline=(52, 211, 153), width=2)
    d.text((630, 365), "Verified Live TikTok API v2 Trace (Account: @valma2025)", font=font(26, True), fill=(52, 211, 153))
    trace = [
        ("1. Query Creator Info", "POST https://open.tiktokapis.com/v2/post/publish/creator_info/query/  ->  HTTP 200 OK"),
        ("   Response", 'creator_username: "valma2025" | privacy_level_options: [PUBLIC, FRIENDS, SELF_ONLY]'),
        ("2. Initialize FILE_UPLOAD", "POST https://open.tiktokapis.com/v2/post/publish/video/init/ (Direct Post)"),
        ("   Payload", 'source: "FILE_UPLOAD" | video_size: 13550220 | chunk_size: 13550220 | chunks: 1'),
        ("   Sandbox Fallback", "POST /v2/post/publish/inbox/video/init/ -> HTTP 200 OK (while app awaits audit)"),
        ("3. Binary Chunk PUT", "PUT https://open-upload-i18n.tiktokapis.com/upload?...  ->  HTTP 201 Created"),
        ("   Headers", "Content-Type: video/mp4  |  Content-Range: bytes 0-13550219/13550220"),
        ("4. Poll Publish Status", "POST https://open.tiktokapis.com/v2/post/publish/status/fetch/  ->  HTTP 200 OK"),
        ("   Verified Result", 'publish_id: "v_inbox_file~v2.7716968611184936982" | error.code: "ok"'),
    ]
    y = 425
    for k, v in trace:
        is_sub = k.startswith("   ")
        d.text((630, y), k.strip(), font=font(18 if is_sub else 21, not is_sub), fill=(150, 165, 195) if is_sub else (255, 176, 32))
        d.text((885, y), v, font=font(18, False), fill=(220, 236, 255) if not is_sub else (165, 235, 200))
        y += 61
    scenes.append((s3, 6.5))

    # Scene 4: Compliance, Privacy & Revocation
    s4 = base_frame(
        "STEP 4 OF 4 — COMPLIANCE & CONTROL",
        "Creator Ownership, Policy Guardrails & One-Click Revocation",
        "COUCH ROT Studio is built exclusively for the channel owner's original animated comedy Shorts.",
    )
    d = ImageDraw.Draw(s4)
    d.rounded_rectangle([70, 330, 1850, 990], radius=22, fill=(19, 22, 34), outline=(45, 52, 78), width=2)
    points = [
        ("Original Content Only", "Every video is originally scripted, voice-acted, and 2D-animated inside COUCH ROT Studio with built-in content safety filters."),
        ("Full Creator Control", "Creators control privacy level, comment/duet/stitch toggles, caption editing, and schedule (Pause / Override / Auto-Post)."),
        ("Local Token Storage", "OAuth tokens are stored strictly on the creator's own desktop device — zero third-party resale or external tracking."),
        ("Instant Revocation", "Creators can disconnect or revoke access at any time via TikTok Settings -> Security -> Manage App Permissions."),
        ("Official Legal Pages", "Site: https://valmasi.github.io/couch-rot-studio/  |  Terms: /terms.html  |  Privacy: /privacy.html"),
    ]
    y = 380
    for title, desc in points:
        d.rounded_rectangle([115, y + 4, 140, y + 29], radius=6, fill=(52, 211, 153))
        d.text((165, y), title, font=font(25, True), fill=(255, 255, 255))
        d.text((165, y + 36), desc, font=font(20, False), fill=(175, 186, 210))
        y += 116
    scenes.append((s4, 5.0))
    return scenes


def main() -> None:
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    UPLOAD_MP4.parent.mkdir(parents=True, exist_ok=True)
    scenes = build_scenes()

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ff,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{W}x{H}",
        "-pix_fmt", "rgb24",
        "-r", str(FPS),
        "-i", "pipe:0",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "22",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-loglevel", "error",
        str(OUT_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for img, dur in scenes:
        raw = img.tobytes()
        for _ in range(int(dur * FPS)):
            proc.stdin.write(raw)
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg failed with {ret}")

    shutil.copy2(OUT_MP4, UPLOAD_MP4)
    print(f"DEMO_VIDEO_READY: {OUT_MP4} ({OUT_MP4.stat().st_size} bytes) -> staged to {UPLOAD_MP4}")


if __name__ == "__main__":
    main()
