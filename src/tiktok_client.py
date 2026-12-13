"""Hands-free TikTok Auto-Publisher: Official TikTok Content Posting API v2 (PKCE OAuth + Auto-Refresh) & Webhook Bridge."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import secrets
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import httpx

from .config import DATA_DIR, SETTINGS
from .db import get_runtime_setting, utc_now

TIKTOK_AUTH_URL = "https://www.tiktok.com/v2/auth/authorize/"
TIKTOK_TOKEN_URL = "https://open.tiktokapis.com/v2/oauth/token/"
TIKTOK_CREATOR_INFO_URL = "https://open.tiktokapis.com/v2/post/publish/creator_info/query/"
TIKTOK_DIRECT_INIT_URL = "https://open.tiktokapis.com/v2/post/publish/video/init/"
TIKTOK_INBOX_INIT_URL = "https://open.tiktokapis.com/v2/post/publish/inbox/video/init/"
TIKTOK_STATUS_URL = "https://open.tiktokapis.com/v2/post/publish/status/fetch/"
TIKTOK_VIDEO_LIST_URL = "https://open.tiktokapis.com/v2/video/list/"

MIN_CHUNK_BYTES = 5 * 1024 * 1024   # 5 MB
MAX_CHUNK_BYTES = 64 * 1024 * 1024  # 64 MB
DEFAULT_MULTI_CHUNK = 10_000_000    # 10 MB

OAUTH_STATE_FILE = DATA_DIR / "tiktok_oauth_state.json"

# Hard personal-account guardrail: NEVER allow COUCH ROT Studio to link or upload to the user's personal account!
DEFAULT_BLOCKED_TIKTOK_ACCOUNTS = "reform_boy_in_london,reform boy in london,valma2025,-000ziBJMU2IjmeJEquFhBdyIFtwKMctla9L"


class BlockedTikTokAccountError(PermissionError):
    """Raised whenever TikTok OAuth or Upload targets a blocked personal account (e.g. reform_boy_in_london)."""


def format_tiktok_caption(title: str, seo: Dict[str, Any]) -> str:
    """Convert Shorts SEO package into a viral TikTok-native caption + hashtags (<= 2200 chars)."""
    clean_title = re.sub(r"#shorts\b", "", str(seo.get("title") or title), flags=re.IGNORECASE).strip()
    hook_q = str(seo.get("pinned_comment") or "").strip()

    raw_tags: List[str] = ["fyp", "darkhumor", "darkcomedy", "animated", "3am", "couchrot"]
    for t in seo.get("tags") or []:
        slug = re.sub(r"[^a-zA-Z0-9]", "", str(t).lower())
        if slug and slug != "shorts" and slug not in raw_tags:
            raw_tags.append(slug)

    hashtags = " ".join(f"#{t}" for t in raw_tags[:12])
    parts = [clean_title]
    if hook_q:
        parts.append(hook_q)
    parts.append(hashtags)
    caption = "\n".join(p for p in parts if p).strip()
    return caption[:2180]


def compute_tiktok_chunks(video_size: int) -> Tuple[int, int]:
    """Compute TikTok-compliant (chunk_size, total_chunk_count) per official Content Posting API v2 rules."""
    if video_size <= 0:
        raise ValueError("Video file is empty")
    # Any file up to 64 MB (including <5 MB and typical 10-25 MB Shorts) uploads cleanly in 1 single chunk
    if video_size <= MAX_CHUNK_BYTES:
        return video_size, 1
    chunk_size = DEFAULT_MULTI_CHUNK
    total_chunks = max(1, video_size // chunk_size)
    return chunk_size, total_chunks


def iter_video_chunks(video_path: Path, chunk_size: int, total_chunks: int) -> Iterator[Tuple[int, int, bytes]]:
    """Yield (start_byte, end_byte_inclusive, payload) sequentially, absorbing any remainder into the final chunk."""
    total_size = video_path.stat().st_size
    with video_path.open("rb") as fh:
        offset = 0
        for idx in range(total_chunks):
            is_last = idx == total_chunks - 1
            read_len = (total_size - offset) if is_last else chunk_size
            data = fh.read(read_len)
            if not data:
                break
            start = offset
            end = offset + len(data) - 1
            offset += len(data)
            yield start, end, data


class TikTokClient:
    """Official TikTok Content Posting API v2 + Optional Hands-Free Webhook Bridge."""

    def get_config(self) -> Dict[str, Any]:
        auto_str = get_runtime_setting("tiktok_auto_post", "true" if SETTINGS.tiktok_auto_post else "false")
        return {
            "auto_post": str(auto_str).lower() in {"1", "true", "yes", "on"},
            "post_mode": (get_runtime_setting("tiktok_post_mode", SETTINGS.tiktok_post_mode) or "direct").lower(),
            "privacy_level": get_runtime_setting("tiktok_privacy_level", SETTINGS.tiktok_privacy_level) or "PUBLIC_TO_EVERYONE",
            "client_key": get_runtime_setting("tiktok_client_key", SETTINGS.tiktok_client_key) or "",
            "client_secret": get_runtime_setting("tiktok_client_secret", SETTINGS.tiktok_client_secret) or "",
            "redirect_uri": get_runtime_setting("tiktok_redirect_uri", SETTINGS.tiktok_redirect_uri)
            or f"http://{SETTINGS.dashboard_host}:{SETTINGS.dashboard_port}/api/tiktok/oauth/callback",
            "webhook_url": get_runtime_setting("tiktok_webhook_url", SETTINGS.tiktok_webhook_url) or "",
            "webhook_secret": get_runtime_setting("tiktok_webhook_secret", SETTINGS.tiktok_webhook_secret) or "",
            "blocked_accounts": get_runtime_setting("tiktok_blocked_accounts", DEFAULT_BLOCKED_TIKTOK_ACCOUNTS)
            or DEFAULT_BLOCKED_TIKTOK_ACCOUNTS,
            "target_username": (get_runtime_setting("tiktok_target_username", "") or "").strip().lstrip("@"),
            "token_path": SETTINGS.tiktok_token_path,
        }

    def _norm_ident(self, s: Optional[str]) -> str:
        return re.sub(r"[^a-z0-9_-]", "", (s or "").strip().lower().lstrip("@"))

    def assert_account_allowed(
        self,
        open_id: str = "",
        username: str = "",
        nickname: str = "",
    ) -> None:
        """Unbreakable guardrail: block personal accounts (reform_boy_in_london / valma2025) & enforce optional target channel."""
        cfg = self.get_config()
        blocked_str = cfg.get("blocked_accounts") or DEFAULT_BLOCKED_TIKTOK_ACCOUNTS
        blocked_raw = [x.strip() for x in blocked_str.split(",") if x.strip()]
        blocked_norm = {self._norm_ident(x) for x in blocked_raw} | {x.strip().lower() for x in blocked_raw}

        candidates_raw = [open_id or "", username or "", nickname or ""]
        candidates_norm = {self._norm_ident(x) for x in candidates_raw if x} | {x.strip().lower() for x in candidates_raw if x}
        if candidates_norm & blocked_norm:
            acct_label = f"{nickname or username} (@{username})" if username else (nickname or open_id)
            raise BlockedTikTokAccountError(
                f"Blocked personal TikTok account '{acct_label}'. Log out of reform_boy_in_london in your browser, "
                "sign into your NEW dedicated COUCH ROT TikTok channel, and reconnect OAuth!"
            )

        target_raw = cfg.get("target_username") or ""
        target_u = self._norm_ident(target_raw)
        if target_u and username and self._norm_ident(username) != target_u:
            raise BlockedTikTokAccountError(
                f"Connected TikTok account '@{username}' does not match locked Target Channel '@{target_raw}'. "
                "Switch accounts in TikTok or update Target Channel in Settings."
            )

    def disconnect(self) -> Dict[str, Any]:
        """Disconnect the currently authorized TikTok account & clear OAuth state cleanly."""
        tp: Path = SETTINGS.tiktok_token_path
        removed = tp.exists()
        tp.unlink(missing_ok=True)
        OAUTH_STATE_FILE.unlink(missing_ok=True)
        return {"disconnected": True, "token_removed": removed}

    def _load_token(self) -> Optional[Dict[str, Any]]:
        tp: Path = SETTINGS.tiktok_token_path
        if not tp.exists():
            return None
        try:
            return json.loads(tp.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _save_token(self, data: Dict[str, Any], creator_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        tp: Path = SETTINGS.tiktok_token_path
        tp.parent.mkdir(parents=True, exist_ok=True)
        prev = self._load_token() or {}
        ci = creator_info or {}
        now = int(time.time())
        token_record = {
            "access_token": data["access_token"],
            "refresh_token": data.get("refresh_token", prev.get("refresh_token", "")),
            "open_id": data.get("open_id", prev.get("open_id", "")),
            "scope": data.get("scope", prev.get("scope", "")),
            "token_type": data.get("token_type", "Bearer"),
            "creator_username": ci.get("creator_username", prev.get("creator_username", "")),
            "creator_nickname": ci.get("creator_nickname", prev.get("creator_nickname", "")),
            "creator_avatar_url": ci.get("creator_avatar_url", prev.get("creator_avatar_url", "")),
            "expires_at": now + int(data.get("expires_in", 86400)),
            "refresh_expires_at": now + int(data.get("refresh_expires_in", 31536000)),
            "updated_at": utc_now(),
        }
        tp.write_text(json.dumps(token_record, indent=2), encoding="utf-8")
        return token_record

    def status(self) -> Dict[str, Any]:
        cfg = self.get_config()
        tok = self._load_token()
        now = int(time.time())
        has_valid_or_refreshable = bool(
            tok
            and (
                tok.get("expires_at", 0) > now + 60
                or (tok.get("refresh_token") and tok.get("refresh_expires_at", 0) > now + 60)
            )
        )
        is_blocked = False
        if tok:
            try:
                self.assert_account_allowed(
                    open_id=tok.get("open_id", ""),
                    username=tok.get("creator_username", ""),
                    nickname=tok.get("creator_nickname", ""),
                )
            except BlockedTikTokAccountError:
                is_blocked = True

        mode = cfg["post_mode"]
        webhook_ready = bool(cfg["webhook_url"])
        official_ready = bool(cfg["client_key"] and cfg["client_secret"] and has_valid_or_refreshable and not is_blocked)
        ready = webhook_ready if mode == "webhook" else official_ready

        return {
            "auto_post": cfg["auto_post"],
            "post_mode": mode,
            "privacy_level": cfg["privacy_level"],
            "client_configured": bool(cfg["client_key"] and cfg["client_secret"]),
            "oauth_connected": has_valid_or_refreshable and not is_blocked,
            "open_id": tok.get("open_id", "") if tok else "",
            "creator_username": tok.get("creator_username", "") if tok else "",
            "creator_nickname": tok.get("creator_nickname", "") if tok else "",
            "creator_avatar_url": tok.get("creator_avatar_url", "") if tok else "",
            "blocked_accounts": cfg.get("blocked_accounts") or DEFAULT_BLOCKED_TIKTOK_ACCOUNTS,
            "target_username": cfg.get("target_username") or "",
            "account_blocked": is_blocked,
            "scopes": tok.get("scope", "") if tok else "",
            "token_expires_at": tok.get("expires_at") if tok else None,
            "redirect_uri": cfg["redirect_uri"],
            "webhook_configured": webhook_ready,
            "webhook_url": cfg["webhook_url"],
            "ready_hands_free": ready,
        }

    # =========================================================================
    # PKCE OAUTH2 FLOW (Dashboard & CLI)
    # =========================================================================
    def build_oauth_authorize_url(self, redirect_uri: Optional[str] = None) -> Dict[str, str]:
        cfg = self.get_config()
        if not cfg["client_key"] or not cfg["client_secret"]:
            raise ValueError("Set TIKTOK_CLIENT_KEY and TIKTOK_CLIENT_SECRET first (Settings tab or .env).")

        redir = redirect_uri or cfg["redirect_uri"]
        state = secrets.token_urlsafe(24)
        # TikTok Desktop Login Kit explicitly requires lowercase HEX SHA-256 (not Base64URL) for code_challenge
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~"
        code_verifier = "".join(secrets.choice(alphabet) for _ in range(64))
        code_challenge = hashlib.sha256(code_verifier.encode("ascii")).hexdigest()

        scopes = "user.info.basic,video.publish,video.upload"
        if cfg["post_mode"] == "inbox":
            scopes = "user.info.basic,video.upload"

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        store: Dict[str, Any] = {}
        if OAUTH_STATE_FILE.exists():
            try:
                existing = json.loads(OAUTH_STATE_FILE.read_text(encoding="utf-8"))
                if isinstance(existing, dict) and "states" in existing:
                    store = existing["states"]
                elif isinstance(existing, dict) and "state" in existing:
                    store = {existing["state"]: existing}
            except Exception:
                store = {}
        # Keep only the 10 most recent OAuth states so opening multiple tabs never invalidates an active flow
        store[state] = {
            "state": state,
            "code_verifier": code_verifier,
            "redirect_uri": redir,
            "created_at": int(time.time()),
        }
        recent_items = sorted(store.items(), key=lambda kv: kv[1].get("created_at", 0))[-10:]
        OAUTH_STATE_FILE.write_text(json.dumps({"states": dict(recent_items)}), encoding="utf-8")

        params = {
            "client_key": cfg["client_key"],
            "scope": scopes,
            "response_type": "code",
            "redirect_uri": redir,
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
        return {"url": f"{TIKTOK_AUTH_URL}?{urllib.parse.urlencode(params)}", "state": state}

    def exchange_oauth_code(self, code: str, state: str) -> Dict[str, Any]:
        cfg = self.get_config()
        if not OAUTH_STATE_FILE.exists():
            raise ValueError("Missing OAuth state — start authorization again.")
        saved_raw = json.loads(OAUTH_STATE_FILE.read_text(encoding="utf-8"))
        if isinstance(saved_raw, dict) and "states" in saved_raw:
            saved = saved_raw["states"].get(state)
        elif isinstance(saved_raw, dict) and saved_raw.get("state") == state:
            saved = saved_raw
        else:
            saved = None
        if not saved:
            raise ValueError("Invalid OAuth state mismatch.")

        payload = {
            "client_key": cfg["client_key"],
            "client_secret": cfg["client_secret"],
            "code": code,
            "grant_type": "authorization_code",
            "redirect_uri": saved["redirect_uri"],
            "code_verifier": saved["code_verifier"],
        }
        resp = httpx.post(
            TIKTOK_TOKEN_URL,
            data=payload,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=30.0,
        )
        resp.raise_for_status()
        body = resp.json()
        if "access_token" not in body:
            raise RuntimeError(f"TikTok token exchange failed: {body}")

        # Immediately verify creator identity & enforce personal-account blocklist BEFORE saving token!
        creator_info: Dict[str, Any] = {}
        try:
            creator_info = self._query_creator_info(body["access_token"])
        except Exception:
            creator_info = {}

        try:
            self.assert_account_allowed(
                open_id=body.get("open_id", ""),
                username=creator_info.get("creator_username", ""),
                nickname=creator_info.get("creator_nickname", ""),
            )
        except BlockedTikTokAccountError:
            self.disconnect()
            raise

        saved_tok = self._save_token(body, creator_info=creator_info)
        try:
            if isinstance(saved_raw, dict) and "states" in saved_raw:
                saved_raw["states"].pop(state, None)
                OAUTH_STATE_FILE.write_text(json.dumps(saved_raw), encoding="utf-8")
            else:
                OAUTH_STATE_FILE.unlink(missing_ok=True)
        except Exception:
            pass
        return {
            "authenticated": True,
            "open_id": saved_tok["open_id"],
            "creator_username": saved_tok.get("creator_username", ""),
            "creator_nickname": saved_tok.get("creator_nickname", ""),
            "scope": saved_tok["scope"],
            "token_path": str(SETTINGS.tiktok_token_path),
        }

    def authenticate_interactive_cli(self, port: int = 8788) -> Dict[str, Any]:
        """Run one-time TikTok OAuth2 in the user's browser from CLI with a temporary local callback server."""
        redirect_uri = f"http://127.0.0.1:{port}/callback"
        auth = self.build_oauth_authorize_url(redirect_uri=redirect_uri)
        captured: Dict[str, str] = {}

        class CallbackHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                qs = urllib.parse.parse_qs(parsed.query)
                if "code" in qs and "state" in qs:
                    captured["code"] = qs["code"][0]
                    captured["state"] = qs["state"][0]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(
                        b"<html><body style='background:#0a0b10;color:#34d399;font-family:sans-serif;padding:40px'>"
                        b"<h1>TikTok Connected to COUCH ROT Studio!</h1>"
                        b"<p>You can close this tab. Hands-free posting is now ready.</p></body></html>"
                    )
                else:
                    captured["error"] = qs.get("error_description", ["Authorization cancelled"])[0]
                    self.send_response(400)
                    self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:
                pass

        server = HTTPServer(("127.0.0.1", port), CallbackHandler)
        server.timeout = 180
        print(f"\nOpening TikTok authorization in browser...\nIf it does not open automatically, visit:\n{auth['url']}\n")
        webbrowser.open(auth["url"])
        server.handle_request()
        server.server_close()

        if "error" in captured:
            raise RuntimeError(f"TikTok OAuth error: {captured['error']}")
        if "code" not in captured:
            raise TimeoutError("Timed out waiting for TikTok OAuth callback.")
        return self.exchange_oauth_code(captured["code"], captured["state"])

    def _get_valid_access_token(self) -> Optional[str]:
        tok = self._load_token()
        if not tok:
            return None
        now = int(time.time())
        if tok.get("expires_at", 0) > now + 120:
            return tok["access_token"]

        # Silent hands-free refresh token renewal
        refresh_token = tok.get("refresh_token")
        cfg = self.get_config()
        if not refresh_token or not cfg["client_key"] or not cfg["client_secret"]:
            return None

        resp = httpx.post(
            TIKTOK_TOKEN_URL,
            data={
                "client_key": cfg["client_key"],
                "client_secret": cfg["client_secret"],
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=30.0,
        )
        resp.raise_for_status()
        body = resp.json()
        if "access_token" not in body:
            raise RuntimeError(f"TikTok token refresh failed: {body}")
        refreshed = self._save_token(body)
        return refreshed["access_token"]

    # =========================================================================
    # OFFICIAL TIKTOK CONTENT POSTING API v2 (DIRECT POST & INBOX DRAFT)
    # =========================================================================
    def _query_creator_info(self, access_token: str) -> Dict[str, Any]:
        resp = httpx.post(
            TIKTOK_CREATOR_INFO_URL,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "application/json; charset=UTF-8",
            },
            json={},
            timeout=20.0,
        )
        resp.raise_for_status()
        body = resp.json()
        err = body.get("error", {})
        if err.get("code") not in (None, "", "ok"):
            raise RuntimeError(f"TikTok creator_info error: {err}")
        return body.get("data", {})

    def _poll_publish_status(
        self,
        access_token: str,
        publish_id: str,
        max_polls: int = 24,
        poll_interval_sec: float = 3.0,
    ) -> Dict[str, Any]:
        last_data: Dict[str, Any] = {}
        for _ in range(max_polls):
            resp = httpx.post(
                TIKTOK_STATUS_URL,
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "Content-Type": "application/json; charset=UTF-8",
                },
                json={"publish_id": publish_id},
                timeout=20.0,
            )
            resp.raise_for_status()
            body = resp.json()
            data = body.get("data", {})
            last_data = data
            st = str(data.get("status", "")).upper()
            if st in {"PUBLISH_COMPLETE", "SEND_TO_USER_INBOX", "FAILED"}:
                return data
            time.sleep(poll_interval_sec)
        return last_data

    def check_publish_status(self, publish_id: str) -> Dict[str, Any]:
        """Single non-blocking status query to reconcile 'processing' uploads without re-uploading."""
        access_token = self._get_valid_access_token()
        if not access_token or not publish_id:
            return {"status": "processing", "tiktok_state": "UNKNOWN"}
        resp = httpx.post(
            TIKTOK_STATUS_URL,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "application/json; charset=UTF-8",
            },
            json={"publish_id": publish_id},
            timeout=20.0,
        )
        resp.raise_for_status()
        data = resp.json().get("data", {})
        st = str(data.get("status", "PROCESSING_UPLOAD")).upper()
        pub_ids = data.get("publicaly_available_post_id") or []
        tiktok_url = f"https://www.tiktok.com/video/{pub_ids[0]}" if pub_ids else ""
        if st == "PUBLISH_COMPLETE":
            norm = "published"
        elif st == "SEND_TO_USER_INBOX":
            norm = "inbox"
        elif st == "FAILED":
            norm = "failed"
        else:
            norm = "processing"
        return {
            "status": norm,
            "tiktok_state": st,
            "tiktok_url": tiktok_url,
            "error": data.get("fail_reason") if norm == "failed" else None,
        }

    def post_video_official(
        self,
        video_path: Path,
        caption: str,
        mode: str = "direct",
        privacy_level: str = "PUBLIC_TO_EVERYONE",
        poll_interval_sec: float = 3.0,
    ) -> Dict[str, Any]:
        """Upload & publish a local MP4 via Official TikTok Content Posting API v2 (FILE_UPLOAD)."""
        access_token = self._get_valid_access_token()
        if not access_token:
            return {
                "posted": False,
                "mode": mode,
                "status": "staged",
                "message": "TikTok OAuth not connected yet — connect once in Settings or run `python cli.py auth-tiktok`.",
            }

        if not video_path.exists():
            raise FileNotFoundError(f"Rendered MP4 not found at {video_path}")

        video_size = video_path.stat().st_size
        chunk_size, total_chunks = compute_tiktok_chunks(video_size)
        auth_headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json; charset=UTF-8",
        }

        # Hard Pre-Upload Account Guardrail: verify stored token AND live creator_info before touching TikTok upload API!
        tok = self._load_token() or {}
        self.assert_account_allowed(
            open_id=tok.get("open_id", ""),
            username=tok.get("creator_username", ""),
            nickname=tok.get("creator_nickname", ""),
        )

        effective_privacy = privacy_level
        try:
            creator = self._query_creator_info(access_token)
            self.assert_account_allowed(
                open_id=tok.get("open_id", ""),
                username=creator.get("creator_username", ""),
                nickname=creator.get("creator_nickname", ""),
            )
            if mode == "direct":
                allowed = creator.get("privacy_level_options") or []
                if allowed and effective_privacy not in allowed:
                    for pref in ["PUBLIC_TO_EVERYONE", "MUTUAL_FOLLOW_FRIENDS", "FOLLOWER_OF_CREATOR", "SELF_ONLY"]:
                        if pref in allowed:
                            effective_privacy = pref
                            break
        except BlockedTikTokAccountError:
            raise
        except Exception:
            pass

        def _do_init(target_mode: str, target_privacy: str) -> Tuple[httpx.Response, Dict[str, Any]]:
            if target_mode == "direct":
                url = TIKTOK_DIRECT_INIT_URL
                payload: Dict[str, Any] = {
                    "post_info": {
                        "title": caption,
                        "privacy_level": target_privacy,
                        "disable_comment": False,
                        "disable_duet": False,
                        "disable_stitch": False,
                        "video_cover_timestamp_ms": 1500,
                    },
                    "source_info": {
                        "source": "FILE_UPLOAD",
                        "video_size": video_size,
                        "chunk_size": chunk_size,
                        "total_chunk_count": total_chunks,
                    },
                }
            else:
                url = TIKTOK_INBOX_INIT_URL
                payload = {
                    "source_info": {
                        "source": "FILE_UPLOAD",
                        "video_size": video_size,
                        "chunk_size": chunk_size,
                        "total_chunk_count": total_chunks,
                    }
                }
            r = httpx.post(url, headers=auth_headers, json=payload, timeout=30.0)
            try:
                b = r.json()
            except Exception:
                b = {"error": {"code": f"http_{r.status_code}", "message": r.text[:200]}}
            return r, b

        effective_mode = mode
        init_resp, init_body = _do_init(effective_mode, effective_privacy)
        err = init_body.get("error", {})

        # Unaudited/sandbox TikTok apps: gracefully fall back PUBLIC -> SELF_ONLY -> Inbox Draft so uploads never die
        if effective_mode == "direct" and err.get("code") == "unaudited_client_can_only_post_to_private_accounts":
            if effective_privacy != "SELF_ONLY":
                effective_privacy = "SELF_ONLY"
                init_resp, init_body = _do_init("direct", "SELF_ONLY")
                err = init_body.get("error", {})
            if err.get("code") == "unaudited_client_can_only_post_to_private_accounts":
                effective_mode = "inbox"
                init_resp, init_body = _do_init("inbox", "SELF_ONLY")
                err = init_body.get("error", {})

        if init_resp.status_code >= 400 or err.get("code") not in (None, "", "ok"):
            raise RuntimeError(f"TikTok init failed ({err.get('code')}): {err.get('message')}")

        mode = effective_mode

        init_data = init_body.get("data", {})
        publish_id = init_data["publish_id"]
        upload_url = init_data["upload_url"]

        # Stream chunks sequentially with exact Content-Range and transient retry
        for start, end, chunk_bytes in iter_video_chunks(video_path, chunk_size, total_chunks):
            put_headers = {
                "Content-Type": "video/mp4",
                "Content-Length": str(len(chunk_bytes)),
                "Content-Range": f"bytes {start}-{end}/{video_size}",
            }
            last_exc: Optional[Exception] = None
            for attempt in range(3):
                try:
                    put_resp = httpx.put(upload_url, headers=put_headers, content=chunk_bytes, timeout=120.0)
                    if put_resp.status_code in (200, 201, 206):
                        last_exc = None
                        break
                    last_exc = RuntimeError(f"Chunk upload HTTP {put_resp.status_code}: {put_resp.text[:200]}")
                except Exception as exc:
                    last_exc = exc
                time.sleep(1.5 * (attempt + 1))
            if last_exc is not None:
                raise last_exc

        # Poll TikTok publish status until confirmed
        status_data = self._poll_publish_status(
            access_token,
            publish_id,
            max_polls=20,
            poll_interval_sec=poll_interval_sec,
        )
        final_state = str(status_data.get("status", "PROCESSING_UPLOAD")).upper()
        if final_state == "FAILED":
            reason = status_data.get("fail_reason", "Unknown TikTok processing error")
            return {
                "posted": False,
                "mode": mode,
                "status": "failed",
                "publish_id": publish_id,
                "error": str(reason),
                "message": f"TikTok rejected post: {reason}",
            }

        pub_ids = status_data.get("publicaly_available_post_id") or []
        tiktok_url = f"https://www.tiktok.com/video/{pub_ids[0]}" if pub_ids else ""
        normalized_status = "published" if final_state == "PUBLISH_COMPLETE" else (
            "inbox" if final_state == "SEND_TO_USER_INBOX" else "processing"
        )
        return {
            "posted": normalized_status in {"published", "inbox", "processing"},
            "mode": mode,
            "status": normalized_status,
            "tiktok_state": final_state,
            "publish_id": publish_id,
            "tiktok_url": tiktok_url,
            "privacy_level": effective_privacy,
            "caption": caption,
            "chunks_uploaded": total_chunks,
            "message": f"TikTok {mode} upload complete ({final_state}, privacy={effective_privacy}).",
        }

    # =========================================================================
    # HANDS-FREE WEBHOOK BRIDGE (n8n / Make.com / Zapier / Upload-Post / Postiz)
    # =========================================================================
    def post_video_webhook(
        self,
        video_path: Path,
        caption: str,
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        cfg = self.get_config()
        url = cfg["webhook_url"]
        if not url:
            return {
                "posted": False,
                "mode": "webhook",
                "status": "staged",
                "message": "No TikTok webhook URL configured yet — set TIKTOK_WEBHOOK_URL in Settings.",
            }
        if not video_path.exists():
            raise FileNotFoundError(f"Rendered MP4 not found at {video_path}")

        headers: Dict[str, str] = {}
        if cfg["webhook_secret"]:
            headers["Authorization"] = f"Bearer {cfg['webhook_secret']}"

        form_data = {
            "platform": "tiktok",
            "caption": caption,
            "title": str(metadata.get("title", "")),
            "tags": json.dumps(metadata.get("tags", [])),
            "slot_id": str(metadata.get("slot_id", "")),
            "candidate_id": str(metadata.get("candidate_id", "")),
            "privacy_level": cfg["privacy_level"],
        }

        is_local = any(h in url.lower() for h in ("://127.0.0.1", "://localhost", "://[::1]"))
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                with video_path.open("rb") as fh, httpx.Client(trust_env=not is_local, timeout=120.0) as client:
                    files = {"video": (video_path.name, fh, "video/mp4")}
                    resp = client.post(url, headers=headers, data=form_data, files=files)
                if 200 <= resp.status_code < 300:
                    resp_json = {}
                    try:
                        resp_json = resp.json()
                    except Exception:
                        pass
                    return {
                        "posted": True,
                        "mode": "webhook",
                        "status": "webhook_sent",
                        "publish_id": str(resp_json.get("publish_id") or resp_json.get("id") or f"wh_{int(time.time())}"),
                        "tiktok_url": str(resp_json.get("tiktok_url") or resp_json.get("url") or ""),
                        "caption": caption,
                        "message": f"Delivered final MP4 to TikTok webhook (HTTP {resp.status_code}).",
                    }
                last_exc = RuntimeError(f"Webhook returned HTTP {resp.status_code}: {resp.text[:200]}")
            except Exception as exc:
                last_exc = exc
            time.sleep(1.5 * (attempt + 1))

        raise last_exc or RuntimeError("Webhook upload failed")

    def test_webhook(self) -> Dict[str, Any]:
        cfg = self.get_config()
        url = cfg["webhook_url"]
        if not url:
            return {"ok": False, "message": "Set a Webhook URL first."}
        headers = {"Authorization": f"Bearer {cfg['webhook_secret']}"} if cfg["webhook_secret"] else {}
        resp = httpx.post(
            url,
            headers=headers,
            json={"event": "couch_rot_tiktok_ping", "platform": "tiktok", "timestamp": utc_now()},
            timeout=15.0,
        )
        return {"ok": 200 <= resp.status_code < 300, "status_code": resp.status_code, "body": resp.text[:200]}

    # =========================================================================
    # UNIFIED ENTRYPOINT FOR EVERY PIPELINE RUN
    # =========================================================================
    def post_short(
        self,
        video_path: Path,
        title: str,
        seo: Dict[str, Any],
        slot_id: int,
        candidate_id: int,
        poll_interval_sec: float = 3.0,
    ) -> Dict[str, Any]:
        cfg = self.get_config()
        mode = cfg["post_mode"]
        caption = format_tiktok_caption(title, seo)

        if mode == "webhook":
            return self.post_video_webhook(
                video_path=video_path,
                caption=caption,
                metadata={"title": title, "tags": seo.get("tags", []), "slot_id": slot_id, "candidate_id": candidate_id},
            )
        return self.post_video_official(
            video_path=video_path,
            caption=caption,
            mode=mode,
            privacy_level=cfg["privacy_level"],
            poll_interval_sec=poll_interval_sec,
        )


TIKTOK = TikTokClient()
