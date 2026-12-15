"""
Hands-Free Meta Auto-Publisher: Official Instagram Reels + Facebook Page Reels Graph API v22.0
($0/mo Direct Binary Resumable Upload to rupload.facebook.com + Never-Expiring Page Token Ladder + Optional Webhooks).
"""

from __future__ import annotations

import json
import re
import secrets
import subprocess
import tempfile
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import imageio_ffmpeg

from .config import DATA_DIR, OUTPUT_DIR, SETTINGS
from .db import get_runtime_setting, utc_now
from .publish_gates import PublishError, classify_publish_error

META_OAUTH_STATE_FILE = DATA_DIR / "meta_oauth_state.json"

META_FACEBOOK_SCOPES = [
    "pages_show_list",
    "pages_read_engagement",
    "pages_manage_posts",
]

META_REQUIRED_SCOPES = META_FACEBOOK_SCOPES + [
    "instagram_basic",
    "instagram_content_publishing",
]

DEFAULT_BLOCKED_META_ACCOUNTS = "reform_boy_in_london,reform boy in london,valma2025"


class BlockedMetaAccountError(PublishError):
    """Raised whenever Meta OAuth or Upload targets a blocked personal Page/IG account or wrong allowlist channel."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="ACCOUNT_BLOCKED", error_class="permanent")


def format_instagram_caption(title: str, seo: Dict[str, Any]) -> str:
    """Convert Shorts SEO package into an Instagram Reels native caption + clean hashtags (<= 2,200 chars)."""
    clean_title = re.sub(r"#shorts\b", "", str(seo.get("title") or title), flags=re.IGNORECASE).strip()
    hook_q = str(seo.get("pinned_comment") or "").strip()

    raw_tags: List[str] = ["reels", "darkhumor", "darkcomedy", "animatedcomedy", "3am", "couchrot", "funnyreels"]
    for t in seo.get("tags") or []:
        slug = re.sub(r"[^a-zA-Z0-9]", "", str(t).lower())
        if slug and slug not in {"shorts", "youtubeshorts"} and slug not in raw_tags:
            raw_tags.append(slug)

    hashtags = " ".join(f"#{t}" for t in raw_tags[:14])
    parts = [clean_title]
    if hook_q:
        parts.append(f"👇 {hook_q}")
    parts.append(hashtags)
    return "\n\n".join(p for p in parts if p).strip()[:2180]


def format_facebook_caption(title: str, seo: Dict[str, Any]) -> str:
    """Convert Shorts SEO package into a Facebook Page Reels native description + discussion bait."""
    clean_title = re.sub(r"#shorts\b", "", str(seo.get("title") or title), flags=re.IGNORECASE).strip()
    hook_q = str(seo.get("pinned_comment") or "").strip()

    raw_tags: List[str] = ["Reels", "DarkHumor", "ComedyReels", "AnimatedComedy", "CouchRot"]
    seen = {t.lower() for t in raw_tags}
    for t in seo.get("tags") or []:
        slug = re.sub(r"[^a-zA-Z0-9]", "", str(t))
        if slug and slug.lower() not in {"shorts", "youtubeshorts"} and slug.lower() not in seen:
            raw_tags.append(slug)
            seen.add(slug.lower())

    hashtags = " ".join(f"#{t}" for t in raw_tags[:10])
    parts = [clean_title]
    if hook_q:
        parts.append(hook_q)
    parts.append(hashtags)
    return "\n\n".join(p for p in parts if p).strip()[:2180]


def _extract_graph_error(resp: httpx.Response) -> Tuple[str, str, int]:
    """Extract (message, error_code, http_status) cleanly from a Meta Graph API response."""
    status = resp.status_code
    try:
        body = resp.json()
    except Exception:
        return (resp.text[:300] or f"HTTP {status}"), f"HTTP_{status}", status
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict):
        code = str(err.get("error_subcode") or err.get("code") or f"HTTP_{status}")
        base_code = str(err.get("code") or "")
        msg = err.get("error_user_msg") or err.get("message") or resp.text[:300]
        # Prefer primary Meta code (e.g. 190, 4, 17, 32, 613) for classification when recognizable
        use_code = base_code if base_code else code
        return f"Meta Graph Error ({use_code}/{code}): {msg}", use_code, status
    return (resp.text[:300] or f"HTTP {status}"), f"HTTP_{status}", status


def _raise_if_graph_error(resp: httpx.Response, remote_container_id: Optional[str] = None) -> Dict[str, Any]:
    """Raise structured PublishError on HTTP >= 400 or Meta JSON error payload."""
    try:
        payload = resp.json() if resp.text else {}
    except Exception:
        payload = {}
    if resp.status_code >= 400 or (isinstance(payload, dict) and payload.get("error")):
        msg, code, st = _extract_graph_error(resp)
        err_cls, norm_code, _ = classify_publish_error(msg, error_code=code, http_status=st)
        raise PublishError(
            msg,
            error_code=norm_code,
            http_status=st,
            error_class=err_cls,
            remote_container_id=remote_container_id,
        )
    return payload if isinstance(payload, dict) else {}


class MetaClient:
    """
    Official Meta Graph API v22.0 Publisher for Instagram Reels & Facebook Page Reels,
    with Never-Expiring Page Access Token OAuth, Account Guardrails, and Optional Webhook Bridges.
    """

    def get_config(self) -> Dict[str, Any]:
        ig_auto = get_runtime_setting("instagram_auto_post", "true" if SETTINGS.instagram_auto_post else "false")
        fb_auto = get_runtime_setting("facebook_auto_post", "true" if SETTINGS.facebook_auto_post else "false")
        return {
            "graph_version": get_runtime_setting("meta_graph_version", SETTINGS.meta_graph_version) or "v22.0",
            "app_id": (get_runtime_setting("meta_app_id", SETTINGS.meta_app_id) or "").strip(),
            "app_secret": (get_runtime_setting("meta_app_secret", SETTINGS.meta_app_secret) or "").strip(),
            "redirect_uri": (
                get_runtime_setting("meta_redirect_uri", SETTINGS.meta_redirect_uri)
                or f"http://localhost:{SETTINGS.dashboard_port}/api/meta/oauth/callback"
            ).strip(),
            "public_video_base_url": (
                get_runtime_setting("meta_public_video_base_url", SETTINGS.meta_public_video_base_url) or ""
            ).strip().rstrip("/"),
            "instagram_auto_post": str(ig_auto).lower() in {"1", "true", "yes", "on"},
            "instagram_post_mode": (get_runtime_setting("instagram_post_mode", SETTINGS.instagram_post_mode) or "official").lower(),
            "instagram_webhook_url": (get_runtime_setting("instagram_webhook_url", SETTINGS.instagram_webhook_url) or "").strip(),
            "instagram_webhook_secret": (get_runtime_setting("instagram_webhook_secret", SETTINGS.instagram_webhook_secret) or "").strip(),
            "instagram_target_username": (get_runtime_setting("instagram_target_username", "") or "").strip().lstrip("@"),
            "facebook_auto_post": str(fb_auto).lower() in {"1", "true", "yes", "on"},
            "facebook_post_mode": (get_runtime_setting("facebook_post_mode", SETTINGS.facebook_post_mode) or "official").lower(),
            "facebook_webhook_url": (get_runtime_setting("facebook_webhook_url", SETTINGS.facebook_webhook_url) or "").strip(),
            "facebook_webhook_secret": (get_runtime_setting("facebook_webhook_secret", SETTINGS.facebook_webhook_secret) or "").strip(),
            "facebook_target_page_id": (get_runtime_setting("facebook_target_page_id", "") or "").strip(),
            "blocked_accounts": (
                get_runtime_setting("meta_blocked_accounts", DEFAULT_BLOCKED_META_ACCOUNTS)
                or DEFAULT_BLOCKED_META_ACCOUNTS
            ),
            "token_path": SETTINGS.meta_token_path,
        }

    def _graph_base(self, cfg: Optional[Dict[str, Any]] = None) -> str:
        ver = (cfg or self.get_config()).get("graph_version") or "v22.0"
        return f"https://graph.facebook.com/{ver}"

    def _norm_ident(self, s: Optional[str]) -> str:
        return re.sub(r"[^a-z0-9_-]", "", (s or "").strip().lower().lstrip("@"))

    def _load_token(self) -> Optional[Dict[str, Any]]:
        tp: Path = SETTINGS.meta_token_path
        if not tp.exists():
            return None
        try:
            return json.loads(tp.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _save_token(self, record: Dict[str, Any]) -> Dict[str, Any]:
        tp: Path = SETTINGS.meta_token_path
        tp.parent.mkdir(parents=True, exist_ok=True)
        record["updated_at"] = utc_now()
        tp.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return record

    def disconnect(self) -> Dict[str, Any]:
        tp: Path = SETTINGS.meta_token_path
        removed = tp.exists()
        tp.unlink(missing_ok=True)
        META_OAUTH_STATE_FILE.unlink(missing_ok=True)
        return {"disconnected": True, "token_removed": removed}

    def assert_account_allowed(
        self,
        platform: str = "both",
        page_id: str = "",
        page_name: str = "",
        ig_user_id: str = "",
        ig_username: str = "",
    ) -> None:
        """Guardrail: block personal/forbidden accounts and enforce optional strict target channel allowlists."""
        cfg = self.get_config()
        blocked_str = cfg.get("blocked_accounts") or DEFAULT_BLOCKED_META_ACCOUNTS
        blocked_raw = [x.strip() for x in blocked_str.split(",") if x.strip()]
        blocked_norm = {self._norm_ident(x) for x in blocked_raw} | {x.strip().lower() for x in blocked_raw}

        candidates = [page_id or "", page_name or "", ig_user_id or "", ig_username or ""]
        cand_norm = {self._norm_ident(x) for x in candidates if x} | {x.strip().lower() for x in candidates if x}
        if cand_norm & blocked_norm:
            label = f"Page '{page_name}' / IG '@{ig_username}'" if ig_username else (page_name or page_id or ig_user_id)
            raise BlockedMetaAccountError(
                f"Blocked personal Meta account ({label}). Select or link your dedicated COUCH ROT Facebook Page & Instagram account!"
            )

        if platform in {"instagram", "both"}:
            target_ig = self._norm_ident(cfg.get("instagram_target_username") or "")
            if target_ig and ig_username and self._norm_ident(ig_username) != target_ig:
                raise BlockedMetaAccountError(
                    f"Connected Instagram '@{ig_username}' does not match locked Target Channel '@{cfg.get('instagram_target_username')}'."
                )

        if platform in {"facebook", "both"}:
            target_page = (cfg.get("facebook_target_page_id") or "").strip()
            if target_page and page_id and page_id != target_page:
                raise BlockedMetaAccountError(
                    f"Connected Facebook Page '{page_name}' ({page_id}) does not match locked Target Page ID '{target_page}'."
                )

    def _is_account_blocked_or_mismatched(self, tok: Optional[Dict[str, Any]], platform: str) -> Tuple[bool, str]:
        if not tok:
            return False, ""
        try:
            self.assert_account_allowed(
                platform=platform,
                page_id=tok.get("page_id", ""),
                page_name=tok.get("page_name", ""),
                ig_user_id=tok.get("ig_user_id", ""),
                ig_username=tok.get("ig_username", ""),
            )
            return False, ""
        except BlockedMetaAccountError as exc:
            return True, str(exc)

    def status(self) -> Dict[str, Any]:
        cfg = self.get_config()
        tok = self._load_token()
        has_page_token = bool(tok and tok.get("page_access_token") and tok.get("page_id"))
        has_ig = bool(has_page_token and tok.get("ig_user_id"))

        fb_blocked, fb_block_reason = self._is_account_blocked_or_mismatched(tok, "facebook")
        ig_blocked, ig_block_reason = self._is_account_blocked_or_mismatched(tok, "instagram")

        ig_mode = cfg["instagram_post_mode"]
        fb_mode = cfg["facebook_post_mode"]
        ig_wh = bool(cfg["instagram_webhook_url"])
        fb_wh = bool(cfg["facebook_webhook_url"])

        ig_ready = ig_wh if ig_mode == "webhook" else (has_ig and not ig_blocked)
        fb_ready = fb_wh if fb_mode == "webhook" else (has_page_token and not fb_blocked)

        pages_summary = [
            {
                "page_id": p.get("page_id", ""),
                "page_name": p.get("page_name", ""),
                "ig_user_id": p.get("ig_user_id", ""),
                "ig_username": p.get("ig_username", ""),
                "ig_name": p.get("ig_name", ""),
            }
            for p in (tok.get("pages") or [] if tok else [])
        ]

        return {
            "graph_version": cfg["graph_version"],
            "app_configured": bool(cfg["app_id"] and cfg["app_secret"]),
            "redirect_uri": cfg["redirect_uri"],
            "public_video_base_url": cfg["public_video_base_url"],
            "oauth_connected": has_page_token,
            "token_type": (tok.get("token_type") if tok else "") or "",
            "user_token_expires_at": tok.get("user_token_expires_at") if tok else None,
            "page_token_never_expires": bool(tok.get("page_token_never_expires")) if tok else False,
            "page_id": tok.get("page_id", "") if tok else "",
            "page_name": tok.get("page_name", "") if tok else "",
            "ig_user_id": tok.get("ig_user_id", "") if tok else "",
            "ig_username": tok.get("ig_username", "") if tok else "",
            "ig_name": tok.get("ig_name", "") if tok else "",
            "discovered_pages": pages_summary,
            "blocked_accounts": cfg["blocked_accounts"],
            "instagram": {
                "auto_post": cfg["instagram_auto_post"],
                "post_mode": ig_mode,
                "ready_hands_free": ig_ready,
                "connected": has_ig and not ig_blocked,
                "account_blocked": ig_blocked,
                "block_reason": ig_block_reason,
                "username": tok.get("ig_username", "") if tok else "",
                "ig_user_id": tok.get("ig_user_id", "") if tok else "",
                "target_username": cfg["instagram_target_username"],
                "webhook_configured": ig_wh,
                "webhook_url": cfg["instagram_webhook_url"],
            },
            "facebook": {
                "auto_post": cfg["facebook_auto_post"],
                "post_mode": fb_mode,
                "ready_hands_free": fb_ready,
                "connected": has_page_token and not fb_blocked,
                "account_blocked": fb_blocked,
                "block_reason": fb_block_reason,
                "page_name": tok.get("page_name", "") if tok else "",
                "page_id": tok.get("page_id", "") if tok else "",
                "target_page_id": cfg["facebook_target_page_id"],
                "webhook_configured": fb_wh,
                "webhook_url": cfg["facebook_webhook_url"],
            },
        }

    # =========================================================================
    # META OAUTH2 + NEVER-EXPIRING PAGE TOKEN LADDER + IG BUSINESS DISCOVERY
    # =========================================================================
    def build_oauth_authorize_url(self, redirect_uri: Optional[str] = None, scope_mode: str = "both") -> Dict[str, str]:
        cfg = self.get_config()
        if not cfg["app_id"] or not cfg["app_secret"]:
            raise ValueError("Set META_APP_ID and META_APP_SECRET first in Settings (or .env).")
        redir = redirect_uri or cfg["redirect_uri"]
        state = secrets.token_urlsafe(24)

        META_OAUTH_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        META_OAUTH_STATE_FILE.write_text(
            json.dumps({"state": state, "redirect_uri": redir, "scope_mode": scope_mode, "created_at": int(time.time())}),
            encoding="utf-8",
        )
        scopes = META_FACEBOOK_SCOPES if scope_mode == "facebook" else META_REQUIRED_SCOPES
        params = {
            "client_id": cfg["app_id"],
            "redirect_uri": redir,
            "state": state,
            "scope": ",".join(scopes),
            "response_type": "code",
            "auth_type": "rerequest",
        }
        ver = cfg["graph_version"]
        url = f"https://www.facebook.com/{ver}/dialog/oauth?{urllib.parse.urlencode(params)}"
        return {"url": url, "state": state, "redirect_uri": redir, "scope_mode": scope_mode}

    def _discover_pages_and_instagram(self, user_or_page_token: str, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Query /me/accounts (or direct Page node if a Page token was pasted) to discover FB Pages + linked IG Business accounts."""
        base = self._graph_base(cfg)
        pages: List[Dict[str, Any]] = []

        resp = httpx.get(
            f"{base}/me/accounts",
            params={
                "fields": "id,name,access_token,instagram_business_account{id,username,name,profile_picture_url}",
                "limit": 50,
                "access_token": user_or_page_token,
            },
            timeout=25.0,
        )
        if resp.status_code == 200:
            data = resp.json().get("data") or []
            for p in data:
                ig = p.get("instagram_business_account") or {}
                pages.append(
                    {
                        "page_id": str(p.get("id") or ""),
                        "page_name": str(p.get("name") or ""),
                        "page_access_token": str(p.get("access_token") or ""),
                        "ig_user_id": str(ig.get("id") or ""),
                        "ig_username": str(ig.get("username") or ""),
                        "ig_name": str(ig.get("name") or ""),
                    }
                )

        # Fallback if the user pasted a direct Page Access Token rather than a User Token
        if not pages:
            r_me = httpx.get(
                f"{base}/me",
                params={
                    "fields": "id,name,instagram_business_account{id,username,name,profile_picture_url}",
                    "access_token": user_or_page_token,
                },
                timeout=25.0,
            )
            payload = _raise_if_graph_error(r_me)
            if payload.get("id"):
                ig = payload.get("instagram_business_account") or {}
                pages.append(
                    {
                        "page_id": str(payload.get("id") or ""),
                        "page_name": str(payload.get("name") or ""),
                        "page_access_token": user_or_page_token,
                        "ig_user_id": str(ig.get("id") or ""),
                        "ig_username": str(ig.get("username") or ""),
                        "ig_name": str(ig.get("name") or ""),
                    }
                )
        return pages

    def _pick_best_allowed_page(self, pages: List[Dict[str, Any]], cfg: Dict[str, Any]) -> Dict[str, Any]:
        if not pages:
            raise ValueError(
                "No Facebook Pages found on this Meta account. Create a dedicated COUCH ROT Facebook Page, "
                "link your COUCH ROT Instagram Professional/Business account to it, and re-run Connect."
            )

        target_pid = (cfg.get("facebook_target_page_id") or "").strip()
        target_ig = self._norm_ident(cfg.get("instagram_target_username") or "")

        # Prefer exact target match first
        for p in pages:
            if target_pid and p["page_id"] == target_pid:
                self.assert_account_allowed("both", p["page_id"], p["page_name"], p["ig_user_id"], p["ig_username"])
                return p
            if target_ig and self._norm_ident(p.get("ig_username")) == target_ig:
                self.assert_account_allowed("both", p["page_id"], p["page_name"], p["ig_user_id"], p["ig_username"])
                return p

        # Next prefer a non-blocked Page that ALREADY has a linked Instagram Business account!
        allowed_pages: List[Dict[str, Any]] = []
        last_block_err: Optional[Exception] = None
        for p in pages:
            try:
                self.assert_account_allowed("both", p["page_id"], p["page_name"], p["ig_user_id"], p["ig_username"])
                allowed_pages.append(p)
            except BlockedMetaAccountError as exc:
                last_block_err = exc

        if not allowed_pages:
            if last_block_err:
                raise last_block_err
            raise BlockedMetaAccountError("All discovered Meta Pages were blocked by account guardrails.")

        with_ig = [p for p in allowed_pages if p.get("ig_user_id")]
        return with_ig[0] if with_ig else allowed_pages[0]

    def exchange_oauth_code(self, code: str, state: str, redirect_uri: Optional[str] = None) -> Dict[str, Any]:
        """Execute Meta's official 3-step ladder: OAuth code -> 60-day User Token -> Never-Expiring Page Token + IG ID."""
        cfg = self.get_config()
        if not META_OAUTH_STATE_FILE.exists():
            raise ValueError("OAuth state expired or missing. Click 'Connect Meta (IG + FB)' again.")
        saved = json.loads(META_OAUTH_STATE_FILE.read_text(encoding="utf-8"))
        if saved.get("state") != state:
            raise ValueError("Meta OAuth state mismatch (CSRF check failed).")
        redir = redirect_uri or saved.get("redirect_uri") or cfg["redirect_uri"]
        base = self._graph_base(cfg)

        # Step 1: Exchange authorization code for Short-Lived User Token
        r1 = httpx.get(
            f"{base}/oauth/access_token",
            params={
                "client_id": cfg["app_id"],
                "client_secret": cfg["app_secret"],
                "redirect_uri": redir,
                "code": code,
            },
            timeout=25.0,
        )
        short_data = _raise_if_graph_error(r1)
        short_tok = short_data.get("access_token")
        if not short_tok:
            raise ValueError("Meta OAuth did not return an access_token.")

        # Step 2: Upgrade Short-Lived User Token -> 60-Day Long-Lived User Token
        r2 = httpx.get(
            f"{base}/oauth/access_token",
            params={
                "grant_type": "fb_exchange_token",
                "client_id": cfg["app_id"],
                "client_secret": cfg["app_secret"],
                "fb_exchange_token": short_tok,
            },
            timeout=25.0,
        )
        long_data = _raise_if_graph_error(r2)
        long_user_tok = long_data.get("access_token") or short_tok
        expires_in = int(long_data.get("expires_in") or 5184000)

        # Step 3: Query /me/accounts with Long-Lived User Token -> Never-Expiring Page Access Tokens + Linked IG Account!
        pages = self._discover_pages_and_instagram(long_user_tok, cfg)
        chosen = self._pick_best_allowed_page(pages, cfg)

        META_OAUTH_STATE_FILE.unlink(missing_ok=True)
        return self._save_token(
            {
                "token_type": "oauth_never_expiring_page",
                "long_lived_user_token": long_user_tok,
                "user_token_expires_at": int(time.time()) + expires_in,
                "page_token_never_expires": True,
                "page_id": chosen["page_id"],
                "page_name": chosen["page_name"],
                "page_access_token": chosen["page_access_token"],
                "ig_user_id": chosen["ig_user_id"],
                "ig_username": chosen["ig_username"],
                "ig_name": chosen["ig_name"],
                "pages": pages,
            }
        )

    def connect_with_access_token(self, raw_token: str) -> Dict[str, Any]:
        """Connect directly using a Meta Business System User Token or Graph API Explorer Token."""
        raw_token = raw_token.strip()
        if not raw_token:
            raise ValueError("Provide a valid Meta access token.")
        cfg = self.get_config()
        base = self._graph_base(cfg)
        token_to_use = raw_token
        never_exp = False
        user_exp_at = None

        # If App ID & Secret are set, opportunistically exchange for a 60-day long-lived token first
        if cfg["app_id"] and cfg["app_secret"]:
            try:
                r_ex = httpx.get(
                    f"{base}/oauth/access_token",
                    params={
                        "grant_type": "fb_exchange_token",
                        "client_id": cfg["app_id"],
                        "client_secret": cfg["app_secret"],
                        "fb_exchange_token": raw_token,
                    },
                    timeout=20.0,
                )
                if r_ex.status_code == 200 and r_ex.json().get("access_token"):
                    ex_d = r_ex.json()
                    token_to_use = ex_d["access_token"]
                    never_exp = True
                    user_exp_at = int(time.time()) + int(ex_d.get("expires_in") or 5184000)
            except Exception:
                pass

        pages = self._discover_pages_and_instagram(token_to_use, cfg)
        chosen = self._pick_best_allowed_page(pages, cfg)

        return self._save_token(
            {
                "token_type": "direct_system_or_page_token",
                "long_lived_user_token": token_to_use,
                "user_token_expires_at": user_exp_at,
                "page_token_never_expires": never_exp or (chosen["page_access_token"] != raw_token),
                "page_id": chosen["page_id"],
                "page_name": chosen["page_name"],
                "page_access_token": chosen["page_access_token"],
                "ig_user_id": chosen["ig_user_id"],
                "ig_username": chosen["ig_username"],
                "ig_name": chosen["ig_name"],
                "pages": pages,
            }
        )

    def select_page(self, page_id: str) -> Dict[str, Any]:
        """Switch active Facebook Page (and its linked Instagram Business account) among discovered Pages."""
        tok = self._load_token()
        if not tok:
            raise ValueError("Meta is not connected yet.")
        pages = tok.get("pages") or []
        match = next((p for p in pages if str(p.get("page_id")) == str(page_id)), None)
        if not match:
            raise ValueError(f"Page ID '{page_id}' not found in discovered Meta Pages.")
        self.assert_account_allowed(
            "both",
            page_id=match["page_id"],
            page_name=match["page_name"],
            ig_user_id=match.get("ig_user_id", ""),
            ig_username=match.get("ig_username", ""),
        )
        tok.update(
            {
                "page_id": match["page_id"],
                "page_name": match["page_name"],
                "page_access_token": match["page_access_token"],
                "ig_user_id": match.get("ig_user_id", ""),
                "ig_username": match.get("ig_username", ""),
                "ig_name": match.get("ig_name", ""),
            }
        )
        return self._save_token(tok)

    def authenticate_interactive_cli(self) -> Dict[str, Any]:
        """One-command CLI OAuth flow (`python cli.py auth-meta`) with local callback listener."""
        cfg = self.get_config()
        parsed = urllib.parse.urlparse(cfg["redirect_uri"])
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8787
        auth = self.build_oauth_authorize_url(redirect_uri=cfg["redirect_uri"])
        captured: Dict[str, Any] = {}

        class CallbackHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                captured["code"] = (qs.get("code") or [None])[0]
                captured["state"] = (qs.get("state") or [None])[0]
                captured["error"] = (qs.get("error") or [None])[0]
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(
                    b"<h1>COUCH ROT Meta Auth Received!</h1><p>You can close this tab and return to the terminal.</p>"
                )

            def log_message(self, format: str, *args: Any) -> None:
                pass

        srv = HTTPServer((host, port), CallbackHandler)
        srv.timeout = 180
        print(f"Opening Meta Facebook/Instagram OAuth in browser...\n{auth['url']}\n")
        webbrowser.open(auth["url"])
        srv.handle_request()
        srv.server_close()

        if captured.get("error"):
            raise RuntimeError(f"Meta OAuth failed: {captured['error']}")
        if not captured.get("code") or not captured.get("state"):
            raise RuntimeError("No Meta OAuth code received before timeout.")
        rec = self.exchange_oauth_code(captured["code"], captured["state"], redirect_uri=cfg["redirect_uri"])
        return {
            "connected": True,
            "page_id": rec["page_id"],
            "page_name": rec["page_name"],
            "ig_user_id": rec["ig_user_id"],
            "ig_username": rec["ig_username"],
            "page_token_never_expires": rec["page_token_never_expires"],
        }

    # =========================================================================
    # INSTAGRAM REELS — OFFICIAL RESUMABLE BINARY UPLOAD + RECONCILIATION
    # =========================================================================
    def _build_public_video_url(self, video_path: Path, cfg: Dict[str, Any]) -> Optional[str]:
        base = cfg.get("public_video_base_url") or ""
        if not base:
            return None
        try:
            rel = video_path.resolve().relative_to(OUTPUT_DIR.resolve())
            return f"{base}/media/output/{str(rel).replace('\\', '/')}"
        except Exception:
            return None

    def _require_meta_token(self, need_ig: bool = False) -> Dict[str, Any]:
        tok = self._load_token()
        if not tok or not tok.get("page_access_token") or not tok.get("page_id"):
            raise PublishError(
                "Meta (Facebook Page / Instagram) is not connected yet. Connect in Settings -> Meta Auto-Posting.",
                error_code="AUTH_MISSING",
                error_class="auth_required",
            )
        if need_ig and not tok.get("ig_user_id"):
            raise PublishError(
                f"Facebook Page '{tok.get('page_name')}' has no linked Instagram Professional/Business account.",
                error_code="IG_NOT_LINKED",
                error_class="permanent",
            )
        return tok

    def reconcile_instagram_container(self, container_id: str) -> Dict[str, Any]:
        """Check status of an already-uploaded IG container and call media_publish once FINISHED (zero re-upload!)."""
        cfg = self.get_config()
        tok = self._require_meta_token(need_ig=True)
        self.assert_account_allowed(
            "instagram",
            page_id=tok["page_id"],
            page_name=tok["page_name"],
            ig_user_id=tok["ig_user_id"],
            ig_username=tok.get("ig_username", ""),
        )
        base = self._graph_base(cfg)
        access_token = tok["page_access_token"]
        ig_user_id = tok["ig_user_id"]

        r_st = httpx.get(
            f"{base}/{container_id}",
            params={"fields": "status_code,status", "access_token": access_token},
            timeout=25.0,
        )
        st_data = _raise_if_graph_error(r_st, remote_container_id=container_id)
        sc = str(st_data.get("status_code") or "IN_PROGRESS").upper()

        if sc in {"IN_PROGRESS", "PUBLISHED_PENDING"}:
            return {
                "posted": True,
                "status": "processing",
                "remote_container_id": container_id,
                "message": f"Instagram Reel container {container_id} still processing ({sc}).",
            }
        if sc in {"ERROR", "EXPIRED"}:
            return {
                "posted": False,
                "status": "failed",
                "remote_container_id": container_id,
                "error": f"Instagram container {container_id} ended in {sc}: {st_data.get('status', '')}",
                "error_class": "transient",
            }
        if sc == "PUBLISHED":
            return {
                "posted": True,
                "status": "published",
                "remote_container_id": container_id,
                "remote_media_id": container_id,
                "remote_url": f"https://www.instagram.com/{tok.get('ig_username', '')}/reels/" if tok.get("ig_username") else "",
                "message": f"Instagram Reel container {container_id} already published!",
            }

        # FINISHED -> publish container!
        r_pub = httpx.post(
            f"{base}/{ig_user_id}/media_publish",
            data={"creation_id": container_id, "access_token": access_token},
            timeout=45.0,
        )
        pub_data = _raise_if_graph_error(r_pub, remote_container_id=container_id)
        media_id = str(pub_data.get("id") or "")
        permalink = ""
        if media_id:
            try:
                r_pl = httpx.get(
                    f"{base}/{media_id}",
                    params={"fields": "permalink", "access_token": access_token},
                    timeout=15.0,
                )
                if r_pl.status_code == 200:
                    permalink = str(r_pl.json().get("permalink") or "")
            except Exception:
                pass
        if not permalink and tok.get("ig_username"):
            permalink = f"https://www.instagram.com/{tok['ig_username']}/reels/"
        return {
            "posted": True,
            "status": "published",
            "remote_container_id": container_id,
            "remote_media_id": media_id,
            "remote_url": permalink,
            "message": f"Published LIVE to Instagram Reels @{tok.get('ig_username') or ig_user_id} (media_id={media_id})!",
        }

    def _prepare_ig_rupload_bytes(self, video_path: Path, max_direct_bytes: int = 8_500_000) -> bytes:
        """
        Instagram's rupload.facebook.com worker enforces a strict ~30-35s ingest timeout
        (throwing ProcessingFailedError when broadband upstream takes >35s).
        Files <= 8.5 MB upload untouched; larger files (like 27 MB Band Gigs) get a fast
        duration-aware H.264/48kHz-AAC +faststart transcode targeting ~7.0 MB so upload
        completes in ~15-20s with generous margin — leaving the master short.mp4 untouched!
        """
        raw_size = video_path.stat().st_size
        if raw_size <= max_direct_bytes:
            return video_path.read_bytes()
        try:
            ff = imageio_ffmpeg.get_ffmpeg_exe()
            # Probe exact duration to compute exact target video bitrate for ~7.0 MB payload
            probe = subprocess.run([ff, "-hide_banner", "-i", str(video_path)], stderr=subprocess.PIPE, text=True, timeout=10, check=False)
            m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", probe.stderr or "")
            dur = (
                int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))
                if m_dur
                else 42.0
            )
            dur = max(5.0, dur)
            # Target ~6.8 MB total (well under 8.5 MB -> ~15-18s upload on 3 Mbps broadband!)
            target_v_kbps = max(750, min(1650, int((6.8 * 8192.0 / dur) - 128.0)))
            scale_args = ["-vf", "scale=720:1280"] if dur > 35.0 or target_v_kbps < 1350 else []

            with tempfile.TemporaryDirectory(prefix="couchrot_ig_opt_") as td:
                opt_mp4 = Path(td) / "ig_faststart.mp4"
                proc = subprocess.run(
                    [
                        ff, "-y", "-i", str(video_path),
                        *scale_args,
                        "-c:v", "libx264", "-preset", "veryfast",
                        "-b:v", f"{target_v_kbps}k", "-maxrate", f"{int(target_v_kbps * 1.12)}k",
                        "-bufsize", f"{target_v_kbps * 2}k", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "128k", "-ar", "48000",
                        "-movflags", "+faststart", "-loglevel", "error",
                        str(opt_mp4),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=90,
                    check=False,
                )
                if proc.returncode == 0 and opt_mp4.exists() and opt_mp4.stat().st_size > 100_000:
                    opt_bytes = opt_mp4.read_bytes()
                    if len(opt_bytes) < raw_size:
                        return opt_bytes
        except Exception:
            pass
        return video_path.read_bytes()

    def post_instagram_reel_official(
        self,
        video_path: Path,
        caption: str,
        poll_interval_sec: float = 3.0,
        max_poll_rounds: int = 12,
    ) -> Dict[str, Any]:
        """
        Official Instagram Reels 4-phase Resumable Binary Upload (zero external hosting, $0/mo):
          1) POST /{ig_user_id}/media (media_type=REELS, upload_type=resumable) -> {id, uri}
          2) POST {uri} (Authorization: OAuth <token>, offset: 0, file_size: N, binary MP4)
          3) Poll GET /{container_id}?fields=status_code until FINISHED
          4) POST /{ig_user_id}/media_publish (creation_id={container_id})
        Falls back automatically to `video_url` mode if `meta_public_video_base_url` is set and rupload times out.
        """
        cfg = self.get_config()
        tok = self._require_meta_token(need_ig=True)
        self.assert_account_allowed(
            "instagram",
            page_id=tok["page_id"],
            page_name=tok["page_name"],
            ig_user_id=tok["ig_user_id"],
            ig_username=tok.get("ig_username", ""),
        )
        base = self._graph_base(cfg)
        access_token = tok["page_access_token"]
        ig_user_id = tok["ig_user_id"]
        video_bytes = self._prepare_ig_rupload_bytes(video_path)
        file_size = len(video_bytes)

        container_id = ""
        try:
            # Phase 1: Initialize Resumable Reels Container (lowercase upload_type=resumable is mandatory!)
            r_init = httpx.post(
                f"{base}/{ig_user_id}/media",
                data={
                    "media_type": "REELS",
                    "upload_type": "resumable",
                    "caption": caption,
                    "share_to_feed": "true",
                    "access_token": access_token,
                },
                timeout=30.0,
            )
            init_data = _raise_if_graph_error(r_init)
            container_id = str(init_data.get("id") or "")
            upload_uri = str(init_data.get("uri") or f"https://rupload.facebook.com/ig-api-upload/{cfg['graph_version']}/{container_id}")
            if not container_id:
                raise PublishError("Instagram media init did not return container id", error_class="transient")

            # Phase 2: Stream Raw MP4 Binary to Meta rupload.facebook.com
            r_up = httpx.post(
                upload_uri,
                headers={
                    "Authorization": f"OAuth {access_token}",
                    "offset": "0",
                    "file_size": str(file_size),
                    "Content-Type": "application/octet-stream",
                },
                content=video_bytes,
                timeout=180.0,
            )
            _raise_if_graph_error(r_up, remote_container_id=container_id)
        except PublishError as exc:
            # Automatic fallback to video_url if configured and rupload hit a ProcessingFailedError/timeout!
            pub_url = self._build_public_video_url(video_path, cfg)
            if pub_url and exc.error_class == "transient":
                r_fb = httpx.post(
                    f"{base}/{ig_user_id}/media",
                    data={
                        "media_type": "REELS",
                        "video_url": pub_url,
                        "caption": caption,
                        "share_to_feed": "true",
                        "access_token": access_token,
                    },
                    timeout=45.0,
                )
                fb_data = _raise_if_graph_error(r_fb)
                container_id = str(fb_data.get("id") or "")
            else:
                raise

        # Phase 3 & 4: Poll Container Processing Status -> Publish once FINISHED
        for _ in range(max_poll_rounds):
            rec = self.reconcile_instagram_container(container_id)
            if rec["status"] == "published":
                return rec
            if rec["status"] == "failed":
                raise PublishError(
                    rec.get("error") or "Instagram container processing failed",
                    error_code="IG_CONTAINER_ERROR",
                    error_class="transient",
                    remote_container_id=container_id,
                )
            time.sleep(poll_interval_sec)

        # Still processing on Meta's servers — return 'processing' so the 5-min reconciler finishes without re-uploading!
        return {
            "posted": True,
            "status": "processing",
            "remote_container_id": container_id,
            "message": f"Uploaded to Instagram (container {container_id}); Meta still encoding — auto-reconciler will finalize publish.",
        }

    # =========================================================================
    # FACEBOOK PAGE REELS — OFFICIAL 3-STEP DIRECT BINARY UPLOAD
    # =========================================================================
    def reconcile_facebook_video(self, video_id: str) -> Dict[str, Any]:
        """Poll Facebook Reel processing status without re-uploading bytes."""
        cfg = self.get_config()
        tok = self._require_meta_token(need_ig=False)
        self.assert_account_allowed("facebook", page_id=tok["page_id"], page_name=tok["page_name"])
        base = self._graph_base(cfg)
        r = httpx.get(
            f"{base}/{video_id}",
            params={"fields": "status,permalink_url", "access_token": tok["page_access_token"]},
            timeout=25.0,
        )
        data = _raise_if_graph_error(r, remote_container_id=video_id)
        st_obj = data.get("status") or {}
        v_status = str(st_obj.get("video_status") or "").lower()
        pub_phase = (st_obj.get("publishing_phase") or {}).get("status", "").lower()
        permalink = str(data.get("permalink_url") or "")
        if permalink and permalink.startswith("/"):
            permalink = f"https://www.facebook.com{permalink}"
        if not permalink:
            permalink = f"https://www.facebook.com/reel/{video_id}"

        if v_status == "error" or pub_phase == "error":
            return {
                "posted": False,
                "status": "failed",
                "remote_container_id": video_id,
                "error": f"Facebook Reel {video_id} processing error: {json.dumps(st_obj)[:200]}",
                "error_class": "transient",
            }
        if v_status in {"ready", "published"} or pub_phase == "complete":
            return {
                "posted": True,
                "status": "published",
                "remote_container_id": video_id,
                "remote_media_id": video_id,
                "remote_url": permalink,
                "message": f"Published LIVE to Facebook Page Reels '{tok.get('page_name')}' (video_id={video_id})!",
            }
        return {
            "posted": True,
            "status": "processing",
            "remote_container_id": video_id,
            "remote_media_id": video_id,
            "remote_url": permalink,
            "message": f"Facebook Reel {video_id} still encoding ({v_status or pub_phase or 'processing'}).",
        }

    def post_facebook_reel_official(
        self,
        video_path: Path,
        caption: str,
        title: str = "",
        verify_status: bool = True,
    ) -> Dict[str, Any]:
        """
        Official Facebook Page Reels 3-Step Direct Binary Resumable Upload ($0/mo, zero external hosting):
          1) POST /{page_id}/video_reels (upload_phase=start) -> {video_id, upload_url}
          2) POST {upload_url} (Authorization: OAuth <page_token>, offset: 0, file_size: N, binary MP4)
          3) POST /{page_id}/video_reels (upload_phase=finish, video_id, video_state=PUBLISHED, description)
        """
        cfg = self.get_config()
        tok = self._require_meta_token(need_ig=False)
        self.assert_account_allowed("facebook", page_id=tok["page_id"], page_name=tok["page_name"])

        base = self._graph_base(cfg)
        page_id = tok["page_id"]
        page_token = tok["page_access_token"]
        video_bytes = video_path.read_bytes()
        file_size = len(video_bytes)

        # Step 1: Start Upload Session
        r_start = httpx.post(
            f"{base}/{page_id}/video_reels",
            data={"upload_phase": "start", "access_token": page_token},
            timeout=30.0,
        )
        start_data = _raise_if_graph_error(r_start)
        video_id = str(start_data.get("video_id") or "")
        upload_url = str(start_data.get("upload_url") or f"https://rupload.facebook.com/video-upload/{cfg['graph_version']}/{video_id}")
        if not video_id:
            raise PublishError("Facebook video_reels start did not return video_id", error_class="transient")

        # Step 2: Binary Direct Upload to rupload.facebook.com (OAuth prefix mandatory!)
        r_up = httpx.post(
            upload_url,
            headers={
                "Authorization": f"OAuth {page_token}",
                "offset": "0",
                "file_size": str(file_size),
                "Content-Type": "application/octet-stream",
            },
            content=video_bytes,
            timeout=180.0,
        )
        _raise_if_graph_error(r_up, remote_container_id=video_id)

        # Step 3: Finish & Publish to Page
        finish_payload: Dict[str, str] = {
            "upload_phase": "finish",
            "video_id": video_id,
            "video_state": "PUBLISHED",
            "description": caption,
            "access_token": page_token,
        }
        if title:
            finish_payload["title"] = title[:120]

        r_fin = httpx.post(
            f"{base}/{page_id}/video_reels",
            data=finish_payload,
            timeout=45.0,
        )
        fin_data = _raise_if_graph_error(r_fin, remote_container_id=video_id)
        if fin_data.get("success") is False:
            raise PublishError(
                f"Facebook Reel finish returned success=false: {fin_data}",
                error_code="FB_FINISH_FAILED",
                error_class="transient",
                remote_container_id=video_id,
            )

        permalink = f"https://www.facebook.com/reel/{video_id}"
        if verify_status:
            try:
                chk = self.reconcile_facebook_video(video_id)
                if chk.get("status") == "failed":
                    raise PublishError(chk.get("error") or "Facebook Reel failed verification", error_class="transient")
                permalink = chk.get("remote_url") or permalink
            except PublishError:
                raise
            except Exception:
                pass

        return {
            "posted": True,
            "status": "published",
            "remote_container_id": video_id,
            "remote_media_id": video_id,
            "remote_url": permalink,
            "message": f"Published LIVE to Facebook Page Reels '{tok.get('page_name') or page_id}' (video_id={video_id})!",
        }

    # =========================================================================
    # OPTIONAL WEBHOOK BRIDGE (Make.com / n8n / Zapier / Buffer)
    # =========================================================================
    def post_webhook(
        self,
        platform: str,
        video_path: Path,
        caption: str,
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        cfg = self.get_config()
        url = cfg.get(f"{platform}_webhook_url") or ""
        secret = cfg.get(f"{platform}_webhook_secret") or ""
        if not url:
            return {
                "posted": False,
                "status": "staged",
                "message": f"Set {platform.upper()}_WEBHOOK_URL in Settings to enable webhook auto-posting.",
            }
        headers: Dict[str, str] = {}
        if secret:
            headers["Authorization"] = f"Bearer {secret}"

        is_local = any(h in url.lower() for h in ("://127.0.0.1", "://localhost", "://[::1]"))
        try:
            with video_path.open("rb") as fh, httpx.Client(trust_env=not is_local, timeout=180.0) as client:
                resp = client.post(
                    url,
                    headers=headers,
                    data={
                        "platform": platform,
                        "caption": caption,
                        "title": str(metadata.get("title") or ""),
                        "tags": json.dumps(metadata.get("tags") or []),
                        "slot_id": str(metadata.get("slot_id") or ""),
                        "candidate_id": str(metadata.get("candidate_id") or ""),
                    },
                    files={"video": (video_path.name, fh, "video/mp4")},
                )
        except httpx.HTTPError as exc:
            raise PublishError(f"{platform.title()} webhook network error: {exc}", error_code="WEBHOOK_NET", error_class="transient")

        if resp.status_code >= 400:
            err_cls, code, _ = classify_publish_error(resp.text[:240], http_status=resp.status_code)
            raise PublishError(
                f"{platform.title()} webhook HTTP {resp.status_code}: {resp.text[:240]}",
                error_code=code,
                http_status=resp.status_code,
                error_class=err_cls,
            )

        body: Dict[str, Any] = {}
        try:
            body = resp.json()
        except Exception:
            pass
        return {
            "posted": True,
            "status": "webhook_sent",
            "remote_media_id": str(body.get("id") or body.get("media_id") or body.get("video_id") or body.get("publish_id") or ""),
            "remote_url": str(body.get("url") or body.get("permalink") or body.get(f"{platform}_url") or ""),
            "message": f"Delivered final Reel to {platform.title()} Webhook Bridge (HTTP {resp.status_code})!",
        }

    def test_webhook(self, platform: str) -> Dict[str, Any]:
        cfg = self.get_config()
        url = cfg.get(f"{platform}_webhook_url") or ""
        if not url:
            return {"ok": False, "status_code": 0, "message": f"No {platform} webhook URL configured."}
        headers = {"Content-Type": "application/json"}
        secret = cfg.get(f"{platform}_webhook_secret") or ""
        if secret:
            headers["Authorization"] = f"Bearer {secret}"
        resp = httpx.post(
            url,
            headers=headers,
            json={"event": f"couch_rot_{platform}_webhook_test", "timestamp": utc_now()},
            timeout=15.0,
        )
        return {
            "ok": resp.status_code < 400,
            "status_code": resp.status_code,
            "response_preview": resp.text[:240],
        }


META = MetaClient()
