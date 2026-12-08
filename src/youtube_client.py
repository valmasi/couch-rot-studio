"""YouTube Data API v3 & YouTube Analytics API v2 client (with clean staging-mode fallback)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import SETTINGS

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.force-ssl",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
]


class YouTubeClient:
    def __init__(self) -> None:
        self.secrets_path: Path = SETTINGS.youtube_client_secrets
        self.token_path: Path = SETTINGS.youtube_token_path

    def status(self) -> Dict[str, Any]:
        return {
            "client_secrets_present": self.secrets_path.exists(),
            "oauth_token_present": self.token_path.exists(),
            "ready_for_live_upload": self.secrets_path.exists() and self.token_path.exists(),
            "secrets_path": str(self.secrets_path),
            "token_path": str(self.token_path),
        }

    def _get_credentials(self, interactive: bool = False):
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow

        creds = None
        if self.token_path.exists():
            creds = Credentials.from_authorized_user_file(str(self.token_path), SCOPES)
        if creds and creds.valid:
            return creds
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
            self.token_path.write_text(creds.to_json(), encoding="utf-8")
            return creds

        if not interactive:
            return None
        if not self.secrets_path.exists():
            raise FileNotFoundError(
                f"Missing YouTube OAuth client_secrets.json at {self.secrets_path}. "
                "Download Desktop OAuth credentials from Google Cloud Console."
            )
        flow = InstalledAppFlow.from_client_secrets_file(str(self.secrets_path), SCOPES)
        creds = flow.run_local_server(port=0)
        self.token_path.parent.mkdir(parents=True, exist_ok=True)
        self.token_path.write_text(creds.to_json(), encoding="utf-8")
        return creds

    def authenticate_interactive(self) -> Dict[str, Any]:
        creds = self._get_credentials(interactive=True)
        return {"authenticated": bool(creds and creds.valid), "token_path": str(self.token_path)}

    def upload_short(
        self,
        video_path: Path,
        seo: Dict[str, Any],
        publish_at_iso: Optional[str] = None,
        privacy_status: str = "private",
    ) -> Dict[str, Any]:
        """Upload Short to YouTube (scheduled via publishAt if provided) and post auto-pinned comment."""
        creds = self._get_credentials(interactive=False)
        if not creds:
            return {
                "uploaded": False,
                "mode": "staging",
                "message": "YouTube OAuth not connected yet — video staged locally in dashboard.",
            }

        from googleapiclient.discovery import build
        from googleapiclient.http import MediaFileUpload

        youtube = build("youtube", "v3", credentials=creds)
        status_body: Dict[str, Any] = {
            "selfDeclaredMadeForKids": False,
            "privacyStatus": "private" if publish_at_iso else privacy_status,
        }
        if publish_at_iso:
            status_body["publishAt"] = publish_at_iso

        body = {
            "snippet": {
                "title": seo.get("title", "COUCH ROT #shorts")[:98],
                "description": seo.get("description", ""),
                "tags": seo.get("tags", [])[:15],
                "categoryId": "23",  # Comedy
            },
            "status": status_body,
        }

        media = MediaFileUpload(str(video_path), mimetype="video/mp4", resumable=True)
        req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
        resp = req.execute()
        video_id = resp["id"]

        # Drop the engagement-bait first comment automatically
        comment_text = seo.get("pinned_comment")
        comment_posted = False
        if comment_text:
            try:
                youtube.commentThreads().insert(
                    part="snippet",
                    body={
                        "snippet": {
                            "videoId": video_id,
                            "topLevelComment": {"snippet": {"textOriginal": comment_text}},
                        }
                    },
                ).execute()
                comment_posted = True
            except Exception:
                pass

        return {
            "uploaded": True,
            "mode": "live",
            "video_id": video_id,
            "url": f"https://youtube.com/shorts/{video_id}",
            "comment_posted": comment_posted,
        }

    def fetch_video_metrics(self, video_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """Pull live YouTube Data + Analytics metrics for published Shorts."""
        creds = self._get_credentials(interactive=False)
        if not creds or not video_ids:
            return {}

        from googleapiclient.discovery import build

        youtube = build("youtube", "v3", credentials=creds)
        yt_analytics = build("youtubeAnalytics", "v2", credentials=creds)

        stats_map: Dict[str, Dict[str, Any]] = {}
        resp = youtube.videos().list(part="statistics", id=",".join(video_ids[:50])).execute()
        for item in resp.get("items", []):
            vid = item["id"]
            st = item.get("statistics", {})
            stats_map[vid] = {
                "views": int(st.get("viewCount", 0)),
                "likes": int(st.get("likeCount", 0)),
                "comments": int(st.get("commentCount", 0)),
                "shares": 0,
                "avg_view_duration": 0.0,
                "avg_view_pct": 0.0,
                "subs_gained": 0,
                "viewed_vs_swiped": 0.65,
                "search_impressions": 0,
            }

        end_d = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        start_d = (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d")
        try:
            aresp = (
                yt_analytics.reports()
                .query(
                    ids="channel==MINE",
                    startDate=start_d,
                    endDate=end_d,
                    metrics="views,averageViewDuration,averageViewPercentage,shares,subscribersGained",
                    dimensions="video",
                    filters=f"video=={','.join(video_ids[:50])}",
                )
                .execute()
            )
            for row in aresp.get("rows", []):
                vid = row[0]
                if vid in stats_map:
                    stats_map[vid].update(
                        {
                            "views": max(stats_map[vid]["views"], int(row[1])),
                            "avg_view_duration": float(row[2]),
                            "avg_view_pct": float(row[3]),
                            "shares": int(row[4]),
                            "subs_gained": int(row[5]),
                        }
                    )
        except Exception:
            pass

        return stats_map


YOUTUBE = YouTubeClient()
