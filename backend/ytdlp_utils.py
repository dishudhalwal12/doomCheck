"""Shared yt-dlp option helpers.

YouTube's default WEB player client increasingly returns "Sign in to confirm
you're not a bot" for datacenter/flagged IPs. The Safari/VisionOS clients
currently return playable formats without cookies, so every yt-dlp call site
(metadata, ranged clip download, subtitles, audio) must use the same client
profile plus the same cookie configuration.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_YOUTUBE_PLAYER_CLIENTS = ("web_safari", "visionos")
# One-shot 403 recovery profile (transcript audio download): when the
# default clients are rejected with HTTP 403, retrying once with the
# ``web_safari,tv`` extractor args + forced IPv4 frequently succeeds
# where a straight re-try fails identically.
ALTERNATE_YOUTUBE_PLAYER_CLIENTS = ("web_safari", "tv")
_YT_HOSTS = {"youtube.com", "youtu.be", "youtube-nocookie.com"}


def is_youtube_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower().strip(".")
    except ValueError:
        return False
    return host in _YT_HOSTS or any(host.endswith(f".{root}") for root in _YT_HOSTS)


def _youtube_player_clients() -> tuple[str, ...]:
    raw = os.getenv("YTDLP_YOUTUBE_PLAYER_CLIENTS", "").strip()
    if raw:
        clients = tuple(part.strip() for part in raw.split(",") if part.strip())
        if clients:
            return clients
    return DEFAULT_YOUTUBE_PLAYER_CLIENTS


def _parse_browser_spec(spec: str) -> tuple[str, str | None, str | None, str | None]:
    """Parse ``BROWSER[:PROFILE][::CONTAINER]`` into yt-dlp's tuple shape."""
    container: str | None = None
    if "::" in spec:
        spec, container = spec.split("::", 1)
    profile: str | None = None
    if ":" in spec:
        spec, profile = spec.split(":", 1)
    return (
        spec.strip() or "chrome",
        profile.strip() or None,
        None,
        (container or "").strip() or None,
    )


def apply_ytdlp_options(
    options: dict[str, Any],
    url: str,
    *,
    raise_on_missing_cookie_file: bool = False,
) -> dict[str, Any]:
    """Add YouTube client and cookie settings in place, returning ``options``."""
    if is_youtube_url(url):
        extractor_args = dict(options.get("extractor_args") or {})
        youtube_args = dict(extractor_args.get("youtube") or {})
        youtube_args["player_client"] = list(_youtube_player_clients())
        extractor_args["youtube"] = youtube_args
        options["extractor_args"] = extractor_args

    cookies_path = os.getenv("YTDLP_COOKIES_FILE", "").strip()
    if cookies_path:
        cookie_file = Path(cookies_path).expanduser()
        if cookie_file.is_file():
            options["cookiefile"] = str(cookie_file)
        elif raise_on_missing_cookie_file:
            raise FileNotFoundError(
                "YTDLP_COOKIES_FILE points to a file that does not exist. Check backend/.env."
            )

    browser_spec = os.getenv("YTDLP_COOKIES_FROM_BROWSER", "").strip()
    if browser_spec:
        options["cookiesfrombrowser"] = _parse_browser_spec(browser_spec)

    return options


def apply_alternate_youtube_client(options: dict[str, Any]) -> dict[str, Any]:
    """Switch ``options`` to the alternate-client 403-recovery profile in place.

    Equivalent to CLI ``--extractor-args "youtube:player_client=web_safari,tv"``
    plus ``--force-ipv4``. Returns ``options`` for chaining.
    """
    extractor_args = dict(options.get("extractor_args") or {})
    youtube_args = dict(extractor_args.get("youtube") or {})
    youtube_args["player_client"] = list(ALTERNATE_YOUTUBE_PLAYER_CLIENTS)
    extractor_args["youtube"] = youtube_args
    options["extractor_args"] = extractor_args
    options["force_ipv4"] = True
    return options
