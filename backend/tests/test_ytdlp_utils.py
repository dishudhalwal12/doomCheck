"""yt-dlp YouTube client + cookie option regression tests (offline)."""

from __future__ import annotations

import deepfake_service as ds
import pytest
import ytdlp_utils as ydu


def test_youtube_options_use_non_web_clients_and_keep_other_args(monkeypatch):
    monkeypatch.delenv("YTDLP_YOUTUBE_PLAYER_CLIENTS", raising=False)
    options = {"extractor_args": {"youtube": {"lang": "en"}}}
    ydu.apply_ytdlp_options(options, "https://www.youtube.com/watch?v=TqciTYvNHmU")
    assert options["extractor_args"]["youtube"]["player_client"] == ["web_safari", "visionos"]
    assert options["extractor_args"]["youtube"]["lang"] == "en"


def test_non_youtube_url_does_not_get_youtube_clients():
    options: dict = {}
    ydu.apply_ytdlp_options(options, "https://x.com/user/status/123")
    assert "extractor_args" not in options


def test_client_override_and_cookie_configuration(monkeypatch, tmp_path):
    cookie_file = tmp_path / "cookies.txt"
    cookie_file.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    monkeypatch.setenv("YTDLP_YOUTUBE_PLAYER_CLIENTS", "web_safari, ios")
    monkeypatch.setenv("YTDLP_COOKIES_FILE", str(cookie_file))
    monkeypatch.setenv("YTDLP_COOKIES_FROM_BROWSER", "chrome:Profile 1")
    options: dict = {}
    ydu.apply_ytdlp_options(options, "https://youtu.be/TqciTYvNHmU")
    assert options["extractor_args"]["youtube"]["player_client"] == ["web_safari", "ios"]
    assert options["cookiefile"] == str(cookie_file)
    assert options["cookiesfrombrowser"] == ("chrome", "Profile 1", None, None)


def test_missing_cookie_file_is_optional_unless_strict(monkeypatch, tmp_path):
    missing = tmp_path / "missing.txt"
    monkeypatch.setenv("YTDLP_COOKIES_FILE", str(missing))
    monkeypatch.delenv("YTDLP_COOKIES_FROM_BROWSER", raising=False)
    options: dict = {}
    ydu.apply_ytdlp_options(options, "https://www.youtube.com/watch?v=TqciTYvNHmU")
    assert "cookiefile" not in options
    with pytest.raises(FileNotFoundError):
        ydu.apply_ytdlp_options({}, "https://x.com/a", raise_on_missing_cookie_file=True)


def test_deepfake_metadata_resolution_applies_youtube_clients(monkeypatch):
    captured: dict = {}

    class FakeYDL:
        def __init__(self, options):
            captured.update(options)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            return {"title": "ok", "duration": 42.0, "formats": []}

    monkeypatch.delenv("YTDLP_YOUTUBE_PLAYER_CLIENTS", raising=False)
    monkeypatch.delenv("YTDLP_COOKIES_FILE", raising=False)
    monkeypatch.delenv("YTDLP_COOKIES_FROM_BROWSER", raising=False)
    import yt_dlp

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    info = ds._resolve_video_info("https://www.youtube.com/watch?v=TqciTYvNHmU")
    assert info and info["duration"] == 42.0
    assert captured["extractor_args"]["youtube"]["player_client"] == ["web_safari", "visionos"]


def test_local_verdict_flags_deepfake_with_two_sharp_face_crops():
    verdict, reason = ds._local_deepfake_verdict(
        sharp_face_frames=2,
        ffpp_med=1.0,
        ai_hits=0,
        synthetic_detected=False,
        raiw_prob=0.0274,
        standalone=False,
    )
    assert verdict == "DEEPFAKE_DETECTED"
    assert reason == "ffpp_face_consensus"
    assert ds._local_deepfake_verdict(
        sharp_face_frames=1,
        ffpp_med=1.0,
        ai_hits=0,
        synthetic_detected=False,
        raiw_prob=0.0274,
        standalone=False,
    )[0] == "AUTHENTIC"
