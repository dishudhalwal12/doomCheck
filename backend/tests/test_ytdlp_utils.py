"""yt-dlp YouTube client + cookie option regression tests (offline)."""

from __future__ import annotations

import base64
import unittest.mock as mock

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


def test_sharp_face_min_frames_is_two():
    # PR #3 lowered the FF++ sharp-crop consensus bar 3 -> 2 for short
    # captures; our frames pipeline must activate FF++ with exactly 2.
    assert ds._SHARP_FACE_MIN_FRAMES == 2
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")

    frame = np.full((200, 200, 3), 128, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", frame)
    assert ok
    b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    svc = ds  # ds is deepfake_service (imported at module top)
    with mock.patch.dict("os.environ", {"DEEPFAKE_FFPP_ENABLED": "true"}), mock.patch.object(
        svc, "_new_frame_tracker", lambda: None
    ), mock.patch.object(
        svc, "_detect_face_box", lambda f: (10, 10, 150, 150)
    ), mock.patch.object(svc, "_is_sharp_crop", lambda c: True), mock.patch.object(
        svc, "_ffpp_fake_probabilities", lambda crops: [0.95] * len(crops)
    ), mock.patch.object(svc, "_gend_fake_probabilities", lambda crops: [None] * len(crops)), mock.patch.object(
        svc, "_v2_face_fake_probabilities", lambda crops: [None] * len(crops)
    ), mock.patch.object(svc, "_vit_fake_probabilities", lambda crops: [0.1] * len(crops)), mock.patch.object(
        svc, "_secondary_siglip2_probabilities", lambda crops: [None] * len(crops)
    ), mock.patch.object(svc, "_raiw_classify_frames", lambda frames: [None] * len(frames)):
        result = svc.analyze_video_frames_base64([b64, b64], [0.0, 0.8], "canvas")
    assert result["ffpp_score"] == pytest.approx(0.95)
    assert result["sharp_face_frames"] == 2
