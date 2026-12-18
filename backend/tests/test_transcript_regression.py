"""Regression tests: transcript stalls (Whisper loops/lock, yt-dlp 403, disconnect).

Covers the anti-loop Whisper kwargs (signature-guarded), the 60s Whisper
wall-clock ceiling, cancel checks between segments, timed _WHISPER_LOCK
acquisition, the 25s-bounded yt-dlp download with its one-shot
alternate-client 403 retry, /analyze/stream disconnect abort, and the
capped LLM client timeout.
"""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import factcheck_service as fs
import main as doom_main
import pytest
import transcript_service as ts
import ytdlp_utils as ydu

_WATCH = "https://www.youtube.com/watch?v=2gtgeTAdT5c"


class _Seg:
    def __init__(self, text, start=0.0, end=1.0):
        self.text = text
        self.start = start
        self.end = end


def _audio_file(tmp_path):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"fake-audio")
    return str(audio)


# ---------------------------------------------------------------------------
# Whisper anti-loop kwargs + signature guard
# ---------------------------------------------------------------------------


def test_whisper_anti_loop_kwargs_passed(monkeypatch, tmp_path):
    captured = {}

    class FakeModel:
        def transcribe(self, path, **kwargs):
            captured.update(kwargs)
            return iter([_Seg("hello world")]), None

    monkeypatch.setattr(ts, "_get_whisper_model_locked", lambda: FakeModel())
    segments = ts._transcribe_audio(_audio_file(tmp_path))
    assert segments[0]["text"] == "hello world"
    assert captured["condition_on_previous_text"] is False
    assert captured["no_speech_threshold"] == 0.6
    assert captured["compression_ratio_threshold"] == 2.4
    assert captured["repetition_penalty"] == 1.1


def test_whisper_unsupported_kwargs_filtered_by_signature(monkeypatch, tmp_path):
    captured = {}

    class OldModel:
        # Pre-anti-loop faster-whisper surface: no **kwargs, no new options.
        def transcribe(self, path, vad_filter=False, beam_size=5, task=None,
                       language=None, initial_prompt=None):
            captured.update(vad_filter=vad_filter, beam_size=beam_size, task=task)
            return iter([_Seg("hello world")]), None

    monkeypatch.setattr(ts, "_get_whisper_model_locked", lambda: OldModel())
    segments = ts._transcribe_audio(_audio_file(tmp_path))
    assert segments[0]["text"] == "hello world"  # never raised TypeError
    assert captured == {"vad_filter": True, "beam_size": 1, "task": "translate"}


# ---------------------------------------------------------------------------
# Whisper wall-clock ceiling + cancel between segments
# ---------------------------------------------------------------------------


def test_whisper_wall_clock_ceiling(monkeypatch, tmp_path):
    class SlowModel:
        def transcribe(self, path, **kwargs):
            def gen():
                yield _Seg("first", 0.0, 1.0)
                time.sleep(0.15)
                yield _Seg("second", 1.0, 2.0)

            return gen(), None

    monkeypatch.setattr(ts, "_get_whisper_model_locked", lambda: SlowModel())
    monkeypatch.setattr(ts, "_WHISPER_MAX_SECONDS", 0.05)
    with pytest.raises(ts.TranscriptUnavailableError) as caught:
        ts._transcribe_audio(_audio_file(tmp_path))
    assert "timed out" in str(caught.value)


def test_whisper_cancel_between_segments(monkeypatch, tmp_path):
    cancel_event = threading.Event()

    class CancellingModel:
        def transcribe(self, path, **kwargs):
            def gen():
                yield _Seg("first", 0.0, 1.0)
                cancel_event.set()
                yield _Seg("second", 1.0, 2.0)

            return gen(), None

    monkeypatch.setattr(ts, "_get_whisper_model_locked", lambda: CancellingModel())
    with pytest.raises(ts.TranscriptUnavailableError) as caught:
        ts._transcribe_audio(_audio_file(tmp_path), cancel_event=cancel_event)
    assert "cancelled" in str(caught.value)


def test_whisper_lock_acquire_times_out(monkeypatch):
    monkeypatch.setattr(ts, "_WHISPER_LOCK_TIMEOUT_SEC", 0.3)
    assert ts._WHISPER_LOCK.acquire(timeout=1)
    try:
        with pytest.raises(ts.TranscriptUnavailableError) as caught:
            ts._acquire_whisper_lock()
        assert "Timed out waiting for local Whisper" in str(caught.value)
    finally:
        ts._WHISPER_LOCK.release()


def test_whisper_lock_acquire_cancelled_while_waiting(monkeypatch):
    monkeypatch.setattr(ts, "_WHISPER_LOCK_TIMEOUT_SEC", 30.0)
    cancel_event = threading.Event()
    cancel_event.set()
    assert ts._WHISPER_LOCK.acquire(timeout=1)
    try:
        with pytest.raises(ts.TranscriptUnavailableError) as caught:
            ts._acquire_whisper_lock(cancel_event=cancel_event)
        assert "cancelled while waiting" in str(caught.value)
    finally:
        ts._WHISPER_LOCK.release()


# ---------------------------------------------------------------------------
# yt-dlp: alternate-client 403 retry + 25s bounded attempts
# ---------------------------------------------------------------------------


def test_alternate_youtube_client_profile():
    options = ydu.apply_alternate_youtube_client({})
    assert options["extractor_args"]["youtube"]["player_client"] == ["web_safari", "tv"]
    assert options["force_ipv4"] is True


def test_ytdlp_403_retries_once_with_alternate_client(monkeypatch, tmp_path):
    attempts = []

    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=True):
            attempts.append(dict(self.options))
            if len(attempts) == 1:
                raise Exception("unable to download video data: HTTP Error 403: Forbidden")
            out = tmp_path / "audio.m4a"
            out.write_bytes(b"fake-audio")
            return {}

    monkeypatch.delenv("YTDLP_COOKIES_FILE", raising=False)
    monkeypatch.delenv("YTDLP_COOKIES_FROM_BROWSER", raising=False)
    monkeypatch.setattr(ts, "YoutubeDL", FakeYDL)
    warns = []
    path = ts._download_audio(
        _WATCH, str(tmp_path), warn_callback=warns.append
    )
    assert path.endswith("audio.m4a")
    assert len(attempts) == 2
    assert attempts[1]["extractor_args"]["youtube"]["player_client"] == ["web_safari", "tv"]
    assert attempts[1]["force_ipv4"] is True
    assert any("alternate YouTube client" in w for w in warns)


def test_ytdlp_download_timeout_is_bounded(monkeypatch, tmp_path):
    class SlowYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=True):
            time.sleep(1.0)
            return {}

    monkeypatch.delenv("YTDLP_COOKIES_FILE", raising=False)
    monkeypatch.delenv("YTDLP_COOKIES_FROM_BROWSER", raising=False)
    monkeypatch.setattr(ts, "YoutubeDL", SlowYDL)
    monkeypatch.setattr(ts, "_YTDLP_DOWNLOAD_TIMEOUT_SEC", 0.15)
    started = time.monotonic()
    with pytest.raises(ts.TranscriptUnavailableError) as caught:
        ts._download_audio(_WATCH, str(tmp_path))
    assert time.monotonic() - started < 1.0
    assert "timed out" in str(caught.value)


# ---------------------------------------------------------------------------
# /analyze/stream disconnect abort
# ---------------------------------------------------------------------------


def test_stream_disconnect_aborts_resolution(monkeypatch):
    observed = {}

    def slow_resolve(payload, url, warn_callback=None, cancel_event=None):
        observed["cancel_event"] = cancel_event
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                break
            time.sleep(0.02)
        return ([{"start": 0.0, "end": 1.0, "text": "x"}], False, "captions")

    monkeypatch.setattr(doom_main, "_resolve_segments", slow_resolve)
    monkeypatch.setattr(doom_main, "ensure_llm_configured", lambda: None)
    doom_main._ANALYZE_RATE_LIMITER.reset()
    fake_request = SimpleNamespace(
        headers={},
        client=SimpleNamespace(host="127.0.0.1"),
        is_disconnected=lambda: True,
    )
    payload = doom_main.AnalyzeRequest(url=_WATCH)
    response = doom_main.analyze_stream(payload, fake_request)

    async def _collect():
        return [chunk async for chunk in response.body_iterator]

    started = time.monotonic()
    lines = asyncio.run(_collect())
    assert time.monotonic() - started < 2.0
    assert observed["cancel_event"] is not None
    deadline = time.monotonic() + 2
    while not observed["cancel_event"].is_set() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert observed["cancel_event"].is_set()
    assert all('"done"' not in str(line) for line in lines)


# ---------------------------------------------------------------------------
# LLM client timeout ceiling
# ---------------------------------------------------------------------------


def test_llm_client_timeout_capped_at_60s(monkeypatch):
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(fs, "OpenAI", FakeOpenAI)
    slow = fs.LLMConfig(api_key="k", base_url="https://example.com/v1",
                          model="m", timeout=120.0)
    fs._make_client(slow)
    assert captured["timeout"] == 60.0
    assert captured["max_retries"] == 1
    fast = fs.LLMConfig(api_key="k", base_url="https://example.com/v1",
                          model="m", timeout=30.0)
    fs._make_client(fast)
    assert captured["timeout"] == 30.0


def test_whisper_model_size_alias(monkeypatch):
    monkeypatch.delenv("WHISPER_MODEL", raising=False)
    monkeypatch.setenv("WHISPER_MODEL_SIZE", "tiny")
    assert ts._whisper_model_name() == "tiny"
    monkeypatch.setenv("WHISPER_MODEL", "small")
    assert ts._whisper_model_name() == "small"  # WHISPER_MODEL wins
    monkeypatch.delenv("WHISPER_MODEL", raising=False)
    monkeypatch.delenv("WHISPER_MODEL_SIZE", raising=False)
    assert ts._whisper_model_name() == "base"
