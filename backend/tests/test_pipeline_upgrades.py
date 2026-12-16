"""Upgrade tests: provider auto-adaptation, fast lane, dedup, non-blocking stream."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import factcheck_service as fs
import main as doom_main
import pytest
import transcript_service as ts

GEMINI = fs.LLMConfig("k", "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.5-flash", 30)
GROQ = fs.LLMConfig("k", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile", 30)
GO = fs.LLMConfig("k", "https://opencode.ai/inference/go/openai/v1", "muse-ember-1.1", 30)


def _set_env_provider(monkeypatch, base_url, model):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", base_url)
    monkeypatch.setenv("LLM_MODEL", model)
    monkeypatch.delenv("LLM_FAST_MODEL", raising=False)
    monkeypatch.delenv("LLM_FAST_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("PART_CONCURRENCY", raising=False)
    monkeypatch.delenv("LLM_MAX_RPM", raising=False)


# --- Gemini 2.5 Flash auto-optimization ------------------------------------

def test_gemini_detection_and_reasoning_none(monkeypatch):
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    assert fs._is_gemini_endpoint(GEMINI)
    assert fs._is_gemini_flash(GEMINI)
    assert not fs._is_gemini_endpoint(GROQ)
    assert fs._reasoning_efforts_for(GEMINI, phase="phase1") == ("none",)
    assert fs._reasoning_efforts_for(GEMINI, phase="phase2") == ("none",)
    assert fs._reasoning_effort_for(GEMINI) == "none"
    # Explicit env still wins ("low" if configured).
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    assert fs._reasoning_efforts_for(GEMINI, phase="phase2") == ("low",)
    monkeypatch.setenv("LLM_REASONING_EFFORT", "off")
    assert fs._reasoning_efforts_for(GEMINI, phase="phase1") == ()


def test_gemini_budgets_and_rpm_defaults(monkeypatch):
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("LLM_MAX_TOKENS_PHASE1", raising=False)
    monkeypatch.delenv("LLM_MAX_TOKENS_PHASE2", raising=False)
    monkeypatch.delenv("LLM_MAX_RPM", raising=False)
    assert fs._phase_token_budget(GEMINI, "phase1") == 4096
    assert fs._phase_token_budget(GEMINI, "phase2") == 4096
    assert fs._llm_max_rpm(GEMINI) == 9.0
    assert fs._llm_max_rpm(GROQ) == 0.0
    assert fs._llm_max_rpm(GO) == 0.0
    monkeypatch.setenv("LLM_MAX_RPM", "0")
    assert fs._llm_max_rpm(GEMINI) == 0.0
    monkeypatch.setenv("LLM_MAX_RPM", "30")
    assert fs._llm_max_rpm(GEMINI) == 30.0


def test_gemini_part_concurrency_default_two(monkeypatch):
    _set_env_provider(monkeypatch, "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.5-flash")
    assert fs.get_part_concurrency() == 2
    monkeypatch.setenv("PART_CONCURRENCY", "4")
    assert fs.get_part_concurrency() == 4


def test_rpm_slot_spacing(monkeypatch):
    monkeypatch.setenv("LLM_MAX_RPM", "600")  # 0.1s spacing
    fs._RPM_NEXT_AT = 0.0
    start = time.monotonic()
    fs._wait_for_rpm_slot(GEMINI)
    fs._wait_for_rpm_slot(GEMINI)
    fs._wait_for_rpm_slot(GEMINI)
    elapsed = time.monotonic() - start
    assert elapsed >= 0.19  # 3rd slot waits ~2 intervals
    fs._RPM_NEXT_AT = 0.0
    monkeypatch.setenv("LLM_MAX_RPM", "0")
    start = time.monotonic()
    fs._wait_for_rpm_slot(GEMINI)
    assert time.monotonic() - start < 0.05


# --- Groq free-tier auto-optimization --------------------------------------

def test_groq_never_sends_reasoning_unless_explicit(monkeypatch):
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    assert fs._reasoning_efforts_for(GROQ, phase="phase1") == ()
    assert fs._reasoning_efforts_for(GROQ, phase="phase2") == ()
    assert fs._reasoning_effort_for(GROQ) is None
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    assert fs._reasoning_efforts_for(GROQ, phase="phase1") == ("low",)


def test_groq_budgets_and_concurrency_default(monkeypatch):
    _set_env_provider(monkeypatch, "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile")
    monkeypatch.delenv("LLM_MAX_TOKENS_PHASE1", raising=False)
    monkeypatch.delenv("LLM_MAX_TOKENS_PHASE2", raising=False)
    assert fs._phase_token_budget(GROQ, "phase1") == 2048
    assert fs._phase_token_budget(GROQ, "phase2") == 2048
    assert fs.get_part_concurrency() == 1


def test_groq_compact_evidence(monkeypatch):
    _set_env_provider(monkeypatch, "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile")
    long_snippet = "x" * 900
    rows = [
        {"title": f"T{i}", "url": f"https://example.com/{i}", "snippet": long_snippet}
        for i in range(8)
    ]
    monkeypatch.setattr(fs, "search_web", lambda q: [dict(r) for r in rows])
    claim = fs.ExtractedClaim(
        "Some claim text", "english query", 5, 10.0, 1, "ctx",
        primary_query_en="english query", counterevidence_query_en="counter query",
    )
    evidence = fs._search_claim_evidence(claim)
    assert 0 < len(evidence) <= 4
    assert all(len(e["snippet"]) <= 220 for e in evidence)


# --- 429 header parsing + capped wait --------------------------------------

def test_parse_duration_header_table():
    from email.utils import formatdate

    assert fs._parse_duration_header("7.66s") == pytest.approx(7.66)
    assert fs._parse_duration_header("1m2s") == 62.0
    assert fs._parse_duration_header("120") == 120.0
    assert fs._parse_duration_header("500ms") == pytest.approx(0.5)
    assert fs._parse_duration_header("") is None
    assert fs._parse_duration_header(None) is None
    future = formatdate(time.time() + 120, usegmt=True)
    parsed = fs._parse_duration_header(future)
    assert parsed is not None and 100 < parsed <= 120


def test_extract_retry_after_groq_reset_headers():
    class FakeResponse:
        headers = {"x-ratelimit-reset-tokens": "7.66s", "x-ratelimit-reset-requests": "1m2s"}

    class FakeExc(Exception):
        response = FakeResponse()

    assert fs._extract_retry_after(FakeExc()) == 62.0


def test_rate_limit_wait_capped(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_BASE_DELAY_SEC", "0.5")
    pacer = fs._Phase2Pacer()
    exc = fs.LLMRateLimitError(retry_after=100.0)
    assert fs._rate_limit_wait(exc, pacer, 0) == 25.0
    exc2 = fs.LLMRateLimitError(retry_after=3.0)
    assert fs._rate_limit_wait(exc2, pacer, 0) == 3.5
    plain = fs.FactCheckError("rate limit")
    assert fs._rate_limit_wait(plain, pacer, 0) == 0.5  # pacer exponential


# --- Part-1 fast lane + 180s windows + zero-retry default -------------------

def test_part1_cut_is_60s():
    cuts = fs._part_cut_points(600.0)
    assert cuts and cuts[0] == 60.0


def test_parts_2_to_5_180s_windows():
    chunks = [
        fs.TranscriptChunk(i + 1, float(i * 10), float(i * 10 + 9), f"sentence {i}")
        for i in range(90)
    ]
    windows_90 = fs._batch_chunks(chunks)
    windows_180 = fs._batch_chunks(chunks, window_sec=180.0)
    assert len(windows_180) < len(windows_90)
    assert windows_180[0][-1].end - windows_180[0][0].start > 150


def test_zero_claim_retry_off_by_default(monkeypatch):
    monkeypatch.delenv("ENABLE_ZERO_CLAIM_RETRY", raising=False)
    assert fs._zero_claim_retry_enabled() is False
    chunks = [
        fs.TranscriptChunk(1, 0.0, 35.0, "Welcome back to the show today friends."),
        fs.TranscriptChunk(2, 35.0, 70.0, "The WHO ruled out the lab leak for good in 2021."),
    ]
    calls = {"n": 0}

    def fake_chat(*args, **kwargs):
        calls["n"] += 1
        return {"claims": []}

    monkeypatch.setattr(fs, "_chat_json", fake_chat)
    config = fs.LLMConfig(api_key="test", base_url=None, model="fake", timeout=30.0)
    client = SimpleNamespace(close=lambda: None)
    assert fs.extract_claims(chunks, client, config) == []
    assert calls["n"] == 1  # primary only, no safety retry by default
    monkeypatch.setenv("ENABLE_ZERO_CLAIM_RETRY", "true")
    assert fs.extract_claims(chunks, client, config) == []
    assert calls["n"] == 3  # primary + safety, per window set (1 window) + repeat


def test_part1_cap_and_timing_log(monkeypatch, caplog):
    import logging

    monkeypatch.setenv("PART_CONCURRENCY", "1")
    segments = [
        {"start": float(i * 30), "end": float(i * 30 + 20), "text": f"Lecture sentence {i} about policy."}
        for i in range(10)
    ]
    config = fs.LLMConfig("k", None, "fake", 30)
    monkeypatch.setattr(fs, "get_llm_config", lambda: config)
    fake_client = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(fs, "_make_client", lambda cfg: fake_client)

    def fake_extract(chunks, client, cfg, **kwargs):
        start = float(chunks[0].start)
        return [
            fs.ExtractedClaim(
                claim=f"claim at {start} #{j}", search_query="policy",
                importance=9.0, trigger_sec=float(chunks[0].end) + j,
                chunk_id=chunks[0].chunk_id, context=chunks[0].text,
                assertion=f"claim at {start} #{j}",
            )
            for j in range(5)
        ]

    def fake_verify(selected, client, cfg, **kwargs):
        if kwargs.get("phase_callback") is not None:
            kwargs["phase_callback"]("search", {"claims": len(selected), "sources": 0})
            kwargs["phase_callback"]("verify", {"claims": len(selected), "sources": 3})
        return [{
            "trigger_sec": c.trigger_sec, "verdict": "FALSE", "sticker": "HULK_NO_CAP",
            "headline": "H", "claim": c.claim, "explanation": "E", "voice_script": "V", "sources": [],
        } for c in selected]

    monkeypatch.setattr(fs, "extract_claims", fake_extract)
    monkeypatch.setattr(fs, "_verify_claims_sequentially", fake_verify)
    with caplog.at_level(logging.INFO, logger="factcheck_service"):
        events = list(fs.iter_part_timelines(
            "https://www.youtube.com/watch?v=2gtgeTAdT5c", segments))
    part_events = [e for e in events if e["kind"] == "part"]
    part1 = [e for e in part_events if e["part"] == 1][0]
    assert len(part1["triggers"]) <= 3  # fast-lane cap
    assert "Phase-1:" in caplog.text and "Search:" in caplog.text and "Phase-2:" in caplog.text


# --- Tavily omitted when unset ----------------------------------------------

def test_tavily_omitted_when_unset(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    called = []
    monkeypatch.setattr(fs, "_search_ddgs", lambda q: called.append("ddgs") or [])
    monkeypatch.setattr(fs, "_search_google_news", lambda q: called.append("rss") or [])
    monkeypatch.setattr(fs, "_search_wikipedia", lambda q: called.append("wiki") or [])
    monkeypatch.setattr(fs, "_search_tavily", lambda q: called.append("tavily") or [])
    fs._search_query_multi("some query")
    assert set(called) == {"ddgs", "rss", "wiki"}


# --- Transcript: IP-block short-circuit + Whisper pin -----------------------

def test_ip_block_short_circuits_any_language(monkeypatch):
    called = {"any": False, "fallback": False}

    def blocked(video_id):
        raise ts.TranscriptUnavailableError("YouTube blocked the caption request from this network.")

    def any_lang(video_id):
        called["any"] = True
        return [{"start": 0.0, "end": 1.0, "text": "x"}]

    def fallbacks(url, video_id, caption_error, fallback_segments, **kwargs):
        called["fallback"] = True
        return ([{"start": 0.0, "end": 1.0, "text": "whispered"}], "whisper")

    monkeypatch.setattr(ts, "_fetch_youtube_captions", blocked)
    monkeypatch.setattr(ts, "_fetch_youtube_captions_any_language", any_lang)
    monkeypatch.setattr(ts, "_fetch_youtube_transcript_fallbacks", fallbacks)
    segments, kind = ts.fetch_transcript_with_source("https://www.youtube.com/watch?v=2gtgeTAdT5c")
    assert kind == "whisper"
    assert called["fallback"] is True
    assert called["any"] is False


def test_whisper_hindi_pin_helpers(monkeypatch):
    arabic_seg = [{"start": 0.0, "end": 1.0, "text": "مرحبا بالعالم هذا نص"}]
    latin_seg = [{"start": 0.0, "end": 1.0, "text": "hello world this is english"}]
    assert ts._needs_hindi_pin("ar", "हिंदी बहस", latin_seg) is True
    assert ts._needs_hindi_pin("ar", "English title", arabic_seg) is True
    assert ts._needs_hindi_pin("ur", None, arabic_seg) is True
    assert ts._needs_hindi_pin("hi", "हिंदी बहस", arabic_seg) is False
    assert ts._needs_hindi_pin("ar", "English title", latin_seg) is False
    assert ts._perso_arabic_share("hello") == 0.0
    assert ts._perso_arabic_share("مرحبا") == 1.0


def test_audio_download_403_hint_mentions_cookies(monkeypatch, tmp_path):
    monkeypatch.delenv("YTDLP_COOKIES_FILE", raising=False)

    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=True):
            raise Exception("unable to download video data: HTTP Error 403: Forbidden")

    monkeypatch.setattr(ts, "YoutubeDL", FakeYDL)
    with pytest.raises(ts.TranscriptUnavailableError) as caught:
        ts._download_audio("https://www.youtube.com/watch?v=ejfnOQHxBvM", str(tmp_path))
    detail = str(caught.value)
    assert "403" in detail
    assert "YTDLP_COOKIES_FILE" in detail


def test_mlx_whisper_opt_in_only(monkeypatch):
    monkeypatch.delenv("WHISPER_BACKEND", raising=False)
    assert ts._try_transcribe_mlx("/nonexistent.wav") is None
    monkeypatch.setenv("WHISPER_BACKEND", "mlx")
    # mlx-whisper is not a dependency of this environment: must fall back.
    assert ts._try_transcribe_mlx("/nonexistent.wav") is None


# --- In-flight dedup ---------------------------------------------------------

def test_inflight_transcript_dedup(monkeypatch):
    calls = {"n": 0}
    lock = threading.Lock()

    def fake_fetch(url, fallback_segments=None, warn_callback=None, video_title=None):
        with lock:
            calls["n"] += 1
            n = calls["n"]
        time.sleep(0.3)
        return ([{"start": 0.0, "end": 1.0, "text": f"seg {n}"}], "captions")

    monkeypatch.setattr(doom_main, "fetch_transcript_with_source", fake_fetch)
    payload = doom_main.AnalyzeRequest(url="https://www.youtube.com/watch?v=2gtgeTAdT5c")
    results = {}

    def run(name):
        results[name] = doom_main._resolve_segments(payload, payload.url)

    t1 = threading.Thread(target=run, args=("a",))
    t2 = threading.Thread(target=run, args=("b",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert calls["n"] == 1  # concurrent duplicate shared the leader job
    assert results["a"][0] == results["b"][0]
    # Sequential call re-resolves (dedup is not a cache).
    doom_main._resolve_segments(payload, payload.url)
    assert calls["n"] == 2


# --- Non-blocking stream -----------------------------------------------------

def _fake_timeline(url, segments, **kwargs):
    yield {"kind": "meta", "total_parts": 1, "duration_sec": 60.0}
    yield {"kind": "done", "timeline": {"url": url, "triggers": []}}


def test_stream_drains_steps_during_slow_resolution(monkeypatch):
    from fastapi.testclient import TestClient

    def slow_resolve(payload, url, warn_callback=None):
        if warn_callback:
            warn_callback("Groq Whisper unavailable — falling back to local transcription")
        time.sleep(1.2)
        return ([{"start": 0.0, "end": 1.0, "text": "x"}], False, "captions")

    monkeypatch.setattr(doom_main, "_resolve_segments", slow_resolve)
    monkeypatch.setattr(doom_main, "iter_part_timelines", _fake_timeline)
    monkeypatch.setattr(doom_main, "ensure_llm_configured", lambda: None)
    doom_main._ANALYZE_RATE_LIMITER.reset()
    client = TestClient(doom_main.app)
    started = time.monotonic()
    lines = []
    with client.stream(
        "POST", "/analyze/stream",
        json={"url": "https://www.youtube.com/watch?v=2gtgeTAdT5c"},
    ) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if not line:
                continue
            lines.append((time.monotonic() - started, json.loads(line)))
            if len(lines) >= 2:
                break
    assert "unavailable" in lines[0][1]["message"]  # honest no-hint label
    assert lines[1][1]["type"] == "step"
    assert lines[1][0] < 1.1  # warn step arrived while resolution still blocked


def test_hint_waterfall_harness():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required for the hint waterfall harness")
    repo_root = Path(__file__).resolve().parents[2]
    harness = repo_root / "backend" / "tests" / "hint_waterfall_harness.js"
    result = subprocess.run(
        [node, str(harness)], cwd=str(repo_root),
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "PASS hint waterfall harness" in result.stdout


def test_stream_hint_label_when_segments_present(monkeypatch):
    from fastapi.testclient import TestClient

    def fake_resolve(payload, url, warn_callback=None):
        return ([{"start": 0.0, "end": 1.0, "text": "x"}], True, "extension_hint")

    monkeypatch.setattr(doom_main, "_resolve_segments", fake_resolve)
    monkeypatch.setattr(doom_main, "iter_part_timelines", _fake_timeline)
    monkeypatch.setattr(doom_main, "ensure_llm_configured", lambda: None)
    doom_main._ANALYZE_RATE_LIMITER.reset()
    client = TestClient(doom_main.app)
    segs = [{"start": float(i), "end": float(i + 1), "text": "word " * 3} for i in range(12)]
    with client.stream(
        "POST", "/analyze/stream",
        json={"url": "https://www.youtube.com/watch?v=2gtgeTAdT5c", "transcript_segments": segs},
    ) as resp:
        first = json.loads(next(resp.iter_lines()))
    assert first["message"] == "Receiving browser subtitles…"
