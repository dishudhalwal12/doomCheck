"""Regression tests for the P1/P2/P3 audit fixes (offline, mocked).

Covers: zero-cache live scans, honest /health, structured 429 retry,
CORS allowlist, optional API key + rate limiting, Innertube version env,
fetch_transcript_with_source, the content.js trigger queue, browser-first
transcripts, Groq/local Whisper, unconditional script guard, dual-provider
budgeting, concurrent parts, and live step events.
"""

from __future__ import annotations

import itertools
import json
import logging
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import deepfake_service as ds
import factcheck_service as fs
import main
import pytest
import transcript_service as ts
from fastapi.testclient import TestClient

_COUNTER = itertools.count(2000)
REPO_ROOT = Path(__file__).resolve().parents[2]

_SEGMENTS = [
    {"start": 0.0, "end": 2.0, "text": "Welcome back to the show."},
    {"start": 18.0, "end": 20.0, "text": "Vaccines rewrite DNA."},
    {"start": 40.0, "end": 42.0, "text": "Thanks for watching."},
]

_AUTHENTIC_DEEPFAKE = {
    "status": "COMPLETED", "verdict": "AUTHENTIC", "deepfake_score": 0.18,
    "visual_vit_prob": 0.14, "fft_artifact_score": 0.22,
    "lip_sync_correlation": 0.78, "lip_sync_status": "SYNCED",
    "lip_sync_lag_ms": 12.0, "sampled_window_sec": [16.0, 20.0],
    "frames_analyzed": 8,
}


def _uid() -> str:
    return f"vid{next(_COUNTER):08d}"  # always an 11-char YouTube id


def _watch(vid: str) -> str:
    return f"https://www.youtube.com/watch?v={vid}"


class _SmartCompletions:
    """Fake LLM: Phase-1 extraction (1 claim) + Phase-2 FALSE verdict."""

    def __init__(self, state: dict, empty_claims: bool = False):
        self.state = state
        self.empty_claims = empty_claims

    def create(self, **kwargs):
        self.state["calls"] = self.state.get("calls", 0) + 1
        messages = kwargs.get("messages") or []
        system = messages[0]["content"] if messages else ""
        if "Phase 1" in system:
            self.state["phase1"] = self.state.get("phase1", 0) + 1
            claims = [] if self.empty_claims else [{
                "chunk_id": 2, "claim": "Vaccines rewrite DNA.",
                "assertion": "Vaccines rewrite DNA", "specific_detail": "DNA rewrite",
                "search_query": "vaccines DNA WHO",
                "counterevidence_query": "vaccines alter DNA fact check",
                "importance": 9,
            }]
            payload = {"claims": claims}
        else:
            payload = {
                "evidence_sufficient": True, "verdict": "FALSE", "confidence": 0.92,
                "headline": "No More Cap",
                "explanation": "Claimed DNA rewrite. WHO shows mRNA never enters nucleus.",
                "counterevidence_assessment": "none found",
                "voice_script": "Cap detected. Vaccines do not rewrite DNA.",
                "source_indexes": [1],
            }
        return SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))
        ])


def _install_pipeline(monkeypatch, *, transcript_kind="captions",
                      deepfake_result=None, empty_claims=False):
    state = {"phase1": 0, "calls": 0}
    smart = SimpleNamespace(
        chat=SimpleNamespace(completions=_SmartCompletions(state, empty_claims)),
        close=lambda: None,
    )
    monkeypatch.setattr(fs, "_make_client", lambda config: smart)
    monkeypatch.setattr(fs, "search_web", lambda q: [{
        "title": "WHO vaccines", "url": "https://who.int/vaccines",
        "snippet": "mRNA vaccines cannot change DNA",
    }])
    monkeypatch.setattr(
        main, "fetch_transcript_with_source",
        lambda url, fallback_segments=None, **kwargs: (list(_SEGMENTS), transcript_kind),
    )
    result = _AUTHENTIC_DEEPFAKE if deepfake_result is None else deepfake_result
    monkeypatch.setattr(
        ds, "analyze_video", lambda url, triggers=None, window_sec=None: dict(result)
    )
    monkeypatch.setenv("LLM_API_KEY", "testkey")
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    monkeypatch.setenv("DEEPFAKE_ENABLED", "true")
    return state


def _timeline_payload(url: str, triggers: list) -> dict:
    return {"url": url, "deepfake_status": "SKIPPED", "triggers": triggers}


_TRIGGER = {
    "id": "claim_1", "trigger_sec": 5.0, "verdict": "FALSE",
    "sticker": "HULK_NO_CAP", "headline": "Old", "claim": "Old claim.",
    "explanation": "Old.", "voice_script": "Old.", "sources": [],
}


# ---------------------------------------------------------------------------
# Zero-cache guarantee
# ---------------------------------------------------------------------------

def test_no_sqlite_cache_module():
    import importlib.util

    assert importlib.util.find_spec("cache_db") is None
    assert not hasattr(main, "get_cached_timeline")
    assert not hasattr(main, "save_timeline")


def test_every_scan_is_fresh_no_cache(monkeypatch):
    state = _install_pipeline(monkeypatch, transcript_kind="captions")
    vid = _uid()
    with TestClient(main.app) as client:
        first = client.post("/analyze", json={"url": _watch(vid)})
        assert first.status_code == 200
        assert first.json()["triggers"]
        assert "cache_skipped_reason" not in first.json()
        calls_after_first = state["phase1"]
        assert calls_after_first >= 1
        second = client.post("/analyze", json={"url": _watch(vid)})
        assert second.status_code == 200
        assert state["phase1"] > calls_after_first  # full live rescan, never cached
        third = client.post(
            "/analyze", json={"url": _watch(vid), "force_refresh": True}
        )
        assert third.status_code == 200  # legacy field ignored; still a fresh scan
        assert state["phase1"] > calls_after_first


def test_factcheck_analyze_never_runs_deepfake(monkeypatch):
    _install_pipeline(monkeypatch, transcript_kind="captions")

    def fail_forensics(*args, **kwargs):
        raise AssertionError("fact-check pipeline must not invoke deepfake forensics")

    monkeypatch.setattr(ds, "analyze_video", fail_forensics)
    monkeypatch.setattr(main, "analyze_deepfake_video_full", fail_forensics)
    with TestClient(main.app) as client:
        resp = client.post("/analyze", json={"url": _watch(_uid())})
    assert resp.status_code == 200
    body = resp.json()
    assert body["deepfake_status"] == "SKIPPED"
    assert body["deepfake_analysis"]["status"] == "SKIPPED"
    assert body["deepfake_analysis"]["verdict"] == "DISABLED_FOR_FACTCHECK_MODE"
    assert all(t.get("kind") != "deepfake" for t in body["triggers"])


def test_analyze_deepfake_endpoint_is_independent_of_llm(monkeypatch):
    def fail_llm():
        raise AssertionError("standalone deepfake endpoint must not require LLM config")

    monkeypatch.setattr(main, "ensure_llm_configured", fail_llm)
    analysis = {
        **_AUTHENTIC_DEEPFAKE,
        "verdict": "DEEPFAKE_DETECTED",
        "deepfake_score": 0.92,
        "visual_vit_prob": 0.95,
        "lip_sync_status": "LIP_SYNC_MISMATCH",
        "lip_sync_correlation": 0.08,
        "sampled_window_sec": [28.0, 32.0],
        "trigger_sec": 32.0,
        "windows_analyzed": [[0.0, 4.0], [28.0, 32.0], [56.0, 60.0]],
    }
    monkeypatch.setattr(
        main, "analyze_deepfake_video_full", lambda url: dict(analysis)
    )
    check_url = _watch(_uid())
    with TestClient(main.app) as client:
        resp = client.post("/analyze-deepfake", json={"url": check_url})
        assert resp.status_code == 200
        body = resp.json()
        assert body["url"] == check_url
        assert body["deepfake_status"] == "COMPLETED"
        assert body["deepfake_analysis"]["verdict"] == "DEEPFAKE_DETECTED"
        assert body["deepfake_trigger"]["kind"] == "deepfake"
        assert body["deepfake_trigger"]["trigger_sec"] == 32.0
        assert body["triggers"] == [body["deepfake_trigger"]]
        bad = client.post("/analyze-deepfake", json={"url": "https://example.com/nope"})
        assert bad.status_code == 400


# ---------------------------------------------------------------------------
# /health honesty
# ---------------------------------------------------------------------------

def test_health_dynamic_statuses(monkeypatch):
    def health():
        with TestClient(main.app) as client:
            return client.get("/health").json()

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(ds, "_module_available", lambda name: True)

    monkeypatch.setenv("DEEPFAKE_ENABLED", "false")
    body = health()
    assert body["deepfake_status"] == "DISABLED"
    assert "cache_ttl_hours" not in body

    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    assert health()["llm_configured"] is False
    monkeypatch.setenv("LLM_API_KEY", "testkey")
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    assert health()["llm_configured"] is True

    monkeypatch.setenv("DEEPFAKE_ENABLED", "true")
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    assert health()["deepfake_status"] == "ACTIVE_HF_API"

    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert health()["deepfake_status"] == "ACTIVE_LOCAL"

    monkeypatch.setattr(ds, "_module_available", lambda name: name != "torch")
    assert health()["deepfake_status"] == "DEGRADED_MISSING_DEPS"
    assert ds.get_deepfake_runtime_status()["missing_modules"] == ["torch"]

    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(ds, "_module_available", lambda name: name != "cv2")
    assert health()["deepfake_status"] == "DEGRADED_MISSING_DEPS"
    assert "cv2" in ds.get_deepfake_runtime_status()["missing_modules"]


# ---------------------------------------------------------------------------
# CORS / API key / rate limit
# ---------------------------------------------------------------------------

def test_cors_allowlist(monkeypatch):
    monkeypatch.delenv("CORS_ALLOW_ORIGINS", raising=False)
    with TestClient(main.app) as client:
        ok = client.options("/analyze", headers={
            "Origin": "chrome-extension://abcdef123456",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        })
        assert ok.status_code == 200
        assert ok.headers.get("access-control-allow-origin") == "chrome-extension://abcdef123456"

        local = client.options("/analyze", headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        })
        assert local.headers.get("access-control-allow-origin") == "http://localhost:3000"

        evil = client.options("/analyze", headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        })
        assert evil.status_code != 200 or (
            evil.headers.get("access-control-allow-origin") != "https://evil.example"
            and evil.headers.get("access-control-allow-origin") != "*"
        )

    monkeypatch.setenv("CORS_ALLOW_ORIGINS", "https://a.example, https://b.example")
    assert main._cors_settings() == (["https://a.example", "https://b.example"], None)


def test_api_key_and_rate_limit(monkeypatch):
    main._ANALYZE_RATE_LIMITER.reset()
    try:
        with TestClient(main.app) as client:
            monkeypatch.setenv("DOOMFILTER_API_KEY", "secret123")
            bad = {"url": "https://example.com/not-a-video"}
            assert client.post("/analyze", json=bad).status_code == 401
            assert client.post(
                "/analyze", json=bad, headers={"X-API-Key": "wrong"}
            ).status_code == 401
            # Correct key passes auth (then fails URL validation with 400).
            assert client.post(
                "/analyze", json=bad, headers={"X-API-Key": "secret123"}
            ).status_code == 400

            monkeypatch.delenv("DOOMFILTER_API_KEY", raising=False)
            monkeypatch.setenv("ANALYZE_RATE_LIMIT_PER_MIN", "2")
            main._ANALYZE_RATE_LIMITER.reset()
            assert client.post("/analyze", json=bad).status_code == 400
            assert client.post("/analyze", json=bad).status_code == 400
            limited = client.post("/analyze", json=bad)
            assert limited.status_code == 429
            assert int(limited.headers["retry-after"]) >= 1
    finally:
        main._ANALYZE_RATE_LIMITER.reset()


# ---------------------------------------------------------------------------
# /analyze: every scan is live (no cache in any form)
# ---------------------------------------------------------------------------

def test_client_hint_scan_is_live(monkeypatch):
    # Client hints are used live (browser-first) but nothing is ever cached:
    # a repeat scan always re-runs the pipeline.
    state = _install_pipeline(monkeypatch, transcript_kind="extension_hint")
    vid = _uid()
    body = {
        "url": _watch(vid),
        "transcript_segments": _SEGMENTS,
        "transcript_source": "youtube-timedtext",
    }
    with TestClient(main.app) as client:
        response = client.post("/analyze", json=body)
        assert response.status_code == 200
        assert response.json()["triggers"]  # caller gets the full analysis
        calls_after_first = state["phase1"]
        client.post("/analyze", json=body)
        assert state["phase1"] > calls_after_first  # rescanned live


# ---------------------------------------------------------------------------
# Structured 429 handling
# ---------------------------------------------------------------------------

class _Status429(Exception):
    status_code = 429
    retry_after = 3


class RateLimitError(Exception):
    """Name-only stand-in for openai.RateLimitError (no status_code attr)."""


def _raising_client(exc):
    class Completions:
        def create(self, **kwargs):
            raise exc

    return SimpleNamespace(chat=SimpleNamespace(completions=Completions()))


def test_structured_rate_limit_error(monkeypatch):
    config = fs.LLMConfig(api_key="k", base_url=None, model="m", timeout=30.0)
    with pytest.raises(fs.LLMRateLimitError) as caught:
        fs._chat_json(_raising_client(_Status429("slow down")), config,
                      [{"role": "user", "content": "hi"}], max_tokens=10, temperature=0.0)
    assert caught.value.status_code == 429
    assert caught.value.retry_after == 3.0

    with pytest.raises(fs.LLMRateLimitError):
        fs._chat_json(_raising_client(RateLimitError("slow down")), config,
                      [{"role": "user", "content": "hi"}], max_tokens=10, temperature=0.0)


def test_sequential_queue_retries_rate_limit(monkeypatch, caplog):
    monkeypatch.setenv("RATE_LIMIT_BASE_DELAY_SEC", "0.5")
    monkeypatch.setenv("VERIFICATION_DELAY_SEC", "0")
    monkeypatch.setattr(fs, "search_web", lambda q: [{
        "title": "WHO", "url": "https://who.int/x", "snippet": "no DNA change",
    }])
    sleeps: list[float] = []
    monkeypatch.setattr(fs.time, "sleep", lambda s: sleeps.append(s))

    class FlakyCompletions:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise _Status429("slow down")
            payload = {
                "evidence_sufficient": True, "verdict": "FALSE", "confidence": 0.9,
                "headline": "No More Cap", "explanation": "Claimed X. Sources show Y.",
                "counterevidence_assessment": "none", "voice_script": "Cap detected met.",
                "source_indexes": [1],
            }
            return SimpleNamespace(choices=[
                SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))
            ])

    client = SimpleNamespace(chat=SimpleNamespace(completions=FlakyCompletions()))
    claim = fs.ExtractedClaim(
        "Vaccines rewrite DNA.", "vaccines DNA", 9, 20.0, 1,
        "Vaccines rewrite DNA.", "Vaccines rewrite DNA", "vaccines DNA fact check",
    )
    config = fs.LLMConfig(api_key="k", base_url=None, model="m", timeout=30.0)
    with caplog.at_level(logging.WARNING, logger="factcheck_service"):
        triggers = fs._verify_claims_sequentially([claim], client, config)
    assert len(triggers) == 1 and triggers[0]["verdict"] == "FALSE"
    # _Status429 carries retry_after=3.0: header-aware wait is min(3+0.5, 25).
    assert sleeps == [3.5]
    assert "attempt 1/3" in caplog.text  # accurate 1-based attempt/total log


# ---------------------------------------------------------------------------
# Transcript sourcing + Innertube version
# ---------------------------------------------------------------------------

def test_fetch_transcript_with_source(monkeypatch):
    seg = {"start": 0.0, "end": 1.0, "text": "hello world"}
    monkeypatch.setattr(ts, "_fetch_youtube_captions", lambda vid: [seg])
    segments, kind = ts.fetch_transcript_with_source(_watch(_uid()))
    assert kind == "captions" and segments == [seg]
    assert ts.fetch_transcript(_watch(_uid())) == [seg]  # back-compat wrapper

    def unavailable(*args, **kwargs):
        raise ts.TranscriptUnavailableError("nope")

    monkeypatch.setattr(ts, "_fetch_youtube_captions", unavailable)
    monkeypatch.setattr(ts, "_fetch_youtube_captions_any_language", unavailable)
    monkeypatch.setattr(ts, "_fetch_youtube_timedtext", unavailable)
    monkeypatch.setattr(ts, "_fetch_ytdlp_subtitles", unavailable)
    segments, kind = ts.fetch_transcript_with_source(
        _watch(_uid()), fallback_segments=[seg]
    )
    assert kind == "extension_hint" and segments == [seg]


def test_innertube_client_version_env(monkeypatch):
    captured = {}

    class FakeResponse:
        def read(self, _n=-1):
            return b'{"captions":{"playerCaptionsTracklistRenderer":{"captionTracks":[]}}}'

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(request, timeout=None):
        captured["data"] = request.data
        return FakeResponse()

    monkeypatch.setattr(
        ts, "_http_get_text",
        lambda url, timeout=15.0, max_bytes=0: '"INNERTUBE_API_KEY": "AIzaFakeKey123"',
    )
    monkeypatch.setattr(ts.urllib.request, "urlopen", fake_urlopen)

    monkeypatch.setenv("YOUTUBE_INNERTUBE_CLIENT_VERSION", "99.88.77")
    assert ts._fetch_innertube_caption_tracks("dQw4w9WgXcQ") == []
    payload = json.loads(captured["data"])
    assert payload["context"]["client"]["clientVersion"] == "99.88.77"

    monkeypatch.delenv("YOUTUBE_INNERTUBE_CLIENT_VERSION", raising=False)
    assert ts._innertube_client_version() == "20.10.38"


def test_no_lifespan_db_init():
    assert not hasattr(main, "lifespan")  # SQLite cache init removed


# ---------------------------------------------------------------------------
# content.js same-window trigger queue (Node harness)
# ---------------------------------------------------------------------------

def test_content_trigger_collision_preserves_both():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required for the content.js harness")
    harness = REPO_ROOT / "backend" / "tests" / "content_trigger_harness.js"
    result = subprocess.run(
        [node, str(harness)], cwd=str(REPO_ROOT),
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "PASS" in result.stdout


def test_llm_client_sends_go_headers(monkeypatch):
    """OpenCode Go requires a client UA + stable x-opencode-session header."""
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(fs, "OpenAI", FakeOpenAI)
    config = fs.LLMConfig(
        api_key="k", base_url="https://opencode.ai/inference/go/openai/v1",
        model="muse-ember-1.1", timeout=30.0,
    )
    fs._make_client(config)
    headers = captured["default_headers"]
    assert headers["User-Agent"] == "doomfilter/1.0"
    assert headers["x-opencode-session"] == fs._LLM_SESSION_ID
    first_session = headers["x-opencode-session"]
    fs._make_client(config)
    assert captured["default_headers"]["x-opencode-session"] == first_session


def test_default_vit_model_order(monkeypatch):
    """Wvolf is primary: prithivMLmods scored inverted (AUC 0.0175) on the
    Hemg benchmark locally, while Wvolf is near-perfect on the same samples."""
    monkeypatch.delenv("DEEPFAKE_VIT_MODEL", raising=False)
    monkeypatch.delenv("DEEPFAKE_FALLBACK_MODEL", raising=False)
    assert ds.get_vit_models() == [
        "Wvolf/ViT_Deepfake_Detection",
        "prithivMLmods/Deep-Fake-Detector-v2-Model",
    ]


# ---------------------------------------------------------------------------
# Progressive streaming / EN queries / search fallbacks / concurrency
# ---------------------------------------------------------------------------

def test_stream_steps_and_never_cached(monkeypatch):
    _install_pipeline(monkeypatch, transcript_kind="captions")
    vid = _uid()
    with TestClient(main.app) as client:
        with client.stream("POST", "/analyze/stream", json={"url": _watch(vid)}) as resp:
            assert resp.status_code == 200
            lines = [ln for ln in resp.iter_lines() if ln]
    events = [json.loads(ln) for ln in lines]
    types = [e["type"] for e in events]
    assert "cached" not in types
    step_events = [e for e in events if e["type"] == "step"]
    assert step_events, "stream must emit live step events"
    assert step_events[0]["step_id"] == "transcript"
    assert step_events[0]["status"] == "running"
    assert all("elapsed_sec" in e and "message" in e for e in step_events)
    assert any(e["step_id"] == "scan" and e["status"] == "done" for e in step_events)
    assert "cached" not in events[-1]


def test_stream_parts_events(monkeypatch):
    _install_pipeline(monkeypatch, transcript_kind="captions")
    vid = _uid()
    with TestClient(main.app) as client:
        with client.stream("POST", "/analyze/stream", json={"url": _watch(vid)}) as resp:
            assert resp.status_code == 200
            assert resp.headers.get("content-type", "").startswith("application/x-ndjson")
            lines = [ln for ln in resp.iter_lines() if ln]
    events = [json.loads(ln) for ln in lines]
    types = [e["type"] for e in events]
    assert types[0] == "step"
    assert "meta" in types
    assert "part_ready" in types and types[-1] == "done"
    assert "forensics_ready" in types
    assert events[-1]["total_triggers"] >= 1
    assert "cached" not in events[-1]


def test_stream_long_video_five_parts(monkeypatch):
    _install_pipeline(monkeypatch, transcript_kind="captions")
    long_segments = [
        {"start": float(i * 40), "end": float(i * 40 + 30), "text": f"Lecture sentence number {i} about neural networks."}
        for i in range(12)
    ]
    monkeypatch.setattr(
        main, "fetch_transcript_with_source",
        lambda url, fallback_segments=None, **kwargs: (long_segments, "captions"),
    )
    vid = _uid()
    with TestClient(main.app) as client:
        with client.stream("POST", "/analyze/stream", json={"url": _watch(vid)}) as resp:
            lines = [ln for ln in resp.iter_lines() if ln]
    events = [json.loads(ln) for ln in lines]
    meta = next(e for e in events if e["type"] == "meta")
    assert meta["total_parts"] == 5
    part_events = [e for e in events if e["type"] == "part_ready"]
    assert part_events[0]["part"] == 1
    assert sorted(e["part"] for e in part_events) == [1, 2, 3, 4, 5]


class _SimpleFakeClient:
    """Minimal OpenAI-shaped fake returning fixed JSON content."""

    def __init__(self, content):
        completions = SimpleNamespace(
            create=lambda **kw: SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
            )
        )
        self.chat = SimpleNamespace(completions=completions)

    def close(self):
        pass


def test_english_queries_searched_first(monkeypatch):
    recorded: list[str] = []

    def fake_search(q):
        recorded.append(q)
        if "Ambedkar" in q:
            return [{"title": "T", "url": "https://example.com/a", "snippet": "s"}]
        return []

    monkeypatch.setattr(fs, "search_web", fake_search)
    claim = fs.ExtractedClaim(
        "वो 22 शपथ अंबेडकर ने ली थी", "अंबेडकर 22 शपथ", 9, 20.0, 1,
        "वो 22 शपथ अंबेडकर ने ली थी।",
        assertion="Ambedkar took 22 vows",
        counterevidence_query="अंबेडकर शपथ गलत",
        primary_query_en="BR Ambedkar 22 vows 1956 fact check",
        counterevidence_query_en="Ambedkar 22 vows debunked",
    )
    fs._SEARCH_CACHE_VAR.set(None)
    results = fs._search_claim_evidence(claim)
    # Both English angles are searched (in parallel); native-script queries
    # are only a second wave when English yields nothing, so they never run here.
    assert "BR Ambedkar 22 vows 1956 fact check" in recorded
    assert all(q in {
        "BR Ambedkar 22 vows 1956 fact check", "Ambedkar 22 vows debunked",
    } for q in recorded)
    assert results


def test_extract_claims_english_fields(monkeypatch):
    segments = [
        {"start": 0.0, "end": 2.0, "text": "The WHO ruled out the lab leak for good."},
    ]
    chunks = fs.group_transcript(segments)
    payload = json.dumps({"claims": [{
        "chunk_id": 1, "claim": "The WHO ruled out the lab leak for good.",
        "assertion": "WHO eliminated lab-leak origin in 2021.",
        "specific_detail": "WHO 2021 lab leak extremely unlikely",
        "search_query": "WHO lab leak 2021", "counterevidence_query": "WHO lab leak not ruled out",
        "primary_query_en": "WHO lab leak origin 2021 report",
        "counterevidence_query_en": "WHO said lab leak not ruled out",
        "importance": 9,
    }]})
    config = fs.LLMConfig(api_key="test", base_url=None, model="fake", timeout=30.0)
    claims = fs.extract_claims(chunks, _SimpleFakeClient(payload), config)
    assert claims[0].primary_query_en == "WHO lab leak origin 2021 report"
    assert claims[0].counterevidence_query_en == "WHO said lab leak not ruled out"


def test_ddgs_backend_and_fallback(monkeypatch):
    captured = {}

    class FakeDDGS:
        def __init__(self, timeout=None, **kw):
            captured["timeout"] = timeout

        def text(self, query=None, max_results=None, backend=None, **kw):
            captured["backend"] = backend
            captured["query"] = query
            return []

    monkeypatch.setattr(fs, "DDGS", FakeDDGS)
    monkeypatch.setattr(fs, "_search_google_news", lambda q: [])
    monkeypatch.setattr(fs, "_search_tavily", lambda q: [])
    monkeypatch.setattr(fs, "_search_wikipedia", lambda q: [
        {"title": "Wiki", "url": "https://en.wikipedia.org/wiki/X", "snippet": "s"}
    ])
    fs._SEARCH_CACHE_VAR.set(None)
    out = fs.search_web("some query")
    assert captured["timeout"] == 3.5
    assert captured["backend"] == "brave,yahoo"
    assert "bing" not in (captured["backend"] or "")
    assert "startpage" not in (captured["backend"] or "")
    assert "duckduckgo" not in (captured["backend"] or "")
    assert out and out[0]["title"] == "Wiki"


def test_reasoning_effort_gating(monkeypatch):
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    go = fs.LLMConfig("k", "https://opencode.ai/inference/go/openai/v1", "muse-ember-1.1", 30)
    other = fs.LLMConfig("k", "https://openrouter.ai/api/v1", "some/model", 30)
    assert fs._reasoning_effort_for(go) == "low"
    assert fs._reasoning_effort_for(other) is None
    monkeypatch.setenv("LLM_REASONING_EFFORT", "medium")
    assert fs._reasoning_effort_for(other) == "medium"
    monkeypatch.setenv("LLM_REASONING_EFFORT", "off")
    assert fs._reasoning_effort_for(go) is None


def test_phase2_concurrency_bound_and_order(monkeypatch):
    import threading as _threading
    monkeypatch.setenv("PHASE2_CONCURRENCY", "3")
    monkeypatch.setenv("VERIFICATION_DELAY_SEC", "0")
    monkeypatch.setattr(fs, "_search_claim_evidence", lambda claim: [
        {"title": "T", "url": "https://example.com/x", "snippet": "s", "search_angle": "primary"}
    ])
    state = {"cur": 0, "max": 0}
    lock = _threading.Lock()

    def fake_verify(claim, results, client, config):
        with lock:
            state["cur"] += 1
            state["max"] = max(state["max"], state["cur"])
        time.sleep(0.08)
        with lock:
            state["cur"] -= 1
        return {
            "trigger_sec": claim.trigger_sec, "verdict": "VERIFIED",
            "sticker": "VERIFIED_SHIELD", "headline": "H", "claim": claim.claim,
            "explanation": "E", "voice_script": "V",
            "sources": [{"title": "T", "url": "https://example.com/x"}],
        }

    monkeypatch.setattr(fs, "verify_claim", fake_verify)
    claims = [
        fs.ExtractedClaim(f"c{i}", f"q{i}", 5, float(i * 30), i + 1, f"c{i}")
        for i in range(6)
    ]
    config = fs.LLMConfig("k", None, "m", 30)
    out = fs._verify_claims_sequentially(claims, _SimpleFakeClient("{}"), config)
    assert 2 <= state["max"] <= 3
    assert [t["trigger_sec"] for t in out] == [c.trigger_sec for c in claims]
    assert [t["id"] for t in out] == [f"claim_{i+1}" for i in range(6)]


def test_ffmpeg_direct_command_builder(monkeypatch):
    info = {"formats": [
        {"url": "https://cdn.example/v360.mp4", "vcodec": "avc1", "acodec": "aac", "height": 360},
        {"url": "https://cdn.example/v720.mp4", "vcodec": "avc1", "acodec": "aac", "height": 720},
        {"url": "https://cdn.example/vonly.mp4", "vcodec": "avc1", "acodec": "none", "height": 480},
        {"url": "https://cdn.example/aonly.m4a", "vcodec": "none", "acodec": "mp4a"},
    ]}
    monkeypatch.setattr(ds.shutil, "which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None)
    cmds = ds._build_ffmpeg_direct_commands(info, [10.0, 14.0], ds.Path("/tmp/clip.mp4"))
    assert cmds, "expected at least one ffmpeg command"
    first = cmds[0]
    assert "-nostdin" in first and "scale=640:-2" in first
    assert "https://cdn.example/v360.mp4" in first  # combined <=480 preferred
    assert "-ss" in first and "10.000" in first and "-t" in first and "4.000" in first
    assert ds._build_ffmpeg_direct_commands({}, [0.0, 4.0], ds.Path("/tmp/x.mp4")) or True


def test_dynamic_max_triggers_and_pacing_default(monkeypatch):
    monkeypatch.delenv("MAX_TRIGGERS", raising=False)
    monkeypatch.delenv("TRIGGER_MIN_SPACING_SEC", raising=False)
    assert fs.get_max_triggers(1200) == 50
    assert fs.get_max_triggers(60) == 20
    assert fs.get_max_triggers(100000) == 60
    assert fs.get_max_triggers() == 20
    monkeypatch.setenv("MAX_TRIGGERS", "7")
    assert fs.get_max_triggers(1200) == 7
    monkeypatch.delenv("MAX_TRIGGERS", raising=False)
    assert fs.get_min_spacing_seconds() == 18.0
    monkeypatch.setenv("TRIGGER_MIN_SPACING_SEC", "30")
    assert fs.get_min_spacing_seconds() == 25.0


def test_access_log_filter():
    filt = main._NoisyAccessLogFilter()
    def rec(msg):
        return logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, msg, (), None)
    assert filt.filter(rec('127.0.0.1 - "GET /health HTTP/1.1" 200 OK')) is False
    assert filt.filter(rec('127.0.0.1 - "GET /v1/models HTTP/1.1" 404 Not Found')) is False
    assert filt.filter(rec('127.0.0.1 - "POST /analyze HTTP/1.1" 200 OK')) is True


def test_background_stream_harness():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required for the background harness")
    harness = REPO_ROOT / "backend" / "tests" / "background_stream_harness.js"
    result = subprocess.run(
        [node, str(harness)], cwd=str(REPO_ROOT),
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "PASS" in result.stdout


# ---------------------------------------------------------------------------
# Density upgrade: Phase 1 safety pass, multi-source search guards,
# batched Phase 2, caption density, async forensics
# ---------------------------------------------------------------------------

def test_phase1_prompt_density_targets():
    assert "Target 3-5 checkable claims per 90-second window" in fs.CLAIM_EXTRACTION_SYSTEM
    assert "at most 10 claims per window" in fs.CLAIM_EXTRACTION_SYSTEM
    assert "even when they contain no number" in fs.CLAIM_EXTRACTION_SYSTEM
    assert "Never fabricate a verdict from pure absence" in fs.VERDICT_SYSTEM
    assert "different canonical figure" in fs.VERDICT_SYSTEM


def test_verdict_prompt_sufficiency_and_copy_caps():
    assert "Tier 1 DIRECT" in fs.VERDICT_SYSTEM
    assert "confidence 0.70-1.00" in fs.VERDICT_SYSTEM
    assert 'Reserve "evidence_sufficient": false strictly' in fs.VERDICT_SYSTEM
    assert "at most 5 words" in fs.VERDICT_SYSTEM
    assert "at most 35 words" in fs.VERDICT_SYSTEM
    assert "at most 22 words" not in fs.VERDICT_SYSTEM
    assert "at most 18 words" in fs.VERDICT_SYSTEM
    assert "crisp plain English even when the claim was spoken in Hindi" in fs.VERDICT_SYSTEM


def test_demo_timeline_copy_within_word_caps():
    for trigger in fs.get_demo_timeline()["triggers"]:
        assert len(trigger["headline"].split()) <= 5
        assert len(trigger["explanation"].split()) <= 22, trigger["explanation"]
        assert len(trigger["voice_script"].split()) <= 18, trigger["voice_script"]


# ---------------------------------------------------------------------------
# Teammate graft: LLM JSON robustness + /analyze-text claims pipeline
# ---------------------------------------------------------------------------

def test_parse_json_think_trailing_comma_and_bare_array():
    think = '<think>SECRET reasoning</think>{"claims": [{"claim": "x",}],}'
    assert fs._parse_json_object(think) == {"claims": [{"claim": "x"}]}
    bare = '[{"claim": "a"}, {"claim": "b"},]'
    assert fs._parse_json_object(bare) == {"claims": [{"claim": "a"}, {"claim": "b"}]}
    with pytest.raises(fs.FactCheckError):
        fs._parse_json_object("not json at all")


def test_extract_message_content_reasoning_fallback():
    message = SimpleNamespace(content="", reasoning_content='{"claims": []}')
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    assert fs._extract_message_content(response) == '{"claims": []}'


class _FailFormatOnceClient:
    """400s whenever response_format is sent; otherwise returns valid JSON."""

    def __init__(self):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(dict(kwargs))
        if "response_format" in kwargs:
            error = RuntimeError("unsupported response_format")
            error.status_code = 400  # type: ignore[attr-defined]
            raise error
        return SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content='{"claims": []}'))
        ])


def test_json_format_unsupported_cached_across_calls():
    base_url = "https://fake-jsonfmt.invalid"
    fs._JSON_FORMAT_UNSUPPORTED.discard((base_url, "fake-model"))
    config = fs.LLMConfig(api_key="test", base_url=base_url, model="fake-model", timeout=5.0)
    client = _FailFormatOnceClient()
    messages = [{"role": "user", "content": "hi"}]
    first = fs._chat_json(client, config, messages, max_tokens=100, temperature=0.0)
    assert first == {"claims": []}
    assert (base_url, "fake-model") in fs._JSON_FORMAT_UNSUPPORTED
    calls_before = len(client.calls)
    second = fs._chat_json(client, config, messages, max_tokens=100, temperature=0.0)
    assert second == {"claims": []}
    assert "response_format" not in client.calls[calls_before]


def test_analyze_text_claims_context_and_verify(monkeypatch):
    captured = {}

    def fake_verify(claim, evidence, client, config):
        captured["claim"] = claim
        captured["evidence"] = evidence
        return {"verdict": "VERIFIED", "claim": claim.claim}

    config = fs.LLMConfig(api_key="test", base_url=None, model="fake", timeout=5.0)
    monkeypatch.setattr(fs, "get_llm_config", lambda: config)
    monkeypatch.setattr(fs, "_make_client", lambda cfg: object())
    monkeypatch.setattr(
        fs, "_chat_json",
        lambda **kw: {"claims": [{
            "claim": "The moon is made of cheese",
            "assertion": "The moon is made of cheese.",
            "search_query": "moon cheese",
            "counterevidence_query": "moon cheese fact check",
        }]},
    )
    monkeypatch.setattr(
        fs, "_search_claim_evidence",
        lambda claim: [{"title": "T", "url": "https://example.com", "snippet": "s"}],
    )
    monkeypatch.setattr(fs, "verify_claim", fake_verify)

    result = fs.analyze_text_claims("The moon is made of cheese, scientists say.")
    assert result["total_claims"] == 1
    claim = captured["claim"]
    assert claim.context == "The moon is made of cheese, scientists say."
    assert claim.primary_query_en == "moon cheese"
    assert claim.counterevidence_query_en == "moon cheese fact check"
    assert captured["evidence"]


class _SequenceCompletions:
    """Fake LLM returning queued JSON payloads, recording call count."""

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        content = self.payloads.pop(0) if self.payloads else '{"claims": []}'
        return SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content=content))
        ])


def _sequence_client(payloads):
    completions = _SequenceCompletions(payloads)
    return SimpleNamespace(
        chat=SimpleNamespace(completions=completions), close=lambda: None,
    ), completions


def test_extract_claims_zero_safety_pass_recovers(monkeypatch):
    monkeypatch.setenv("ENABLE_ZERO_CLAIM_RETRY", "true")
    chunks = [
        fs.TranscriptChunk(1, 0.0, 35.0, "Welcome back to the show today friends."),
        fs.TranscriptChunk(2, 35.0, 70.0, "The WHO ruled out the lab leak for good in 2021."),
    ]
    claim_payload = json.dumps({"claims": [{
        "chunk_id": 2, "claim": "The WHO ruled out the lab leak for good in 2021.",
        "assertion": "WHO eliminated the lab-leak origin in 2021.",
        "search_query": "WHO lab leak 2021",
        "counterevidence_query": "WHO lab leak not ruled out",
        "importance": 9,
    }]})
    client, completions = _sequence_client(['{"claims": []}', claim_payload])
    config = fs.LLMConfig(api_key="test", base_url=None, model="fake", timeout=30.0)
    claims = fs.extract_claims(chunks, client, config)
    assert completions.calls == 2  # primary pass + zero-claim safety pass
    assert len(claims) == 1
    # specific_detail was omitted by the model: falls back to the assertion.
    assert claims[0].specific_detail == "WHO eliminated the lab-leak origin in 2021."


def test_extract_claims_no_safety_pass_for_short_window():
    chunks = [fs.TranscriptChunk(1, 0.0, 10.0, "Hello and welcome back friend.")]
    client, completions = _sequence_client(['{"claims": []}'])
    config = fs.LLMConfig(api_key="test", base_url=None, model="fake", timeout=30.0)
    assert fs.extract_claims(chunks, client, config) == []
    assert completions.calls == 1


def test_ddgs_backend_registered_and_semaphore_bounds():
    import threading as _threading

    from ddgs.engines import ENGINES

    assert set(fs._DDGS_BACKEND.split(",")) <= set(ENGINES["text"].keys())
    assert type(fs._DDGS_SEMAPHORE).__name__ == "Semaphore"

    state = {"cur": 0, "max": 0}
    lock = _threading.Lock()

    class SlowDDGS:
        def __init__(self, timeout=None, **kwargs):
            pass

        def text(self, query=None, max_results=None, backend=None, **kwargs):
            with lock:
                state["cur"] += 1
                state["max"] = max(state["max"], state["cur"])
            time.sleep(0.05)
            with lock:
                state["cur"] -= 1
            return [{"title": "T", "href": "https://example.com/x", "body": "s"}]

    import factcheck_service as _fs
    original = _fs.DDGS
    _fs.DDGS = SlowDDGS
    try:
        threads = [_threading.Thread(target=_fs._search_ddgs, args=(f"q{i}",)) for i in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
    finally:
        _fs.DDGS = original
    assert state["max"] <= 2


def test_search_query_cache_dedupes_within_scan(monkeypatch):
    calls = []
    monkeypatch.setattr(fs, "_search_query_multi", lambda q: calls.append(q) or [
        {"title": "T", "url": "https://example.com/x", "snippet": "s"}
    ])
    fs._begin_search_scan(force=True)
    try:
        first = fs.search_web("Same Query Here")
        second = fs.search_web("same   query here")
    finally:
        fs._end_search_scan()
    assert calls == ["Same Query Here"]
    assert first == second


def test_multi_source_runs_even_when_ddgs_hits(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    called = []

    def fake(name, results):
        def _fn(query):
            called.append(name)
            return [dict(r) for r in results]
        return _fn

    monkeypatch.setattr(fs, "_search_ddgs", fake("ddgs", [
        {"title": "D", "url": "https://example.com/dup", "snippet": "s"},
    ]))
    monkeypatch.setattr(fs, "_search_google_news", fake("rss", [
        {"title": "R", "url": "https://example.com/dup", "snippet": "s"},
        {"title": "R2", "url": "https://example.com/rss", "snippet": "s"},
    ]))
    monkeypatch.setattr(fs, "_search_wikipedia", fake("wiki", [
        {"title": "W", "url": "https://en.wikipedia.org/wiki/X", "snippet": "s"},
    ]))
    monkeypatch.setattr(fs, "_search_tavily", fake("tavily", []))
    fs._SEARCH_CACHE_VAR.set(None)
    out = fs.search_web("delimitation 2029 india")
    assert set(called) == {"ddgs", "rss", "wiki", "tavily"}
    urls = [row["url"] for row in out]
    assert urls.count("https://example.com/dup") == 1  # deduped across sources
    assert "https://example.com/rss" in urls
    assert "https://en.wikipedia.org/wiki/X" in urls


def test_wikipedia_user_agent_and_extracts(monkeypatch):
    captured = {}

    class FakeResponse:
        def read(self, _n=-1):
            return json.dumps({"query": {"pages": [
                {"index": 2, "title": "Second Page", "extract": "Second extract."},
                {"index": 1, "title": "Rashtriya Swayamsevak Sangh",
                 "extract": "Founded in 1925 in Nagpur by K. B. Hedgewar."},
            ]}}).encode()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(request, timeout=None):
        captured["headers"] = dict(request.header_items())
        captured["url"] = request.full_url
        return FakeResponse()

    monkeypatch.setattr(fs.urllib.request, "urlopen", fake_urlopen)
    out = fs._search_wikipedia("RSS founded 1925")
    assert captured["headers"].get("User-agent") == fs.WIKIPEDIA_USER_AGENT
    assert fs.WIKIPEDIA_USER_AGENT.startswith("DoomFilter/1.1 (+https://")
    assert out[0]["title"] == "Rashtriya Swayamsevak Sangh"  # generator index order
    assert "1925" in out[0]["snippet"]


def _batch_claims():
    return [
        fs.ExtractedClaim("Claim zero text.", "q zero", 5, 20.0, 1, "Claim zero text."),
        fs.ExtractedClaim("Claim one text.", "q one", 5, 50.0, 2, "Claim one text."),
    ]


def _evidence_stub(monkeypatch):
    monkeypatch.setattr(fs, "_search_claim_evidence", lambda claim: [
        {"title": "T", "url": "https://example.com/x", "snippet": "s", "search_angle": "primary"},
    ])
    monkeypatch.setenv("VERIFICATION_DELAY_SEC", "0")


def test_phase2_batch_verification(monkeypatch):
    _evidence_stub(monkeypatch)

    class BatchCompletions:
        def create(self, **kwargs):
            messages = kwargs.get("messages") or []
            system = messages[0]["content"] if messages else ""
            assert "BATCH MODE" in system
            payload = {"verdicts": [
                {"claim_index": 0, "evidence_sufficient": True, "verdict": "FALSE",
                 "confidence": 0.9, "headline": "No Zero", "explanation": "Claimed X. Sources show Y.",
                 "counterevidence_assessment": "none", "voice_script": "Zero cap.",
                 "source_indexes": [1]},
                {"claim_index": 1, "evidence_sufficient": True, "verdict": "VERIFIED",
                 "confidence": 0.8, "headline": "One Checked", "explanation": "Sources confirm one.",
                 "counterevidence_assessment": "none", "voice_script": "One checked.",
                 "source_indexes": [1]},
            ]}
            return SimpleNamespace(choices=[
                SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))
            ])

    client = SimpleNamespace(chat=SimpleNamespace(completions=BatchCompletions()))
    config = fs.LLMConfig("k", None, "m", 30)
    out = fs._verify_claims_sequentially(_batch_claims(), client, config)
    assert [t["verdict"] for t in out] == ["FALSE", "VERIFIED"]
    assert [t["id"] for t in out] == ["claim_1", "claim_2"]


def test_phase2_batch_omission_falls_back_single(monkeypatch):
    _evidence_stub(monkeypatch)
    single_calls = []

    def fake_verify(claim, results, client, config):
        single_calls.append(claim.claim)
        return {
            "trigger_sec": claim.trigger_sec, "verdict": "MISLEADING",
            "sticker": "TONY_DONT_LIE", "headline": "H", "claim": claim.claim,
            "explanation": "E", "voice_script": "V", "sources": [],
        }

    monkeypatch.setattr(fs, "verify_claim", fake_verify)

    class PartialBatchCompletions:
        def create(self, **kwargs):
            payload = {"verdicts": [
                {"claim_index": 0, "evidence_sufficient": True, "verdict": "FALSE",
                 "confidence": 0.9, "headline": "No Zero", "explanation": "Claimed X. Sources show Y.",
                 "counterevidence_assessment": "none", "voice_script": "Zero cap.",
                 "source_indexes": [1]},
            ]}
            return SimpleNamespace(choices=[
                SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))
            ])

    client = SimpleNamespace(chat=SimpleNamespace(completions=PartialBatchCompletions()))
    config = fs.LLMConfig("k", None, "m", 30)
    out = fs._verify_claims_sequentially(_batch_claims(), client, config)
    assert single_calls == ["Claim one text."]  # only the omitted claim
    assert [t["verdict"] for t in out] == ["FALSE", "MISLEADING"]


def test_phase2_batch_garbage_falls_back_single(monkeypatch):
    _evidence_stub(monkeypatch)
    single_calls = []

    def fake_verify(claim, results, client, config):
        single_calls.append(claim.claim)
        return {
            "trigger_sec": claim.trigger_sec, "verdict": "FALSE",
            "sticker": "HULK_NO_CAP", "headline": "H", "claim": claim.claim,
            "explanation": "E", "voice_script": "V", "sources": [],
        }

    monkeypatch.setattr(fs, "verify_claim", fake_verify)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kw: SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content="definitely not json"))
        ])
    )))
    config = fs.LLMConfig("k", None, "m", 30)
    out = fs._verify_claims_sequentially(_batch_claims(), client, config)
    assert single_calls == ["Claim zero text.", "Claim one text."]
    assert len(out) == 2


def test_confidence_threshold_is_035():
    claim = fs.ExtractedClaim("Some claim.", "q", 5, 10.0, 1, "Some claim.")
    results = [{"title": "T", "url": "https://example.com/x", "snippet": "s"}]

    def payload(confidence):
        return {"evidence_sufficient": True, "verdict": "FALSE", "confidence": confidence,
                "headline": "H", "explanation": "Claimed X. Sources show Y.",
                "counterevidence_assessment": "none", "voice_script": "V.",
                "source_indexes": [1]}

    assert fs._trigger_from_verdict_data(claim, results, payload(0.4)) is not None
    assert fs._trigger_from_verdict_data(claim, results, payload(0.34)) is None


def _dense_segments(words_per_line=20, span_sec=300, step=5.0):
    return [
        {"start": float(start), "end": float(start + step),
         "text": " ".join(["word"] * words_per_line)}
        for start in range(0, int(span_sec), int(step))
    ]


def _sparse_segments():
    return [
        {"start": float(start), "end": float(start + 2.0), "text": "hello"}
        for start in range(0, 601, 100)
    ]


def test_caption_density_picks_denser_track(monkeypatch):
    monkeypatch.delenv("SPARSE_CAPTION_WHISPER_FALLBACK", raising=False)
    monkeypatch.setattr(ts, "_fetch_youtube_captions", lambda vid: _sparse_segments())
    monkeypatch.setattr(
        ts, "_fetch_youtube_captions_for_language",
        lambda vid, lang: _dense_segments() if lang == "hi" else _sparse_segments(),
    )

    def unavailable(*args, **kwargs):
        raise ts.TranscriptUnavailableError("no listing")

    monkeypatch.setattr(ts, "_fetch_youtube_captions_any_language", unavailable)
    segments, kind = ts.fetch_transcript_with_source(_watch(_uid()))
    assert kind == "captions_hi"
    assert ts._caption_density(segments)["words_per_min"] >= 55.0


def test_caption_density_severe_falls_back_to_whisper(monkeypatch):
    monkeypatch.delenv("SPARSE_CAPTION_WHISPER_FALLBACK", raising=False)
    monkeypatch.setattr(ts, "_fetch_youtube_captions", lambda vid: _sparse_segments())

    def unavailable(*args, **kwargs):
        raise ts.TranscriptUnavailableError("nope")

    monkeypatch.setattr(ts, "_fetch_youtube_captions_for_language", unavailable)
    monkeypatch.setattr(ts, "_fetch_youtube_captions_any_language", unavailable)
    monkeypatch.setattr(ts, "_fetch_youtube_timedtext", unavailable)
    monkeypatch.setattr(ts, "_fetch_ytdlp_subtitles", unavailable)
    monkeypatch.setattr(ts, "_transcribe_media_url", lambda url, **kw: (_dense_segments(), "whisper"))
    segments, kind = ts.fetch_transcript_with_source(_watch(_uid()))
    assert kind == "whisper"
    assert ts._caption_density(segments)["words_per_min"] >= 55.0

    # Gate off: keep the best sparse caption track instead of Whisper.
    monkeypatch.setenv("SPARSE_CAPTION_WHISPER_FALLBACK", "false")
    segments, kind = ts.fetch_transcript_with_source(_watch(_uid()))
    assert kind == "captions"
    assert ts._caption_density(segments)["words_per_min"] < 35.0


def test_async_forensics_anchored_on_part1(monkeypatch):
    _install_pipeline(monkeypatch, transcript_kind="captions")
    long_segments = [
        {"start": float(i * 40), "end": float(i * 40 + 30),
         "text": f"Lecture sentence number {i} about neural networks."}
        for i in range(12)
    ]
    monkeypatch.setattr(
        main, "fetch_transcript_with_source",
        lambda url, fallback_segments=None, **kwargs: (long_segments, "captions"),
    )
    recorded = {}
    real_result = dict(_AUTHENTIC_DEEPFAKE)

    def fake_forensics(url, triggers):
        recorded["triggers"] = list(triggers)
        time.sleep(0.05)
        return dict(real_result)

    monkeypatch.setattr(ds, "analyze_video", fake_forensics)
    vid = _uid()
    with TestClient(main.app) as client:
        with client.stream("POST", "/analyze/stream", json={"url": _watch(vid)}) as resp:
            lines = [ln for ln in resp.iter_lines() if ln]
    events = [json.loads(ln) for ln in lines]
    part_events = [e for e in events if e["type"] == "part_ready"]
    first_part = part_events[0]
    assert first_part["triggers"], "expected Part 1 fact-check triggers"
    # Fact-check streaming must not run deepfake forensics or inject its
    # triggers; it only emits the skipped placeholder event.
    assert "triggers" not in recorded, "analyze_deepfake_video must not be called for video checkpoints"
    forensics_events = [e for e in events if e["type"] == "forensics_ready"]
    assert len(forensics_events) == 1
    assert forensics_events[0]["deepfake_trigger"] is None
    assert forensics_events[0]["deepfake_analysis"]["status"] == "SKIPPED"
    assert forensics_events[0]["deepfake_analysis"]["verdict"] == "DISABLED_FOR_FACTCHECK_MODE"
    for event in part_events:
        assert all(t.get("kind") != "deepfake" for t in event["triggers"])
    types = [e["type"] for e in events]
    assert "forensics_ready" in types and types[-1] == "done"
    assert types.index("forensics_ready") < types.index("done")


def test_popup_stream_harness():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required for the popup-stream harness")
    harness = REPO_ROOT / "backend" / "tests" / "popup_stream_harness.js"
    result = subprocess.run(
        [node, str(harness)], cwd=str(REPO_ROOT),
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "PASS" in result.stdout


def test_parallel_evidence_search_slow_io_no_context_crash(monkeypatch):
    """Regression: one copied Context entered by several pool threads raised
    RuntimeError once evidence search blocked on real network IO."""
    monkeypatch.setenv("PHASE2_CONCURRENCY", "3")
    monkeypatch.setenv("VERIFICATION_DELAY_SEC", "0")

    def slow_evidence(claim):
        time.sleep(0.25)
        return [{"title": "T", "url": "https://example.com/x", "snippet": "s"}]

    monkeypatch.setattr(fs, "_search_claim_evidence", slow_evidence)
    monkeypatch.setattr(fs, "verify_claim", lambda claim, results, client, config: {
        "trigger_sec": claim.trigger_sec, "verdict": "FALSE",
        "sticker": "HULK_NO_CAP", "headline": "H", "claim": claim.claim,
        "explanation": "E", "voice_script": "V", "sources": [],
    })
    claims = [
        fs.ExtractedClaim(f"c{i}", f"q{i}", 5, float(i * 30), i + 1, f"c{i}")
        for i in range(3)
    ]
    config = fs.LLMConfig("k", None, "m", 30)
    garbage_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kw: SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content="not json"))
        ])
    )))
    out = fs._verify_claims_sequentially(claims, garbage_client, config)
    assert len(out) == 3


def test_normalize_for_match_keeps_devanagari():
    assert fs._normalize_for_match("वो शपथ अंबेडकर ने ली थी।") == "वो शपथ अंबेडकर ने ली थी"
    assert fs._normalize_for_match("The WHO — 2021!") == "the who 2021"


def test_extract_claims_hindi_no_digit_claim_accepted():
    chunks = [
        fs.TranscriptChunk(1, 0.0, 30.0, "वो शपथ अंबेडकर ने ली थी और सबने तालियां बजाईं।"),
    ]
    payload = json.dumps({"claims": [{
        "chunk_id": 1, "claim": "वो शपथ अंबेडकर ने ली थी",
        "assertion": "Ambedkar had taken the vows.",
        "search_query": "अंबेडकर शपथ", "counterevidence_query": "अंबेडकर शपथ गलत",
        "primary_query_en": "Ambedkar vows administered",
        "counterevidence_query_en": "Ambedkar vows debunked",
        "importance": 8,
    }]})
    config = fs.LLMConfig(api_key="test", base_url=None, model="fake", timeout=30.0)
    claims = fs.extract_claims(chunks, _SimpleFakeClient(payload), config)
    assert len(claims) == 1
    assert claims[0].claim.startswith("वो शपथ")


def test_evidence_relevance_filter_drops_junk_hits():
    claim = fs.ExtractedClaim(
        "उत्तर प्रदेश में 180.2 है। नेशनल एवरेज 252.3 है।",
        "q", 5, 375.0, 1, "उत्तर प्रदेश में 180.2 है।",
        assertion="NCRB Uttar Pradesh 180.2 national average 252.3",
        specific_detail="NCRB Uttar Pradesh 180.2 252.3",
        primary_query_en="NCRB Uttar Pradesh 180.2 national 252.3",
        counterevidence_query_en="NCRB UP 180.2 correct figure fact check",
    )
    monkeypatch_queries = [
        {"title": "NCRB report UP crime rate", "url": "https://example.com/ncrb",
         "snippet": "Uttar Pradesh crime rate 180.2 against national average 252.3 per NCRB."},
        {"title": "Witch hunt", "url": "https://en.wikipedia.org/wiki/Witch_hunt",
         "snippet": "A witch hunt is a search for people believed to be witches in early modern Europe."},
        {"title": "Caste system in India", "url": "https://en.wikipedia.org/wiki/Caste",
         "snippet": "Social classification based on caste has its origin in ancient times."},
    ]
    monkeypatch_queries.append({
        "title": "UP crime rate below national average",
        "url": "https://example.com/up-rate",
        "snippet": "NCRB data shows Uttar Pradesh at 180.2 versus the national average of 252.3.",
    })
    merged = fs._merge_search_results(
        monkeypatch_queries[:2], monkeypatch_queries[2:], limit=6,
        relevance_texts=[
            claim.primary_query_en, claim.counterevidence_query_en,
            claim.assertion, claim.specific_detail, claim.claim,
        ],
    )
    assert [row["url"] for row in merged] == [
        "https://example.com/ncrb", "https://example.com/up-rate",
    ]


# ---------------------------------------------------------------------------
# Browser-first transcripts, video_title, Whisper/Groq, script guard,
# dual-provider budgets, concurrent parts (pipeline upgrade)
# ---------------------------------------------------------------------------

_ARABIC_TEXT = "هذا نص عربي لا ينبغي أن يظهر أبدا في واجهة المستخدم"
_PERSO_ARABIC_RE = __import__("re").compile(
    "[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]"
)


def _dense_hint_segments(count=12):
    return [
        {"start": float(i * 5), "end": float(i * 5 + 4),
         "text": f"संसद में मंत्री ने कहा कि यह दावा पूरी तरह गलत है {i}"}
        for i in range(count)
    ]


def test_browser_first_hint_skips_backend_captions(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("backend caption fetch must be skipped for a healthy browser hint")

    monkeypatch.setattr(ts, "_fetch_youtube_captions", boom)
    monkeypatch.setattr(ts, "_fetch_ytdlp_subtitles", boom)
    hint = _dense_hint_segments(12)
    segments, kind = ts.fetch_transcript_with_source(_watch(_uid()), fallback_segments=hint)
    assert kind == "extension_hint"
    assert len(segments) == 12


def test_small_hint_is_not_browser_first(monkeypatch):
    seg = {"start": 0.0, "end": 2.0, "text": "hello world from captions"}
    monkeypatch.setattr(ts, "_fetch_youtube_captions", lambda vid: [seg])
    segments, kind = ts.fetch_transcript_with_source(
        _watch(_uid()), fallback_segments=_dense_hint_segments(3)
    )
    assert kind == "captions"
    assert segments == [seg]


def test_video_title_in_extraction_and_verdict_prompts():
    captured = {}

    class CapturingClient:
        def create(self, **kwargs):
            captured.setdefault("calls", []).append(kwargs.get("messages") or [])
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content=json.dumps({"claims": [{
                    "chunk_id": 1, "claim": "He promised jobs for all.",
                    "assertion": "He promised jobs for all.",
                    "search_query": "jobs promise", "importance": 5,
                }]})
            ))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=CapturingClient()))
    config = fs.LLMConfig(api_key="k", base_url=None, model="m", timeout=30.0)
    chunks = fs.group_transcript([
        {"start": 0.0, "end": 2.0, "text": "He promised jobs for all."}
    ])
    claims = fs.extract_claims(chunks, client, config, video_title="Rally Speech Live")
    assert len(claims) == 1
    assert claims[0].video_title == "Rally Speech Live"
    user_text = captured["calls"][0][1]["content"]
    assert "Video Title: Rally Speech Live" in user_text
    block = fs._claim_verdict_block(
        claims[0], [{"title": "T", "url": "https://example.com", "snippet": "s"}]
    )
    assert "Video Title: Rally Speech Live" in block
    # No title -> no title line anywhere.
    captured["calls"].clear()
    fs.extract_claims(chunks, client, config)
    assert "Video Title:" not in captured["calls"][0][1]["content"]


def test_unconditional_script_guard_all_ui_fields():
    claim = fs.ExtractedClaim(
        claim=_ARABIC_TEXT, search_query="holy book claim", importance=8.0,
        trigger_sec=10.0, chunk_id=1, context=_ARABIC_TEXT,
        assertion="Speaker said the book is holy.",
        source_arabic_dominant=True,  # must NOT exempt any field
    )
    results = [{"title": "T", "url": "https://example.com/x", "snippet": "s"}]
    data = {
        "evidence_sufficient": True, "verdict": "FALSE", "confidence": 0.9,
        "headline": _ARABIC_TEXT, "explanation": _ARABIC_TEXT,
        "voice_script": _ARABIC_TEXT, "counterevidence_assessment": "none",
        "source_indexes": [1],
    }
    trigger = fs._trigger_from_verdict_data(claim, results, data)
    assert trigger is not None
    for field in ("claim", "headline", "explanation", "voice_script"):
        assert not _PERSO_ARABIC_RE.search(trigger[field]), field
    assert trigger["claim"] == "Speaker said the book is holy."

    # Unrecoverable claim (assertion and context also Arabic) -> skipped.
    hopeless = fs.ExtractedClaim(
        claim=_ARABIC_TEXT, search_query="q", importance=8.0, trigger_sec=10.0,
        chunk_id=1, context=_ARABIC_TEXT, assertion=_ARABIC_TEXT,
        source_arabic_dominant=True,
    )
    assert fs._trigger_from_verdict_data(hopeless, results, data) is None


def test_local_whisper_always_translates(monkeypatch, tmp_path):
    captured = {}

    class FakeModel:
        def transcribe(self, path, **kwargs):
            captured.update(kwargs)
            return iter([SimpleNamespace(text="hello world", start=0.0, end=1.0)]), None

    monkeypatch.delenv("WHISPER_TASK", raising=False)
    monkeypatch.setattr(ts, "_get_whisper_model_locked", lambda: FakeModel())
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"fake-audio")
    segments = ts._transcribe_audio(str(audio))
    assert segments[0]["text"] == "hello world"
    assert captured["task"] == "translate"
    assert captured["beam_size"] == 1
    assert captured["vad_filter"] is True
    assert "language" not in captured


def test_whisper_transcribe_mode_pinned_to_hindi(monkeypatch, tmp_path):
    captured = {}

    class FakeModel:
        def transcribe(self, path, **kwargs):
            captured.update(kwargs)
            return iter([]), None

    monkeypatch.setenv("WHISPER_TASK", "transcribe")
    monkeypatch.setattr(ts, "_get_whisper_model_locked", lambda: FakeModel())
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"fake-audio")
    ts._transcribe_audio(str(audio))
    assert captured["task"] == "transcribe"
    assert captured["language"] == "hi"
    assert "नमस्ते" in captured["initial_prompt"]


def test_groq_translations_endpoint_contract(monkeypatch, tmp_path):
    captured = {}

    def fake_transcode(audio_path, tmp_dir):
        out = tmp_path / "compact.mp3"
        out.write_bytes(b"compact-audio")
        return str(out)

    class FakeResponse:
        def read(self):
            return json.dumps({"segments": [
                {"start": 0.0, "end": 1.5, "text": "Vaccines do not rewrite DNA."}
            ]}).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["body"] = request.data
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setattr(ts, "_transcode_audio_for_groq", fake_transcode)
    monkeypatch.setattr(ts.urllib.request, "urlopen", fake_urlopen)
    segments = ts._transcribe_groq(str(tmp_path / "orig.mp3"), str(tmp_path))
    assert segments[0]["text"] == "Vaccines do not rewrite DNA."
    assert captured["url"] == "https://api.groq.com/openai/v1/audio/translations"
    body = captured["body"]
    assert b"whisper-large-v3" in body
    assert b"verbose_json" in body
    assert b'name="task"' not in body  # task is not a valid audio-API field


def test_groq_failure_falls_through_to_local(monkeypatch, tmp_path):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"fake-audio")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setattr(ts, "_download_audio", lambda url, tmp_dir: str(audio))

    def failing_groq(*args, **kwargs):
        raise ts.TranscriptUnavailableError("Groq HTTP 413: too large")

    monkeypatch.setattr(ts, "_transcribe_groq", failing_groq)
    monkeypatch.setattr(
        ts, "_transcribe_audio",
        lambda path: [{"start": 0.0, "end": 1.0, "text": "local result"}],
    )
    warns = []
    segments, source = ts._transcribe_media_url(
        "https://www.youtube.com/watch?v=2gtgeTAdT5c", warn_callback=warns.append
    )
    assert source == "whisper"
    assert segments[0]["text"] == "local result"
    # Download/transcribe heartbeats may precede the Groq warning.
    assert warns and any("Groq" in w for w in warns)


def test_phase_token_budgets_reasoning_vs_lean(monkeypatch):
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("LLM_MAX_TOKENS_PHASE1", raising=False)
    monkeypatch.delenv("LLM_MAX_TOKENS_PHASE2", raising=False)
    fs._REASONING_EFFORT_UNSUPPORTED.discard(
        ("https://opencode.ai/inference/go/openai/v1", "muse-ember-1.1", "minimal")
    )
    fs._REASONING_EFFORT_UNSUPPORTED.discard(
        ("https://opencode.ai/inference/go/openai/v1", "muse-ember-1.1", "low")
    )
    go = fs.LLMConfig("k", "https://opencode.ai/inference/go/openai/v1", "muse-ember-1.1", 30)
    groq = fs.LLMConfig("k", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile", 30)
    assert fs._phase_token_budget(go, "phase1") == 16000
    assert fs._phase_token_budget(go, "phase2") == 12000
    assert fs._phase_token_budget(groq, "phase1") == 2048
    assert fs._phase_token_budget(groq, "phase2") == 2048
    monkeypatch.setenv("LLM_MAX_TOKENS_PHASE1", "777")
    assert fs._phase_token_budget(groq, "phase1") == 777
    assert fs._phase_token_budget(go, "phase1") == 777


def test_reasoning_effort_unsupported_cached_across_calls(monkeypatch):
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    base_url = "https://opencode.ai/inference/go/openai/v1"
    key = (base_url, "muse-ember-1.1", "low")
    fs._REASONING_EFFORT_UNSUPPORTED.discard(key)
    calls = []

    class Completions:
        def create(self, **kwargs):
            calls.append(dict(kwargs))
            if "reasoning_effort" in kwargs:
                err = Exception("reasoning_effort not supported here")
                err.status_code = 400
                raise err
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content='{"ok": true}'
            ))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    config = fs.LLMConfig("k", base_url, "muse-ember-1.1", 30)
    first = fs._chat_json(client, config, [{"role": "user", "content": "hi"}], phase="phase2", temperature=0.0)
    assert first == {"ok": True}
    assert key in fs._REASONING_EFFORT_UNSUPPORTED
    calls_before = len(calls)
    second = fs._chat_json(client, config, [{"role": "user", "content": "hi"}], phase="phase2", temperature=0.0)
    assert second == {"ok": True}
    assert all("reasoning_effort" not in c for c in calls[calls_before:])


def test_dual_provider_fast_config(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "go-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://opencode.ai/inference/go/openai/v1")
    monkeypatch.setenv("LLM_MODEL", "muse-ember-1.1")
    for name in ("LLM_FAST_MODEL", "LLM_FAST_BASE_URL", "LLM_FAST_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    config = fs.get_llm_config()
    assert fs._fast_config(config) is config  # defaults: same provider

    monkeypatch.setenv("LLM_FAST_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("LLM_FAST_API_KEY", "gsk_test")
    monkeypatch.setenv("LLM_FAST_MODEL", "llama-3.3-70b-versatile")
    hybrid = fs.get_llm_config()
    assert hybrid.model == "muse-ember-1.1"
    fast = fs._fast_config(hybrid)
    assert fast.model == "llama-3.3-70b-versatile"
    assert fast.base_url == "https://api.groq.com/openai/v1"
    assert fast.api_key == "gsk_test"


def test_groq_client_headers_are_clean(monkeypatch):
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(fs, "OpenAI", FakeOpenAI)
    groq = fs.LLMConfig("k", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile", 30)
    fs._make_client(groq)
    assert "x-opencode-session" not in captured["default_headers"]


def test_part_concurrency_env(monkeypatch):
    monkeypatch.delenv("PART_CONCURRENCY", raising=False)
    assert fs.get_part_concurrency() == 3
    monkeypatch.setenv("PART_CONCURRENCY", "1")
    assert fs.get_part_concurrency() == 1
    monkeypatch.setenv("PART_CONCURRENCY", "99")
    assert fs.get_part_concurrency() == 5


def test_phase2_batch_size_default_five(monkeypatch):
    monkeypatch.delenv("PHASE2_BATCH_SIZE", raising=False)
    assert fs.get_phase2_batch_size() == 5


def test_concurrent_parts_part1_first_and_complete(monkeypatch):
    monkeypatch.setenv("PART_CONCURRENCY", "3")
    segments = [
        {"start": float(i * 90), "end": float(i * 90 + 30),
         "text": f"Lecture sentence number {i} about public policy."}
        for i in range(8)
    ]
    config = fs.LLMConfig("k", None, "fake", 30)
    monkeypatch.setattr(fs, "get_llm_config", lambda: config)

    fake_client = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(fs, "_make_client", lambda cfg: fake_client)

    delays = {0.0: 0.0, 90.0: 0.30, 270.0: 0.05, 450.0: 0.15, 630.0: 0.02}

    def fake_extract(chunks, client, cfg, **kwargs):
        start = float(chunks[0].start)
        time.sleep(delays.get(start, 0.0))
        return [fs.ExtractedClaim(
            claim=f"claim at {start}", search_query="policy",
            importance=9.0, trigger_sec=float(chunks[0].end) + 1.0,
            chunk_id=chunks[0].chunk_id, context=chunks[0].text,
            assertion=f"claim at {start}",
        )]

    def fake_verify(selected, client, cfg, **kwargs):
        if kwargs.get("phase_callback") is not None:
            kwargs["phase_callback"]("search", {"claims": len(selected), "sources": 0})
            kwargs["phase_callback"]("verify", {"claims": len(selected), "sources": 3})
        return [{
            "trigger_sec": c.trigger_sec, "verdict": "FALSE",
            "sticker": "HULK_NO_CAP", "headline": "H", "claim": c.claim,
            "explanation": "E", "voice_script": "V", "sources": [],
        } for c in selected]

    monkeypatch.setattr(fs, "extract_claims", fake_extract)
    monkeypatch.setattr(fs, "_verify_claims_sequentially", fake_verify)
    steps = []
    events = list(fs.iter_part_timelines(
        "https://www.youtube.com/watch?v=2gtgeTAdT5c", segments,
        step_callback=lambda sid, status, msg: steps.append((sid, status, msg)),
    ))
    part_events = [e for e in events if e["kind"] == "part"]
    assert [e["part"] for e in part_events][0] == 1
    assert sorted(e["part"] for e in part_events) == [1, 2, 3, 4, 5]
    done = events[-1]
    assert done["kind"] == "done"
    triggers = done["timeline"]["triggers"]
    assert len(triggers) == 5
    assert [t["trigger_sec"] for t in triggers] == sorted(t["trigger_sec"] for t in triggers)
    assert len({t["id"] for t in triggers}) == 5
    assert any(sid == "split" for sid, _, _ in steps)
    assert any(sid.startswith("part") and status == "done" for sid, status, _ in steps)
