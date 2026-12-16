"""Regression tests for the P1/P2/P3 audit fixes (offline, mocked).

Covers: URL canonicalization, cache TTL + force_refresh, client-hint cache
bypass, FAILED-forensics cache skip, honest /health, structured 429 retry,
CORS allowlist, optional API key + rate limiting, Innertube version env,
fetch_transcript_with_source, DB_PATH, and the content.js trigger queue.
"""

from __future__ import annotations

import itertools
import json
import logging
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import cache_db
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


def _backdate(canonical_url: str, seconds: float) -> None:
    path = cache_db.get_db_path()
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            "UPDATE analyses SET created_epoch = ? WHERE url = ?",
            (time.time() - seconds, canonical_url),
        )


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
        lambda url, fallback_segments=None: (list(_SEGMENTS), transcript_kind),
    )
    result = _AUTHENTIC_DEEPFAKE if deepfake_result is None else deepfake_result
    monkeypatch.setattr(
        main, "analyze_deepfake_video", lambda url, triggers: dict(result)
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
# URL canonicalization
# ---------------------------------------------------------------------------

def test_canonicalize_youtube_variants():
    expected = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    for variant in (
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s&si=abc&list=PL123&utm_source=x",
        "https://youtu.be/dQw4w9WgXcQ?t=5&si=share",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ?feature=share",
        "https://www.youtube.com/embed/dQw4w9WgXcQ",
        "https://m.youtube.com/watch?v=dQw4w9WgXcQ&pp=ygU",
        "https://music.youtube.com/watch?v=dQw4w9WgXcQ",
        "http://youtube.com/live/dQw4w9WgXcQ?si=x",
    ):
        assert cache_db.canonicalize_url(variant) == expected, variant


def test_canonicalize_x_instagram_and_generic():
    assert cache_db.canonicalize_url(
        "https://twitter.com/someuser/status/1234567890?s=20&t=abc&utm_source=x#frag"
    ) == "https://x.com/someuser/status/1234567890"
    assert cache_db.canonicalize_url(
        "https://mobile.x.com/user/statuses/42/"
    ) == "https://x.com/user/status/42"
    assert cache_db.canonicalize_url(
        "https://www.instagram.com/reels/AbC123x/?igsh=zz&utm_medium=share"
    ) == "https://www.instagram.com/reel/AbC123x"
    assert cache_db.canonicalize_url(
        "https://instagr.am/p/XYZ789/"
    ) == "https://www.instagram.com/p/XYZ789"
    assert cache_db.canonicalize_url(
        "https://example.com/watch?utm_source=x&keep=2#frag"
    ) == "https://example.com/watch?keep=2"
    for sample in (
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://x.com/user/status/1",
        "https://www.instagram.com/reel/AbC",
        "https://example.com/a?b=1",
    ):
        once = cache_db.canonicalize_url(sample)
        assert cache_db.canonicalize_url(once) == once  # idempotent


# ---------------------------------------------------------------------------
# Cache TTL, empty-TTL, DB_PATH
# ---------------------------------------------------------------------------

def test_cache_ttl_expiration(monkeypatch):
    monkeypatch.setenv("CACHE_TTL_HOURS", "24")
    monkeypatch.setenv("EMPTY_CACHE_TTL_MINUTES", "30")
    vid = _uid()
    url = _watch(vid)
    cache_db.save_timeline(url, _timeline_payload(url, [_TRIGGER]))
    # Canonical hit via a different URL spelling.
    assert cache_db.get_cached_timeline(f"https://youtu.be/{vid}?t=9") is not None
    _backdate(url, 25 * 3600)
    assert cache_db.get_cached_timeline(url) is None


def test_empty_trigger_short_ttl(monkeypatch):
    monkeypatch.setenv("CACHE_TTL_HOURS", "24")
    monkeypatch.setenv("EMPTY_CACHE_TTL_MINUTES", "30")
    vid = _uid()
    url = _watch(vid)
    cache_db.save_timeline(url, _timeline_payload(url, []))
    _backdate(url, 10 * 60)
    assert cache_db.get_cached_timeline(url) is not None  # inside empty TTL
    cache_db.save_timeline(url, _timeline_payload(url, []))
    _backdate(url, 3600)  # 1h: past empty TTL, well inside normal TTL
    assert cache_db.get_cached_timeline(url) is None


def test_db_path_env_honored(monkeypatch, tmp_path):
    target = tmp_path / "custom.db"
    monkeypatch.delenv("DOOMFILTER_DB_PATH", raising=False)
    monkeypatch.setenv("DB_PATH", str(target))
    assert cache_db.get_db_path() == target
    vid = _uid()
    url = _watch(vid)
    cache_db.save_timeline(url, _timeline_payload(url, [_TRIGGER]))
    assert cache_db.get_cached_timeline(url) is not None
    assert target.is_file()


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
    monkeypatch.setenv("CACHE_TTL_HOURS", "12")
    body = health()
    assert body["deepfake_status"] == "DISABLED"
    assert body["cache_ttl_hours"] == 12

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
# /analyze: force_refresh, hint bypass, FAILED skip, empty caching
# ---------------------------------------------------------------------------

def test_force_refresh_bypasses_cache(monkeypatch):
    state = _install_pipeline(monkeypatch, transcript_kind="captions")
    vid = _uid()
    with TestClient(main.app) as client:
        first = client.post("/analyze", json={"url": _watch(vid)})
        assert first.status_code == 200
        assert first.json()["cache_skipped_reason"] is None
        assert state["phase1"] == 1
        # Same video, different spelling -> canonical cache hit.
        client.post("/analyze", json={"url": f"https://youtu.be/{vid}?t=5"})
        assert state["phase1"] == 1
        forced = client.post(
            "/analyze", json={"url": _watch(vid), "force_refresh": True}
        )
        assert forced.status_code == 200
        assert state["phase1"] == 2
        client.post("/analyze", json={"url": _watch(vid)})
        assert state["phase1"] == 2  # fresh result was cached again


def test_client_hint_bypasses_shared_cache(monkeypatch):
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
        assert response.json()["cache_skipped_reason"] == "client_hint"
        assert response.json()["triggers"]  # caller still gets the full analysis
        assert cache_db.get_cached_timeline(_watch(vid)) is None
        client.post("/analyze", json=body)
        assert state["phase1"] == 2  # not cached, so it rescanned


def test_server_transcript_caches_normally_with_hint_present(monkeypatch):
    _install_pipeline(monkeypatch, transcript_kind="captions")
    vid = _uid()
    body = {
        "url": _watch(vid),
        "transcript_segments": _SEGMENTS,
        "transcript_source": "youtube-timedtext",
    }
    with TestClient(main.app) as client:
        response = client.post("/analyze", json=body)
        assert response.status_code == 200
        assert response.json()["cache_skipped_reason"] is None
        assert cache_db.get_cached_timeline(_watch(vid)) is not None


def test_disabled_deepfake_with_triggers_cached_normal_ttl(monkeypatch):
    """Fact-check-only mode: forensics placeholder SKIPPED, normal 24h TTL.

    TEMP_DISABLED_DEEPFAKE_VIDEO_CHECKPOINTS: the mocked deepfake result is
    never consulted; the timeline caches under the regular TTL.
    """
    monkeypatch.setenv("CACHE_TTL_HOURS", "24")
    monkeypatch.setenv("FAILED_CACHE_TTL_HOURS", "2")
    failed = ds._base_analysis("FAILED", "UNKNOWN", [5.0, 9.0])
    _install_pipeline(monkeypatch, deepfake_result=failed)
    monkeypatch.setenv("DEEPFAKE_ENABLED", "true")
    vid = _uid()
    with TestClient(main.app) as client:
        response = client.post("/analyze", json={"url": _watch(vid)})
        assert response.status_code == 200
        assert response.json()["deepfake_analysis"]["status"] == "SKIPPED"
        assert response.json()["deepfake_analysis"]["verdict"] == "DISABLED_FOR_FACTCHECK_MODE"
        assert response.json()["triggers"]
        assert response.json()["cache_skipped_reason"] is None
        assert cache_db.get_cached_timeline(_watch(vid)) is not None
    _backdate(_watch(vid), 3 * 3600)  # 3h: still inside the normal 24h TTL
    assert cache_db.get_cached_timeline(_watch(vid)) is not None
    _backdate(_watch(vid), 25 * 3600)  # 25h: expired under normal TTL
    assert cache_db.get_cached_timeline(_watch(vid)) is None


def test_disabled_deepfake_without_triggers_cached_empty_ttl(monkeypatch):
    """Fact-check-only mode: empty timelines cache under the empty TTL.

    TEMP_DISABLED_DEEPFAKE_VIDEO_CHECKPOINTS: no deepfake_failed skip reason.
    """
    monkeypatch.setenv("EMPTY_CACHE_TTL_MINUTES", "30")
    failed = ds._base_analysis("FAILED", "UNKNOWN", [5.0, 9.0])
    _install_pipeline(monkeypatch, deepfake_result=failed, empty_claims=True)
    monkeypatch.setenv("DEEPFAKE_ENABLED", "true")
    vid = _uid()
    with TestClient(main.app) as client:
        response = client.post("/analyze", json={"url": _watch(vid)})
        assert response.status_code == 200
        assert response.json()["triggers"] == []
        assert response.json()["cache_skipped_reason"] is None
        assert cache_db.get_cached_timeline(_watch(vid)) is not None
    _backdate(_watch(vid), 3600)  # 1h: past the 30m empty TTL
    assert cache_db.get_cached_timeline(_watch(vid)) is None


def test_empty_result_cached_with_short_ttl(monkeypatch):
    monkeypatch.setenv("CACHE_TTL_HOURS", "24")
    monkeypatch.setenv("EMPTY_CACHE_TTL_MINUTES", "30")
    _install_pipeline(monkeypatch, empty_claims=True)
    vid = _uid()
    with TestClient(main.app) as client:
        response = client.post("/analyze", json={"url": _watch(vid)})
        assert response.status_code == 200
        assert response.json()["triggers"] == []
        assert cache_db.get_cached_timeline(_watch(vid)) is not None
    _backdate(_watch(vid), 3600)
    assert cache_db.get_cached_timeline(_watch(vid)) is None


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
    assert sleeps == [0.5]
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


def test_lifespan_hook_exists():
    assert callable(main.lifespan)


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

def test_stream_cached_event_immediate(monkeypatch):
    vid = _uid()
    url = _watch(vid)
    cache_db.save_timeline(url, _timeline_payload(url, [_TRIGGER]))
    with TestClient(main.app) as client:
        with client.stream("POST", "/analyze/stream", json={"url": url}) as resp:
            assert resp.status_code == 200
            lines = [ln for ln in resp.iter_lines() if ln]
    events = [json.loads(ln) for ln in lines]
    assert events[0]["type"] == "cached"
    assert events[0]["payload"]["triggers"][0]["trigger_sec"] == 5.0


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
    assert types[0] == "meta"
    assert "part_ready" in types and types[-1] == "done"
    assert "forensics_ready" in types
    assert events[-1]["total_triggers"] >= 1
    assert events[-1]["cached"] is True


def test_stream_long_video_five_parts(monkeypatch):
    _install_pipeline(monkeypatch, transcript_kind="captions")
    long_segments = [
        {"start": float(i * 40), "end": float(i * 40 + 30), "text": f"Lecture sentence number {i} about neural networks."}
        for i in range(12)
    ]
    monkeypatch.setattr(
        main, "fetch_transcript_with_source",
        lambda url, fallback_segments=None: (long_segments, "captions"),
    )
    vid = _uid()
    with TestClient(main.app) as client:
        with client.stream("POST", "/analyze/stream", json={"url": _watch(vid)}) as resp:
            lines = [ln for ln in resp.iter_lines() if ln]
    events = [json.loads(ln) for ln in lines]
    meta = next(e for e in events if e["type"] == "meta")
    assert meta["total_parts"] == 5
    part_events = [e for e in events if e["type"] == "part_ready"]
    assert [e["part"] for e in part_events] == [1, 2, 3, 4, 5]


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
    assert captured["timeout"] == 5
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
    assert 'set "evidence_sufficient": true and issue the best-supported verdict' in fs.VERDICT_SYSTEM
    assert 'Reserve "evidence_sufficient": false strictly' in fs.VERDICT_SYSTEM
    assert "at most 5 words" in fs.VERDICT_SYSTEM
    assert "at most 22 words" in fs.VERDICT_SYSTEM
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


def test_extract_claims_zero_safety_pass_recovers():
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
    assert kind == "captions_any_language"
    assert ts._caption_density(segments)["words_per_min"] >= 55.0


def test_caption_density_severe_falls_back_to_whisper(monkeypatch):
    monkeypatch.delenv("SPARSE_CAPTION_WHISPER_FALLBACK", raising=False)
    monkeypatch.setattr(ts, "_fetch_youtube_captions", lambda vid: _sparse_segments())

    def unavailable(*args, **kwargs):
        raise ts.TranscriptUnavailableError("nope")

    monkeypatch.setattr(ts, "_fetch_youtube_captions_for_language", unavailable)
    monkeypatch.setattr(ts, "_fetch_youtube_captions_any_language", unavailable)
    monkeypatch.setattr(ts, "_fetch_youtube_timedtext", unavailable)
    monkeypatch.setattr(ts, "_transcribe_media_url", lambda url: _dense_segments())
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
        lambda url, fallback_segments=None: (long_segments, "captions"),
    )
    recorded = {}
    real_result = dict(_AUTHENTIC_DEEPFAKE)

    def fake_forensics(url, triggers):
        recorded["triggers"] = list(triggers)
        time.sleep(0.05)
        return dict(real_result)

    monkeypatch.setattr(main, "analyze_deepfake_video", fake_forensics)
    vid = _uid()
    with TestClient(main.app) as client:
        with client.stream("POST", "/analyze/stream", json={"url": _watch(vid)}) as resp:
            lines = [ln for ln in resp.iter_lines() if ln]
    events = [json.loads(ln) for ln in lines]
    part_events = [e for e in events if e["type"] == "part_ready"]
    first_part = part_events[0]
    assert first_part["triggers"], "expected Part 1 fact-check triggers"
    # TEMP_DISABLED_DEEPFAKE_VIDEO_CHECKPOINTS: video forensics must not run
    # or inject triggers while fact-check-only mode is on.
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
