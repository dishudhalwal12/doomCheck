"""Offline core tests for DoomFilter backend (no network, no API keys)."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import deepfake_service as ds
import evaluate_benchmark as eb
import factcheck_service as fs
import pytest
import transcript_service as ts

# ---------------------------------------------------------------------------
# Transcript URL classification + timedtext parsing
# ---------------------------------------------------------------------------

def test_youtube_url_classification():
    assert ts.classify_video_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == (
        "youtube",
        "dQw4w9WgXcQ",
    )
    assert ts.classify_video_url("https://youtu.be/dQw4w9WgXcQ?t=10") == ("youtube", "dQw4w9WgXcQ")
    assert ts.classify_video_url("https://www.youtube.com/shorts/abcdefghijk") == (
        "youtube",
        "abcdefghijk",
    )
    assert ts.classify_video_url("https://x.com/user/status/1234567890") == ("x", None)
    assert ts.classify_video_url("https://www.instagram.com/reel/ABC123/") == ("instagram", None)
    for bad in (
        "",
        "https://example.com/video",
        "https://www.youtube.com/watch?v=short",
        "https://x.com/home",
        "https://www.instagram.com/explore/",
    ):
        with pytest.raises(ts.UnsupportedUrlError):
            ts.classify_video_url(bad)


def test_timedtext_parsers():
    json3 = json.dumps(
        {
            "events": [
                {"tStartMs": 0, "dDurationMs": 1500, "segs": [{"utf8": "Hello "}, {"utf8": "world\n"}]},
                {"tStartMs": 2000, "segs": [{"utf8": "Next line"}]},
                {"tStartMs": 6000, "dDurationMs": 500, "segs": [{"utf8": "Third &amp; last"}]},
            ]
        }
    )
    segments = ts._parse_timedtext_json3(json3)
    assert segments[0] == {"start": 0.0, "end": 1.5, "text": "Hello world"}
    assert segments[1]["start"] == 2.0 and segments[1]["end"] == 6.0
    assert segments[2]["text"] == "Third & last"

    srv3 = (
        '<timedtext><body><p t="1500" d="2000">Millis</p>'
        '<p t="4000" d="1000">Next</p></body></timedtext>'
    )
    xml_segments = ts._parse_timedtext_xml(srv3)
    assert xml_segments[0] == {"start": 1.5, "end": 3.5, "text": "Millis"}


def test_sanitize_fallback_segments():
    cleaned = ts.sanitize_transcript_segments(
        [
            {"start": 5, "end": 4, "text": "  swapped   ends "},
            {"startMs": 8000, "endMs": 9500, "text": "Millis row"},
            {"start": 5, "end": 6, "text": "swapped ends"},
            {"start": "bad", "end": 1, "text": "x"},
        ]
    )
    assert cleaned == [
        {"start": 5.0, "end": 6.0, "text": "swapped ends"},
        {"start": 8.0, "end": 9.5, "text": "Millis row"},
    ]


def test_caption_track_choice_and_signed_url():
    tracks = [
        {"languageCode": "hi", "kind": "", "baseUrl": "https://x/hi"},
        {"languageCode": "en", "kind": "asr", "baseUrl": "https://x/en-asr"},
        {"languageCode": "en", "kind": "", "baseUrl": "https://x/en-manual?sig=abc"},
    ]
    chosen = ts._choose_caption_track(tracks)
    assert chosen is not None and chosen["baseUrl"].startswith("https://x/en-manual")
    assert ts._caption_track_url("dQw4w9WgXcQ", chosen) == "https://x/en-manual?sig=abc&fmt=json3"


# ---------------------------------------------------------------------------
# Fact-check grouping / windows / pacing / demo
# ---------------------------------------------------------------------------

def test_group_transcript_sentence_ends():
    segments = [
        {"start": 0.0, "end": 1.2, "text": "Hello everyone."},
        {"start": 1.3, "end": 3.0, "text": "Today we talk about the moon."},
        {"start": 3.1, "end": 4.9, "text": "It is made of cheese."},
        {"start": 5.0, "end": 6.2, "text": "That claim is wild"},
        {"start": 6.3, "end": 8.4, "text": "but people share it online."},
        {"start": 12.0, "end": 14.25, "text": "The mission launched in 1969 and"},
        {"start": 14.3, "end": 16.4, "text": "returned safely to Earth."},
    ]
    chunks = fs.group_transcript(segments)
    assert [chunk.end for chunk in chunks] == [1.2, 3.0, 4.9, 8.4, 16.4]


def test_transcript_windows_overlap():
    chunks = [
        fs.TranscriptChunk(i + 1, i * 10.0, i * 10.0 + 8.0, f"Chunk text {i + 1}.")
        for i in range(30)
    ]
    windows = fs.make_transcript_windows(chunks, window_sec=90, overlap_sec=15)
    assert len(windows) >= 4
    assert {c.chunk_id for c in windows[0]} & {c.chunk_id for c in windows[1]}
    assert all(
        windows[i][-1].chunk_id < windows[i + 1][-1].chunk_id
        for i in range(len(windows) - 1)
    )


def test_pacing_spacing():
    def claim(text, moment, importance):
        return fs.ExtractedClaim(text, text, importance, moment, 1, text)

    selected = fs.select_paced_claims(
        [
            claim("a", 2, 3),
            claim("b", 5, 9),
            claim("c", 15, 4),
            claim("d", 22, 8),
            claim("e", 30, 5),
            claim("f", 41, 8),
        ],
        14.0,
    )
    assert [item.claim for item in selected] == ["b", "d", "f"]
    times = [item.trigger_sec for item in selected]
    assert all(times[i + 1] - times[i] >= 14 for i in range(len(times) - 1))


def test_demo_timeline_shape():
    demo = fs.get_demo_timeline()
    assert demo["deepfake_status"] == "COMPLETED"
    assert [t["trigger_sec"] for t in demo["triggers"]] == [10.0, 25.0, 42.0]
    analysis = demo["deepfake_analysis"]
    assert analysis["status"] == "COMPLETED"
    assert analysis["verdict"] == "AUTHENTIC"
    assert 0.0 <= analysis["deepfake_score"] <= 1.0
    assert -1.0 <= analysis["lip_sync_correlation"] <= 1.0
    assert analysis["lip_sync_status"] == "SYNCED"
    assert analysis["frames_analyzed"] == 8


class _FakeCompletions:
    def __init__(self, content):
        self.content = content

    def create(self, **_kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))]
        )


class _FakeClient:
    def __init__(self, content):
        self.chat = SimpleNamespace(completions=_FakeCompletions(content))

    def close(self):
        pass


def test_extract_claims_fields_and_dedupe():
    segments = [
        {"start": 0.0, "end": 2.0, "text": "The WHO ruled out the lab leak for good."},
        {"start": 18.0, "end": 20.0, "text": "Vaccines rewrite DNA."},
    ]
    chunks = fs.group_transcript(segments)
    payload = json.dumps(
        {
            "claims": [
                {
                    "chunk_id": 1,
                    "claim": "The WHO ruled out the lab leak for good.",
                    "assertion": "WHO eliminated lab-leak origin in 2021.",
                    "specific_detail": "WHO 2021 lab leak extremely unlikely",
                    "search_query": "WHO lab leak 2021",
                    "counterevidence_query": "WHO lab leak extremely unlikely not ruled out",
                    "importance": 9,
                },
                {
                    "chunk_id": 1,
                    "claim": "The WHO ruled out the lab leak for good.",
                    "assertion": "WHO eliminated lab-leak origin in 2021.",
                    "search_query": "dupe",
                    "importance": 1,
                },
            ]
        }
    )
    config = fs.LLMConfig(api_key="test", base_url=None, model="fake", timeout=30.0)
    claims = fs.extract_claims(chunks, _FakeClient(payload), config)
    assert len(claims) == 1
    assert claims[0].trigger_sec == 2.0
    assert claims[0].assertion.startswith("WHO eliminated")
    assert claims[0].counterevidence_query.startswith("WHO lab leak extremely")


# ---------------------------------------------------------------------------
# Claim script-drift guard (Arabic claim on a non-Arabic source chunk)
# ---------------------------------------------------------------------------

_ARABIC_DRIFT_CLAIM = "لقد قلتم ان ما تسمرتي هي الكتاب المقدس لام"
_HINDI_SOURCE_CHUNK = "आपने कहा कि समर्थी ही पवित्र पुस्तक है"
_ENGLISH_ASSERTION = "Speaker said Samriti is the holy book."


def test_claim_script_guard_cases():
    # (a) Arabic-drifted claim on a Hindi chunk -> clean English assertion.
    assert (
        fs._guard_claim_script(_ARABIC_DRIFT_CLAIM, _HINDI_SOURCE_CHUNK, _ENGLISH_ASSERTION)
        == _ENGLISH_ASSERTION
    )
    # (b) Assertion itself Arabic-drifted -> verbatim source chunk text.
    assert (
        fs._guard_claim_script(_ARABIC_DRIFT_CLAIM, _HINDI_SOURCE_CHUNK, _ARABIC_DRIFT_CLAIM)
        == _HINDI_SOURCE_CHUNK
    )
    # (c) Legitimate Arabic claim (Arabic source chunk) -> untouched.
    arabic_source = "هذا نص عربي يتحدث عن الكتاب المقدس"
    assert fs._guard_claim_script(_ARABIC_DRIFT_CLAIM, arabic_source, _ENGLISH_ASSERTION) == _ARABIC_DRIFT_CLAIM
    # (d) Verbatim Devanagari / plain-English claims -> untouched.
    assert fs._guard_claim_script(_HINDI_SOURCE_CHUNK, _HINDI_SOURCE_CHUNK, _ENGLISH_ASSERTION) == _HINDI_SOURCE_CHUNK
    assert fs._guard_claim_script("Plain English claim.", _HINDI_SOURCE_CHUNK, _ENGLISH_ASSERTION) == "Plain English claim."
    # (f) Urdu-script chunk (Whisper script flip) but transcript explicitly
    # not Arabic-dominant -> still replaced by the clean assertion.
    urdu_chunk = "دنی دیونے سپٹویر ٹیکنالوجی پارک کا یہاں اُدھ گھاٹن کیا ہے"
    assert (
        fs._guard_claim_script(_ARABIC_DRIFT_CLAIM, urdu_chunk, _ENGLISH_ASSERTION, allow_arabic=False)
        == _ENGLISH_ASSERTION
    )
    # Dominance helper: Hindi/English/mostly-Hindi -> False; Urdu -> True.
    assert fs._is_arabic_dominant_script(_HINDI_SOURCE_CHUNK) is False
    assert fs._is_arabic_dominant_script(urdu_chunk) is True
    assert fs._is_arabic_dominant_script(_HINDI_SOURCE_CHUNK + " " + urdu_chunk[:6]) is False
    assert fs._is_arabic_dominant_script("Plain English transcript about parks and cities.") is False


def test_claim_script_guard_integration_paths():
    # Phase 1 parser: drifted LLM claim becomes the English assertion.
    chunks = fs.group_transcript([{"start": 0.0, "end": 2.0, "text": _HINDI_SOURCE_CHUNK}])
    payload = json.dumps(
        {
            "claims": [
                {
                    "chunk_id": 1,
                    "claim": _ARABIC_DRIFT_CLAIM,
                    "assertion": _ENGLISH_ASSERTION,
                    "specific_detail": "Samriti holy book",
                    "search_query": "Samriti holy book",
                    "counterevidence_query": "Samriti holy book debunked",
                    "importance": 9,
                }
            ]
        }
    )
    config = fs.LLMConfig(api_key="test", base_url=None, model="fake", timeout=30.0)
    claims = fs.extract_claims(chunks, _FakeClient(payload), config)
    assert len(claims) == 1
    assert claims[0].claim == _ENGLISH_ASSERTION

    # (e) Trigger finalization: a manually drifted ExtractedClaim still
    # renders the clean assertion in the trigger dict.
    drifted = fs.ExtractedClaim(
        claim=_ARABIC_DRIFT_CLAIM,
        search_query="Samriti holy book",
        importance=5.0,
        trigger_sec=17.0,
        chunk_id=1,
        context=_HINDI_SOURCE_CHUNK,
        assertion=_ENGLISH_ASSERTION,
    )
    results = [{"title": "Example", "url": "https://example.com/x", "snippet": "s"}]
    data = {
        "evidence_sufficient": True,
        "verdict": "MISLEADING",
        "confidence": 0.8,
        "headline": "Holy Book Claim Unsupported",
        "explanation": "Claim says the text is holy. Source shows no such attribution.",
        "counterevidence_assessment": "none found",
        "voice_script": "Fact check. Holy book claim unsupported.",
        "source_indexes": [1],
    }
    trigger = fs._trigger_from_verdict_data(drifted, results, data)
    assert trigger is not None
    assert trigger["claim"] == _ENGLISH_ASSERTION


def test_claim_script_guard_urdu_chunk_in_hindi_transcript():
    # Regression (hC0CeP1tI4g): Whisper flipped one Hindi chunk into Urdu
    # script; the claim quoted it verbatim and the old chunk-level exemption
    # let Arabic reach the HUD. Transcript-level dominance must replace it.
    urdu_chunk = "دنی دیونے سپٹویر ٹیکنالوجی پارک کا یہاں اُدھ گھاٹن کیا ہے"
    hindi_long = (_HINDI_SOURCE_CHUNK + " ") * 4
    chunks = [
        fs.TranscriptChunk(1, 0.0, 10.0, hindi_long),
        fs.TranscriptChunk(2, 10.0, 12.0, urdu_chunk),
    ]
    payload = json.dumps(
        {
            "claims": [
                {
                    "chunk_id": 2,
                    "claim": urdu_chunk,
                    "assertion": _ENGLISH_ASSERTION,
                    "specific_detail": "STPI Bareilly park",
                    "search_query": "STPI Bareilly park",
                    "counterevidence_query": "STPI Bareilly park name",
                    "importance": 9,
                }
            ]
        }
    )
    config = fs.LLMConfig(api_key="test", base_url=None, model="fake", timeout=30.0)
    claims = fs.extract_claims(chunks, _FakeClient(payload), config)
    assert len(claims) == 1
    assert claims[0].claim == _ENGLISH_ASSERTION
    assert claims[0].source_arabic_dominant is False

    results = [{"title": "Example", "url": "https://example.com/x", "snippet": "s"}]
    data = {
        "evidence_sufficient": True,
        "verdict": "MISLEADING",
        "confidence": 0.8,
        "headline": "Wrong Park Name Shown",
        "explanation": "Claim says a park was inaugurated. Source shows a different name.",
        "counterevidence_assessment": "none found",
        "voice_script": "Fact check. Wrong park name shown.",
        "source_indexes": [1],
    }
    # Trigger layer: Urdu context + non-Arabic-dominant flag -> assertion.
    flipped = fs.ExtractedClaim(
        claim=urdu_chunk,
        search_query="q",
        importance=5.0,
        trigger_sec=176.0,
        chunk_id=2,
        context=urdu_chunk,
        assertion=_ENGLISH_ASSERTION,
        source_arabic_dominant=False,
    )
    trigger = fs._trigger_from_verdict_data(flipped, results, data)
    assert trigger is not None and trigger["claim"] == _ENGLISH_ASSERTION
    # Legit Arabic transcript: dominant flag -> Arabic claim untouched.
    legit = fs.ExtractedClaim(
        claim=urdu_chunk,
        search_query="q",
        importance=5.0,
        trigger_sec=176.0,
        chunk_id=2,
        context=urdu_chunk,
        assertion=_ENGLISH_ASSERTION,
        source_arabic_dominant=True,
    )
    trigger2 = fs._trigger_from_verdict_data(legit, results, data)
    assert trigger2 is not None and trigger2["claim"] == urdu_chunk

    # End-to-end legit Arabic: Arabic-dominant transcript keeps Arabic claim.
    arabic_chunks = [fs.TranscriptChunk(1, 0.0, 2.0, urdu_chunk + " " + urdu_chunk)]
    payload2 = json.dumps(
        {
            "claims": [
                {
                    "chunk_id": 1,
                    "claim": urdu_chunk,
                    "assertion": _ENGLISH_ASSERTION,
                    "specific_detail": "park",
                    "search_query": "park",
                    "counterevidence_query": "park debunked",
                    "importance": 9,
                }
            ]
        }
    )
    claims2 = fs.extract_claims(arabic_chunks, _FakeClient(payload2), config)
    assert len(claims2) == 1
    assert claims2[0].claim == urdu_chunk
    assert claims2[0].source_arabic_dominant is True


def test_sparse_caption_branch_ignores_any_language(monkeypatch):
    def track(words_per_line):
        return [
            {"start": float(s), "end": float(s + 5), "text": " ".join(["word"] * words_per_line)}
            for s in range(0, 300, 5)
        ]

    primary_sparse = track(2)   # 24 wpm over 300s -> sparse
    hi_dense = track(20)        # 240 wpm -> densest en/hi candidate
    en_sparse = track(3)
    any_lang_densest = track(40)  # would win on density if consulted

    any_language_called = []
    monkeypatch.setattr(ts, "_fetch_youtube_captions", lambda _vid: primary_sparse)

    def fake_for_language(_vid, language):
        return hi_dense if language == "hi" else en_sparse

    def fake_any_language(_vid):
        any_language_called.append(True)
        return any_lang_densest

    monkeypatch.setattr(ts, "_fetch_youtube_captions_for_language", fake_for_language)
    monkeypatch.setattr(ts, "_fetch_youtube_captions_any_language", fake_any_language)

    segments, kind = ts.fetch_transcript_with_source("https://www.youtube.com/watch?v=2gtgeTAdT5c")
    assert any_language_called == []
    assert kind == "captions_hi"
    assert segments == hi_dense


def _hint_track(words_per_line):
    return [
        {"start": float(s), "end": float(s + 5), "text": " ".join(["word"] * words_per_line)}
        for s in range(0, 300, 5)
    ]


def test_dense_extension_hint_skips_caption_api(monkeypatch):
    # Fast path: a dense page-context hint must return immediately without
    # touching the caption API (the path that still works under 403/429).
    caption_calls = []

    def forbidden_captions(video_id):
        caption_calls.append(video_id)
        raise AssertionError("caption API must not be called when a dense hint exists")

    monkeypatch.setattr(ts, "_fetch_youtube_captions", forbidden_captions)
    hint = _hint_track(10)  # ~120 wpm over 305s -> not sparse
    segments, kind = ts.fetch_transcript_with_source(
        "https://www.youtube.com/watch?v=2gtgeTAdT5c", fallback_segments=hint
    )
    assert caption_calls == []
    assert kind == "extension_hint"
    assert segments == hint


def test_sparse_extension_hint_falls_through_to_captions(monkeypatch):
    # A sparse hint must not short-circuit: density-scored captions still win.
    primary_dense = _hint_track(10)
    monkeypatch.setattr(ts, "_fetch_youtube_captions", lambda _vid: primary_dense)
    sparse_hint = _hint_track(1)  # ~12 wpm over 305s -> sparse
    segments, kind = ts.fetch_transcript_with_source(
        "https://www.youtube.com/watch?v=2gtgeTAdT5c", fallback_segments=sparse_hint
    )
    assert kind == "captions"
    assert segments == primary_dense


# ---------------------------------------------------------------------------
# Deepfake pure functions
# ---------------------------------------------------------------------------

def test_fft_artifact_checkerboard_vs_smooth():
    np = pytest.importorskip("numpy")
    smooth = np.tile(np.linspace(40, 180, 128, dtype=np.uint8), (128, 1))
    checker = ((np.indices((128, 128)).sum(axis=0) // 2) % 2 * 255).astype(np.uint8)
    assert ds.compute_fft_artifact_score(checker) > ds.compute_fft_artifact_score(smooth) + 0.3


def _landmarks(open_amount: float):
    points = [(0.0, 0.0)] * 478
    points[61] = (0.30, 0.50)
    points[291] = (0.70, 0.50)
    points[13] = (0.50, 0.50 - open_amount / 2)
    points[14] = (0.50, 0.50 + open_amount / 2)
    return points


def test_mouth_aspect_ratio():
    assert abs(ds.compute_mouth_aspect_ratio(_landmarks(0.10), 100, 100) - 0.25) < 1e-9
    assert abs(ds.compute_mouth_aspect_ratio(_landmarks(0.02), 100, 100) - 0.05) < 1e-9


def test_lip_sync_metrics():
    pytest.importorskip("numpy")
    times = [i * 0.5 for i in range(8)]
    base = [0.10 + 0.08 * math.sin(2 * math.pi * t / 2.0) for t in times]
    corr, lag, status = ds._lip_sync_metrics(base, list(base), times, True)
    assert status == "SYNCED" and corr is not None and corr > 0.99
    delayed = [base[0]] + base[:-1]
    _corr2, lag2, status2 = ds._lip_sync_metrics(base, delayed, times, True)
    assert status2 == "LIP_SYNC_MISMATCH" and lag2 is not None and abs(lag2) > 180.0
    _corr3, _lag3, status3 = ds._lip_sync_metrics(base, [0.001 * (i + 1) for i in range(8)], times, False)
    assert status3 == "NO_SPEECH"


def test_fusion_windows_and_trigger_builder():
    assert ds.fuse_deepfake_scores(0.9, 0.2, 0.8, "SYNCED", 8)[0] == "DEEPFAKE_DETECTED"
    assert ds.fuse_deepfake_scores(0.1, 0.1, 0.8, "SYNCED", 8)[0] == "AUTHENTIC"
    assert ds.fuse_deepfake_scores(None, None, None, "UNKNOWN", 0) == ("NO_FACE_DETECTED", 0.0)
    assert ds.choose_sampling_window(None) == [5.0, 9.0]
    assert ds.choose_sampling_window([{"trigger_sec": 18.4}]) == [14.4, 18.4]
    assert ds.choose_sampling_window([{"trigger_sec": 2.0}]) == [0.0, 4.0]

    deep = ds._base_analysis(
        "COMPLETED", "DEEPFAKE_DETECTED", [14.0, 18.0],
        score=0.82, visual=0.9, fft=0.4, corr=0.1,
        lip_status="LIP_SYNC_MISMATCH", lag_ms=210.0, frames=8,
    )
    trigger = ds.build_deepfake_trigger(deep, 3)
    assert trigger is not None
    assert trigger["id"] == "claim_4"
    assert trigger["trigger_sec"] == 18.0
    assert trigger["sticker"] == "HULK_NO_CAP"
    assert trigger["kind"] == "deepfake"
    authentic = ds._base_analysis("COMPLETED", "AUTHENTIC", [5.0, 9.0], score=0.1, frames=8)
    assert ds.build_deepfake_trigger(authentic, 0) is None


def test_hf_label_parsing():
    fake_first = [{"label": "Fake", "score": 0.9}, {"label": "Real", "score": 0.1}]
    assert ds._fake_prob_from_label_scores(fake_first) == 0.9
    assert abs(ds._fake_prob_from_label_scores([{"label": "REAL", "score": 0.8}]) - 0.2) < 1e-9


def test_evaluate_label_normalization():
    assert eb._normalize_label("Fake", None) == 1
    assert eb._normalize_label("Real", None) == 0
    assert eb._normalize_label(0, ["Fake", "Real"]) == 1
    assert eb._normalize_label(1, ["Fake", "Real"]) == 0
    assert len(eb._evenly_spaced(list(range(100)), 5)) == 5


# ---------------------------------------------------------------------------
# API smoke (offline TestClient)
# ---------------------------------------------------------------------------

def test_api_health_demo_and_cache_migration():
    import cache_db
    import main
    from fastapi.testclient import TestClient

    with TestClient(main.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["deepfake_status"] in {
            "ACTIVE_LOCAL", "ACTIVE_HF_API", "DISABLED", "DEGRADED_MISSING_DEPS",
        }
        assert "llm_configured" in health.json()
        assert "cache_ttl_hours" in health.json()

        demo = client.get("/demo-timeline")
        assert demo.status_code == 200
        body = demo.json()
        assert body["deepfake_analysis"]["status"] == "COMPLETED"
        assert body["deepfake_status"] == "COMPLETED"
        assert [t["trigger_sec"] for t in body["triggers"]] == [10.0, 25.0, 42.0]

        # V1-era cached timeline (no deepfake_analysis) migrates instead of erroring.
        old_url = "https://youtu.be/pytestold01"
        cache_db.save_timeline(old_url, {
            "url": old_url,
            "deepfake_status": "PENDING_V2",
            "triggers": [{
                "id": "claim_1", "trigger_sec": 5.0, "verdict": "FALSE",
                "sticker": "HULK_NO_CAP", "headline": "Old", "claim": "Old claim.",
                "explanation": "Old.", "voice_script": "Old.", "sources": [],
            }],
        })
        migrated = client.post("/analyze", json={"url": old_url})
        assert migrated.status_code == 200
        assert migrated.json()["deepfake_analysis"]["status"] == "SKIPPED"
        assert migrated.json()["deepfake_status"] == "SKIPPED"


def test_analyze_text_endpoint(monkeypatch):
    import main
    from fastapi.testclient import TestClient

    monkeypatch.setenv("ANALYZE_RATE_LIMIT_PER_MIN", "0")
    monkeypatch.setattr(main, "ensure_llm_configured", lambda: None)
    monkeypatch.setattr(
        main,
        "analyze_text_claims",
        lambda text: {
            "claims": [
                {
                    "id": "claim_1",
                    "verdict": "VERIFIED",
                    "claim": text,
                    "explanation": "Confirmed by web search.",
                    "sources": [{"title": "Example", "url": "https://example.com"}],
                }
            ],
            "total_claims": 1,
        },
    )
    client = TestClient(main.app)
    resp = client.post("/analyze-text", json={"text": "Today is 16 December."})
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_claims"] == 1
    assert data["claims"][0]["verdict"] == "VERIFIED"


def test_analyze_image_endpoint(monkeypatch):
    import base64

    import main
    from fastapi.testclient import TestClient

    monkeypatch.setenv("ANALYZE_RATE_LIMIT_PER_MIN", "0")
    monkeypatch.setattr(
        main,
        "analyze_image_bytes",
        lambda raw: {
            "status": "COMPLETED",
            "verdict": "AUTHENTIC",
            "deepfake_score": 0.12,
            "visual_vit_prob": 0.10,
            "fft_artifact_score": 0.14,
        },
    )
    client = TestClient(main.app)
    b64 = base64.b64encode(b"fake-image-bytes").decode("ascii")
    resp = client.post("/analyze-image", json={"image_base64": b64})
    assert resp.status_code == 200
    assert resp.json()["deepfake_analysis"]["verdict"] == "AUTHENTIC"


def test_new_endpoints_enforce_api_key(monkeypatch):
    import main
    from fastapi.testclient import TestClient

    monkeypatch.setenv("DOOMFILTER_API_KEY", "test-secret-key")
    monkeypatch.setenv("ANALYZE_RATE_LIMIT_PER_MIN", "0")
    monkeypatch.setattr(main, "ensure_llm_configured", lambda: None)
    monkeypatch.setattr(main, "analyze_text_claims", lambda text: {"claims": [], "total_claims": 0})
    monkeypatch.setattr(main, "analyze_image_bytes", lambda raw: {"status": "SKIPPED", "verdict": "UNKNOWN"})
    client = TestClient(main.app)

    assert client.post("/analyze-text", json={"text": "hi"}).status_code == 401
    assert client.post("/analyze-image", json={"image_base64": "aGk="}).status_code == 401
    headers = {"X-API-Key": "test-secret-key"}
    assert client.post("/analyze-text", json={"text": "hi"}, headers=headers).status_code == 200
    assert client.post("/analyze-image", json={"image_base64": "aGk="}, headers=headers).status_code == 200
