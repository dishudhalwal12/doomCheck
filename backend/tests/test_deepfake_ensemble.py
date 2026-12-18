"""v1.3.0 ensemble tests: browser frames, dual image detector, audio, audit fixes."""

from __future__ import annotations

import base64
import json
import sys
import types
import wave
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
VIDEO_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def _jpeg_frame_b64(cv2, np, value: int = 128) -> str:
    frame = np.full((200, 200, 3), value, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", frame)
    assert ok
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _raiw_none(frames):
    return [None] * len(frames)


def _patch_frame_signals(monkeypatch, svc, *, vit, siglip, fft=0.0, face=True, v2=None, gend=None):
    monkeypatch.setattr(svc, "_detect_face_box", lambda frame: (10, 10, 50, 50) if face else None)
    monkeypatch.setattr(svc, "_new_frame_tracker", lambda: None)
    monkeypatch.setattr(svc, "_raiw_classify_frames", _raiw_none)
    monkeypatch.setattr(svc, "_v2_face_fake_probabilities", lambda crops: list(v2) if v2 is not None else [None] * len(crops))
    monkeypatch.setattr(svc, "_gend_fake_probabilities", lambda crops: list(gend) if gend is not None else [None] * len(crops))
    monkeypatch.setattr(svc, "_vit_fake_probabilities", lambda crops: list(vit))
    monkeypatch.setattr(svc, "_secondary_siglip2_probabilities", lambda crops: list(siglip))
    monkeypatch.setattr(svc, "compute_fft_artifact_score", lambda gray: fft)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)


# ---------------------------------------------------------------------------
# Fusion math / verdicts
# ---------------------------------------------------------------------------

def test_fuse_ensemble_frame_weights_and_fallback():
    import deepfake_service as svc

    siglip = {"real": 0.1, "deepfake": 0.3, "ai_generated": 0.6}
    # 0.50*0.8 + 0.35*0.9 + 0.15*0.2 = 0.745
    assert svc.fuse_ensemble_frame(0.8, siglip, 0.2) == pytest.approx(0.745)
    # Model B unavailable -> 0.65*Wvolf + 0.35*FFT
    assert svc.fuse_ensemble_frame(0.8, None, 0.2) == pytest.approx(0.59)
    # Wvolf missing -> renormalized SigLIP2 + FFT
    assert svc.fuse_ensemble_frame(None, siglip, 0.2) == pytest.approx((0.35 * 0.9 + 0.15 * 0.2) / 0.5)
    assert svc.fuse_ensemble_frame(None, None, 0.2) == pytest.approx(0.2)
    assert svc.fuse_ensemble_frame(0.8, None, None) == pytest.approx(0.8)
    assert svc.fuse_ensemble_frame(None, None, None) is None


@pytest.mark.parametrize(
    ("score", "verdict"),
    [(0.0, "AUTHENTIC"), (0.49, "AUTHENTIC"), (0.5, "SUSPICIOUS_MANIPULATION"),
     (0.77, "SUSPICIOUS_MANIPULATION"), (0.78, "DEEPFAKE_DETECTED"), (1.0, "DEEPFAKE_DETECTED")],
)
def test_ensemble_verdict_boundaries(score, verdict):
    import deepfake_service as svc

    assert svc._ensemble_verdict(score) == verdict


def test_label_normalization_by_name():
    import deepfake_service as svc

    siglip = svc._siglip2_scores_from_labels([
        {"label": "Real", "score": 0.1},
        {"label": "Deepfake", "score": 0.3},
        {"label": "AI-generated", "score": 0.6},
    ])
    assert siglip == {"real": 0.1, "deepfake": 0.3, "ai_generated": 0.6}
    assert svc._ai_generated_prob_from_labels([
        {"label": "Human", "score": 0.7}, {"label": "AI-generated", "score": 0.3},
    ]) == pytest.approx(0.3)
    fake, real = svc._audio_probs_from_labels([
        {"label": "spoof", "score": 0.8}, {"label": "bonafide", "score": 0.2},
    ])
    assert fake == pytest.approx(0.8) and real == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# analyze_video_frames_base64
# ---------------------------------------------------------------------------

def test_frames_median_suspicious_no_trigger(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    frames = [_jpeg_frame_b64(cv2, np) for _ in range(3)]
    _patch_frame_signals(monkeypatch, svc, vit=[0.9, 0.1, 0.9], siglip=[None, None, None], fft=0.0)
    result = svc.analyze_video_frames_base64(frames, [1.0, 2.0, 3.0], "canvas")
    assert result["status"] == "COMPLETED"
    # Dual-track: lone Wvolf track 0.9 with no corroborating family caps at
    # SUSPICIOUS (never diluted to AUTHENTIC, never convicted alone).
    assert result["deepfake_score"] == pytest.approx(0.9)
    assert result["verdict"] == "SUSPICIOUS_MANIPULATION"
    assert "SINGLE MODEL SIGNAL" in result["forensic_tags"]
    assert result["face_swap_score"] == pytest.approx(0.9)
    assert "ai_generated_score" not in result
    assert result["capture_source"] == "canvas"
    assert "FFT" in result["models_used"]
    assert svc.DEFAULT_SECONDARY_MODEL not in result["models_used"]
    assert svc.build_deepfake_trigger(result, 0) is None


def test_frames_deepfake_arms_trigger_at_median_timestamp(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    frames = [_jpeg_frame_b64(cv2, np) for _ in range(3)]
    siglip = {"real": 0.05, "deepfake": 0.9, "ai_generated": 0.05}
    _patch_frame_signals(monkeypatch, svc, vit=[0.95, 0.95, 0.95], siglip=[siglip] * 3, fft=0.9)
    result = svc.analyze_video_frames_base64(frames, [1.0, 2.0, 3.0], "tab_capture")
    assert result["verdict"] == "DEEPFAKE_DETECTED"
    assert result["ai_generated_score"] == pytest.approx(0.05)
    assert svc.DEFAULT_SECONDARY_MODEL in result["models_used"]
    trigger = svc.build_deepfake_trigger(result, 0)
    assert trigger is not None and trigger["kind"] == "deepfake"
    assert trigger["trigger_sec"] == pytest.approx(2.0)


def test_frames_no_face_undecodable_disabled_and_secondary_failure(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    frame = _jpeg_frame_b64(cv2, np)
    _patch_frame_signals(monkeypatch, svc, vit=[0.5], siglip=[None], face=False)
    result = svc.analyze_video_frames_base64([frame, frame], [0.0, 1.0], "canvas")
    assert result["verdict"] == "NO_FACE_DETECTED" and result["status"] == "COMPLETED"
    assert result["face_detected"] is False

    garbage = base64.b64encode(b"not an image").decode("ascii")
    failed = svc.analyze_video_frames_base64([garbage], [0.0], "canvas")
    assert failed["status"] == "FAILED" and failed["verdict"] == "UNKNOWN"

    # data:-prefixed frame decodes fine (face still absent here).
    prefixed = "data:image/jpeg;base64," + frame
    ok = svc.analyze_video_frames_base64([prefixed], [0.0], "canvas")
    assert ok["status"] == "COMPLETED"

    monkeypatch.setenv("DEEPFAKE_ENABLED", "off")
    skipped = svc.analyze_video_frames_base64([frame], [0.0], "canvas")
    assert skipped["status"] == "SKIPPED"
    monkeypatch.delenv("DEEPFAKE_ENABLED", raising=False)

    # Secondary raising must degrade to Wvolf+FFT, never fail the request.
    def boom(crops):
        raise RuntimeError("secondary unavailable")

    _patch_frame_signals(monkeypatch, svc, vit=[0.2], siglip=[], fft=0.2)
    monkeypatch.setattr(svc, "_secondary_siglip2_probabilities", boom)
    degraded = svc.analyze_video_frames_base64([frame], [0.0], "canvas")
    assert degraded["status"] == "COMPLETED" and degraded["verdict"] == "AUTHENTIC"


# ---------------------------------------------------------------------------
# /analyze-deepfake endpoint frame branch
# ---------------------------------------------------------------------------

def test_analyze_deepfake_endpoint_frames_bypass_legacy(monkeypatch):
    import main
    from fastapi.testclient import TestClient

    monkeypatch.setenv("ANALYZE_RATE_LIMIT_PER_MIN", "0")

    def legacy_must_not_run(url):
        raise AssertionError("legacy yt-dlp path ran despite frames")

    monkeypatch.setattr(main, "analyze_deepfake_video_full", legacy_must_not_run)
    seen: dict = {}

    def fake_frames(frames, timestamps, source=None):
        seen["frames"] = list(frames)
        seen["timestamps"] = list(timestamps)
        seen["source"] = source
        return {"status": "COMPLETED", "verdict": "AUTHENTIC", "deepfake_score": 0.1,
                "capture_source": source, "frames_analyzed": len(frames)}

    monkeypatch.setattr(main, "analyze_video_frames_base64", fake_frames)
    client = TestClient(main.app)
    tiny = base64.b64encode(b"\xff\xd8\xff\xe0tiny-jpeg").decode("ascii")
    resp = client.post("/analyze-deepfake", json={
        "url": VIDEO_URL, "video_frames": [tiny, tiny],
        "frame_timestamps_sec": [1.0, 2.0], "capture_source": "canvas",
    })
    assert resp.status_code == 200
    assert resp.json()["deepfake_analysis"]["verdict"] == "AUTHENTIC"
    assert seen["frames"] == [tiny, tiny] and seen["timestamps"] == [1.0, 2.0]
    assert seen["source"] == "canvas"


def test_analyze_deepfake_endpoint_all_invalid_frames_no_legacy(monkeypatch):
    import main
    from fastapi.testclient import TestClient

    monkeypatch.setenv("ANALYZE_RATE_LIMIT_PER_MIN", "0")
    monkeypatch.setattr(main, "analyze_deepfake_video_full",
                        lambda url: (_ for _ in ()).throw(AssertionError("legacy ran")))
    seen: dict = {}

    def fake_frames(frames, timestamps, source=None):
        seen["frames"] = list(frames)
        return {"status": "FAILED", "verdict": "UNKNOWN", "deepfake_score": 0.0}

    monkeypatch.setattr(main, "analyze_video_frames_base64", fake_frames)
    client = TestClient(main.app)
    resp = client.post("/analyze-deepfake", json={"url": VIDEO_URL, "video_frames": ["!!!"]})
    assert resp.status_code == 200
    assert seen["frames"] == []
    assert resp.json()["deepfake_analysis"]["status"] == "FAILED"


def test_analyze_deepfake_endpoint_without_frames_uses_legacy(monkeypatch):
    import main
    from fastapi.testclient import TestClient

    monkeypatch.setenv("ANALYZE_RATE_LIMIT_PER_MIN", "0")
    monkeypatch.setattr(main, "analyze_video_frames_base64",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("frames ran")))
    monkeypatch.setattr(main, "analyze_deepfake_video_full", lambda url: {
        "status": "COMPLETED", "verdict": "AUTHENTIC", "deepfake_score": 0.2,
        "sampled_window_sec": [5.0, 9.0], "frames_analyzed": 3,
    })
    client = TestClient(main.app)
    resp = client.post("/analyze-deepfake", json={"url": VIDEO_URL})
    assert resp.status_code == 200
    assert resp.json()["deepfake_analysis"]["deepfake_score"] == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# Dual image detector (max fusion)
# ---------------------------------------------------------------------------

def test_image_ensemble_uses_max_not_average(monkeypatch):
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(svc, "_detect_face_box", lambda frame: (10, 10, 50, 50))
    monkeypatch.setattr(svc, "_new_frame_tracker", lambda: None)
    monkeypatch.setattr(svc, "_raiw_classify_frames", _raiw_none)
    monkeypatch.setattr(svc, "_ai_image_probabilities", lambda images: [0.9])
    monkeypatch.setattr(svc, "_gend_fake_probabilities", lambda crops: [None] * len(crops))
    monkeypatch.setattr(svc, "_vit_fake_probabilities", lambda crops: [0.1])
    monkeypatch.setattr(svc, "compute_fft_artifact_score", lambda gray: 0.1)
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    result = svc.score_image_ensemble(image)
    assert result["ai_generated_score"] == pytest.approx(0.9)
    assert result["face_swap_score"] == pytest.approx(0.1)  # 0.85*0.1 + 0.15*0.1
    assert result["deepfake_score"] == pytest.approx(0.9)  # max(), not 0.5 average
    assert result["verdict"] == "DEEPFAKE_DETECTED"
    assert result["face_detected"] is True
    assert svc.DEFAULT_AI_IMAGE_MODEL in result["models_used"]


def test_image_ensemble_no_face_ai_only_and_both_fail(monkeypatch):
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(svc, "_detect_face_box", lambda frame: None)
    monkeypatch.setattr(svc, "_new_frame_tracker", lambda: None)
    monkeypatch.setattr(svc, "_raiw_classify_frames", _raiw_none)
    monkeypatch.setattr(svc, "_ai_image_probabilities", lambda images: [0.3])
    monkeypatch.setattr(svc, "_vit_fake_probabilities",
                        lambda crops: (_ for _ in ()).throw(AssertionError("ViT ran without face")))
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    result = svc.score_image_ensemble(image)
    assert result["face_swap_score"] is None
    assert result["deepfake_score"] == pytest.approx(0.3)
    assert result["verdict"] == "AUTHENTIC" and result["face_detected"] is False

    monkeypatch.setattr(svc, "_ai_image_probabilities", lambda images: [None])
    failed = svc.score_image_ensemble(image)
    assert failed["verdict"] == "UNKNOWN" and failed["deepfake_score"] == 0.0


def test_analyze_image_bytes_dual_breakdown(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(svc, "_detect_face_box", lambda frame: (10, 10, 50, 50))
    monkeypatch.setattr(svc, "_new_frame_tracker", lambda: None)
    monkeypatch.setattr(svc, "_raiw_classify_frames", _raiw_none)
    monkeypatch.setattr(svc, "_ai_image_probabilities", lambda images: [0.85])
    monkeypatch.setattr(svc, "_gend_fake_probabilities", lambda crops: [None] * len(crops))
    monkeypatch.setattr(svc, "_vit_fake_probabilities", lambda crops: [0.2])
    monkeypatch.setattr(svc, "compute_fft_artifact_score", lambda gray: 0.2)
    frame = np.full((200, 200, 3), 90, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", frame)
    result = svc.analyze_image_bytes(encoded.tobytes())
    assert result["status"] == "COMPLETED"
    assert result["ai_generated_score"] == pytest.approx(0.85)
    assert result["face_swap_score"] == pytest.approx(0.2)
    assert result["deepfake_score"] == pytest.approx(0.85)
    assert result["face_detected"] is True


# ---------------------------------------------------------------------------
# Audio: PyAV decode, pipeline contract, endpoint
# ---------------------------------------------------------------------------

def _write_wav(path: Path, *, rate: int, seconds: int) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * rate * seconds)


def test_decode_audio_pcm16k_resamples_and_truncates(tmp_path):
    pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    short = tmp_path / "short.wav"
    _write_wav(short, rate=22050, seconds=1)
    samples, duration = svc._decode_audio_pcm16k(short.read_bytes())
    assert samples is not None and samples.dtype == np.float32
    assert len(samples) == 16000 and duration == pytest.approx(1.0)

    long = tmp_path / "long.wav"
    _write_wav(long, rate=8000, seconds=12)
    samples, duration = svc._decode_audio_pcm16k(long.read_bytes())
    assert samples is not None and len(samples) == 160000 and duration == pytest.approx(10.0)

    assert svc._decode_audio_pcm16k(b"not audio") == (None, 0.0)


def test_analyze_audio_bytes_verdict_tiers(monkeypatch):
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    monkeypatch.setattr(svc, "_decode_audio_pcm16k",
                        lambda raw: (np.zeros(16000, dtype=np.float32), 1.0))
    for fake, verdict in [(0.9, "VOICE_CLONE_DETECTED"), (0.6, "SUSPICIOUS_MANIPULATION"),
                          (0.2, "AUTHENTIC")]:
        monkeypatch.setattr(
            svc, "_audio_fake_probabilities",
            lambda samples, f=fake: (f, round(1.0 - f, 4), "MelodyMachine/Deepfake-audio-detection-V2"),
        )
        result = svc.analyze_audio_bytes(b"wav-bytes")
        assert result["status"] == "COMPLETED" and result["verdict"] == verdict
        assert result["fake_probability"] == pytest.approx(fake)
        assert result["duration_sec"] == pytest.approx(1.0)

    monkeypatch.setattr(svc, "_decode_audio_pcm16k", lambda raw: (None, 0.0))
    assert svc.analyze_audio_bytes(b"junk")["status"] == "FAILED"


def test_audio_pipeline_receives_raw_dict(monkeypatch):
    """The pipeline must be called with {"raw": float32[16k], "sampling_rate": 16000}."""
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    captured: dict = {}

    class FakePipeline:
        def __call__(self, payload):
            captured["payload"] = payload
            return [{"label": "fake", "score": 0.9}, {"label": "real", "score": 0.1}]

    monkeypatch.setattr(svc, "_AUDIO_PIPELINES", {"MelodyMachine/Deepfake-audio-detection-V2": FakePipeline()})
    monkeypatch.setattr(svc, "_AUDIO_FAILED_MODELS", {})
    # CI installs core requirements only (no `transformers`), so the service's
    # `from transformers import pipeline` guard would return early before the
    # cached fake classifier is ever invoked. Stub the module (the factory is
    # never called because the classifier is pre-cached above) so this test
    # exercises the raw-dict payload contract with or without transformers.
    def _unused_factory(*args, **kwargs):
        raise AssertionError("pipeline factory must not be called when classifier is cached")

    _fake_transformers = types.ModuleType("transformers")
    _fake_transformers.pipeline = _unused_factory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", _fake_transformers)
    monkeypatch.delenv("AUDIO_DEEPFAKE_MODEL", raising=False)
    samples = np.zeros(16000, dtype=np.float32)
    fake, real, model_used = svc._audio_fake_probabilities(samples)
    assert captured["payload"] == {"raw": samples, "sampling_rate": 16000}
    assert fake == pytest.approx(0.9) and real == pytest.approx(0.1)
    assert model_used == "MelodyMachine/Deepfake-audio-detection-V2"


def test_analyze_audio_endpoint_caps_and_auth(monkeypatch):
    import main
    from fastapi.testclient import TestClient

    monkeypatch.setenv("ANALYZE_RATE_LIMIT_PER_MIN", "0")
    seen: dict = {}

    def fake_audio(raw: bytes):
        seen["raw"] = raw
        return {"status": "COMPLETED", "verdict": "AUTHENTIC", "fake_probability": 0.1,
                "real_probability": 0.9, "model_used": "m", "duration_sec": 1.0}

    monkeypatch.setattr(main, "analyze_audio_bytes", fake_audio)
    client = TestClient(main.app)
    good = base64.b64encode(b"RIFF....WAVEfmt ").decode("ascii")
    resp = client.post("/analyze-audio", json={"audio_base64": good})
    assert resp.status_code == 200 and resp.json()["model_used"] == "m"

    assert client.post("/analyze-audio", json={"audio_base64": "!!!not-b64!!!" }).status_code == 400

    monkeypatch.setattr(main, "_AUDIO_MAX_BYTES", 4)
    assert client.post("/analyze-audio", json={"audio_base64": good}).status_code == 413
    monkeypatch.setattr(main, "_AUDIO_MAX_BYTES", 15 * 1024 * 1024)

    monkeypatch.setenv("DOOMFILTER_API_KEY", "test-secret-key")
    assert client.post("/analyze-audio", json={"audio_base64": good}).status_code == 401
    ok = client.post("/analyze-audio", json={"audio_base64": good}, headers={"X-API-Key": "test-secret-key"})
    assert ok.status_code == 200


# ---------------------------------------------------------------------------
# Benchmark --ensemble
# ---------------------------------------------------------------------------

def test_benchmark_ensemble_mode(monkeypatch):
    pytest.importorskip("PIL")
    import deepfake_service as svc
    import evaluate_benchmark as eb
    from PIL import Image

    assert eb.parse_args(["--ensemble"]).ensemble is True
    assert eb.parse_args([]).ensemble is False
    monkeypatch.setattr(svc, "score_image_ensemble", lambda bgr: {
        "deepfake_score": 0.9, "ai_generated_score": 0.9, "face_swap_score": 0.2,
        "fft_artifact_score": 0.2, "models_used": ["Ateeqq/ai-vs-human-image-detector"],
    })
    image = Image.new("RGB", (8, 8))
    y_true, y_scores, _lat, details = eb.score_samples_ensemble([(image, 1), (image, 0)])
    assert y_true == [1, 0] and y_scores == pytest.approx([0.9, 0.9])
    assert details[0]["ai_generated_score"] == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# Extension audit fixes (source-level, mirroring test_audit_fixes style)
# ---------------------------------------------------------------------------

def _read(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def test_extension_audit_fixes_v13():
    popup = _read("extension/popup.js")
    content = _read("extension/content.js")
    background = _read("extension/background.js")
    html = _read("extension/popup.html")
    css = _read("extension/popup.css")

    # F4/F10: http(s)-only sources, filter-then-take-2 in report and FLOAT.
    assert "function safeHttpUrl(value)" in popup
    assert "validSources.slice(0, 2)" in popup
    assert "doomSafeHttpUrl" in popup
    assert "validFloatSources.slice(0, 2)" in popup

    # F5: honest health pill.
    assert "llm_configured" in popup
    assert "NO LLM KEY" in popup and "FACT-CHECK" in popup
    assert '[data-state="factcheck"]' in css and '[data-state="warn"]' in css

    # F8: always-visible cancel while scanning.
    assert "Cancel active scan" in popup
    assert "ARMED \\u2715 Cancel" in popup or "ARMED \u2715 Cancel" in popup

    # F9: FLOAT cleanup + disabled without timeline + stale-result clearing.
    assert "__doomCleanup" in popup
    assert 'removeEventListener("mousemove", onDragMove)' in popup
    assert 'removeEventListener("mouseup", onDragEnd)' in popup
    assert "els.floatBtn.disabled = !state.lastTimeline" in popup
    assert "state.lastTimeline = null" in popup

    # F11: 11800-char selection truncation.
    assert "slice(0, 11800)" in background
    # Image toast shows both detectors.
    assert "ai_generated_score" in background and "face_swap_score" in background

    # F12/F6a + capture handler guards.
    assert "{ manual: true }" in content
    assert "DOOMFILTER_CAPTURE_FRAMES" in content
    assert "video.readyState >= 2" in content
    assert "video.videoWidth > 0" in content and "video.videoHeight > 0" in content
    for js_file in (REPO_ROOT / "extension").glob("*.js"):
        assert "DOOMFILTER_GET_STATE" not in js_file.read_text(encoding="utf-8"), js_file.name

    # captureVisibleTab fix: windowId (never tabId), 1 paused / 2 playing @600ms.
    assert "captureVisibleTab(windowId" in popup
    assert "captureVisibleTab(tabId" not in popup
    assert "tainted.paused ? 1 : 2" in popup
    assert "setTimeout(resolve, 600)" in popup

    # Audio panel: label+input trigger inside #advancedPanel, exactly 4 buttons.
    assert html.count("<button") == 4
    assert 'id="audioFileInput"' in html
    assert html.index('id="advancedPanel"') < html.index('id="audioFileInput"')
    assert 'id="audioCheckResult"' in html
    assert "handleAudioFile(picked)" in popup
    assert "/analyze-audio" in popup

    # Version bump, zero innerHTML outside comments.
    manifest = json.loads(_read("extension/manifest.json"))
    assert manifest["version"] == "1.4.0"
    for rel in ("extension/popup.js", "extension/content.js", "extension/background.js"):
        for line in _read(rel).splitlines():
            if "innerHTML" in line:
                stripped = line.strip()
                assert stripped.startswith("//") or stripped.startswith("*"), (rel, line)


# ---------------------------------------------------------------------------
# Unified pipeline: consensus guardrail, FF++ family, MediaPipe-first, labels
# ---------------------------------------------------------------------------

def test_ateeqq_hum_label_maps_to_human():
    import deepfake_service as svc

    # Ateeqq config labels its human class "hum" (not "human").
    assert svc._ai_generated_prob_from_labels([
        {"label": "ai", "score": 0.3}, {"label": "hum", "score": 0.7},
    ]) == pytest.approx(0.3)


def test_consensus_guardrail_and_verified_bar():
    import deepfake_service as svc

    # Two families agree -> DEEPFAKE.
    verdict, note = svc._ensemble_verdict_with_note(
        0.9, face_swap_fake=0.9, siglip2_fake=0.8, fft_score=0.1)
    assert verdict == "DEEPFAKE_DETECTED" and note is None
    # Strong visual + FFT corroboration -> DEEPFAKE.
    verdict, _ = svc._ensemble_verdict_with_note(
        0.9, face_swap_fake=0.9, siglip2_fake=None, fft_score=0.5)
    assert verdict == "DEEPFAKE_DETECTED"
    # High fused score, single family only -> capped, with explanation.
    verdict, note = svc._ensemble_verdict_with_note(
        0.9, face_swap_fake=0.95, siglip2_fake=0.2, fft_score=0.0)
    assert verdict == "SUSPICIOUS_MANIPULATION" and note
    # Verified accounts need BOTH stricter bars.
    verified = {"is_verified_account": True, "platform": "x"}
    verdict, _ = svc._ensemble_verdict_with_note(
        0.9, face_swap_fake=0.9, siglip2_fake=0.8, fft_score=0.1, page_metadata=verified)
    assert verdict == "DEEPFAKE_DETECTED"
    verdict, note = svc._ensemble_verdict_with_note(
        0.9, face_swap_fake=0.9, siglip2_fake=0.7, fft_score=0.5, page_metadata=verified)
    assert verdict == "SUSPICIOUS_MANIPULATION" and "Verified" in note
    # Score-only legacy behaviour is unchanged.
    assert svc._ensemble_verdict(0.9) == "DEEPFAKE_DETECTED"
    assert svc._ensemble_verdict(0.6) == "SUSPICIOUS_MANIPULATION"


def test_frames_verified_metadata_withholds_checkpoint(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    frames = [_jpeg_frame_b64(cv2, np) for _ in range(3)]
    siglip = {"real": 0.26, "deepfake": 0.74, "ai_generated": 0.0}
    _patch_frame_signals(monkeypatch, svc, vit=[0.95] * 3, siglip=[siglip] * 3, fft=0.9)
    monkeypatch.setattr(svc, "_new_frame_tracker", lambda: None)
    plain = svc.analyze_video_frames_base64(frames, [1.0, 2.0, 3.0], "canvas")
    assert plain["verdict"] == "DEEPFAKE_DETECTED"
    verified = svc.analyze_video_frames_base64(
        frames, [1.0, 2.0, 3.0], "canvas",
        page_metadata={"is_verified_account": True, "platform": "youtube"})
    assert verified["verdict"] == "SUSPICIOUS_MANIPULATION"
    assert verified.get("guardrail_note")
    assert svc.build_deepfake_trigger(verified, 0) is None


def test_ffpp_family_lifts_face_swap_when_sharp(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    frames = [_jpeg_frame_b64(cv2, np) for _ in range(3)]
    monkeypatch.setenv("DEEPFAKE_FFPP_ENABLED", "true")
    _patch_frame_signals(monkeypatch, svc, vit=[0.1] * 3, siglip=[None] * 3, fft=0.0)
    monkeypatch.setattr(svc, "_new_frame_tracker", lambda: None)
    monkeypatch.setattr(svc, "_detect_face_box", lambda frame: (10, 10, 150, 150))
    monkeypatch.setattr(svc, "_is_sharp_crop", lambda crop: True)
    monkeypatch.setattr(svc, "_ffpp_fake_probabilities", lambda crops: [0.95] * len(crops))
    result = svc.analyze_video_frames_base64(frames, [1.0, 2.0, 3.0], "canvas")
    assert result["ffpp_score"] == pytest.approx(0.95)
    # Wvolf 0.10 vs FF++ 0.95 is a strong contradiction: dual-track caps the
    # face-swap track at 0.45 and tags MODEL DISAGREEMENT.
    assert result["face_swap_score"] == pytest.approx(0.45)
    assert "MODEL DISAGREEMENT" in result["forensic_tags"]
    assert svc.FFPP_MODEL_ID in result["models_used"]
    assert result["sharp_face_frames"] == 3


def test_ffpp_sharp_gate_rejects_small_and_blurry():
    pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    frame = np.full((200, 200, 3), 128, dtype=np.uint8)
    assert svc._ffpp_face_crop(frame, (10, 10, 50, 50)) is None  # <100px box
    assert svc._ffpp_face_crop(frame, (10, 10, 150, 150)) is None  # blurry (flat)


def test_frames_mediapipe_tracker_preferred_over_haar(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    class FakeTracker:
        available = True

        def landmarks(self, frame, ts):
            pts = []
            for i in range(300):
                pts.append({"x": 0.1 + (i % 10) * 0.05, "y": 0.1 + (i % 7) * 0.07})
            return pts

        def close(self):
            pass

    _patch_frame_signals(monkeypatch, svc, vit=[0.2], siglip=[None], fft=0.1)
    monkeypatch.setattr(svc, "_new_frame_tracker", lambda: FakeTracker())
    monkeypatch.setattr(svc, "_detect_face_box",
                        lambda frame: (_ for _ in ()).throw(AssertionError("Haar ran despite landmarks")))
    frame = _jpeg_frame_b64(cv2, np)
    result = svc.analyze_video_frames_base64([frame], [0.0], "canvas")
    assert result["status"] == "COMPLETED" and result["face_detected"] is True


def test_model_failure_cooldown_allows_retry(monkeypatch):
    import time

    import deepfake_service as svc

    monkeypatch.setenv("DEEPFAKE_MODEL_FAILURE_COOLDOWN_SEC", "300")
    failed: dict[str, float] = {}
    svc._mark_model_failed(failed, "m")
    assert svc._model_in_failure_cooldown(failed, "m") is True
    failed["m"] = time.monotonic() - 100_000
    assert svc._model_in_failure_cooldown(failed, "m") is False
    assert "m" not in failed


def test_extract_panels_splits_collage():
    pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    frame[20:280, 20:180] = 255
    frame[20:280, 220:380] = 200
    panels = svc.extract_panels(frame)
    assert len(panels) >= 2


def test_analyze_deepfake_endpoint_passes_page_metadata(monkeypatch):
    import main
    from fastapi.testclient import TestClient

    monkeypatch.setenv("ANALYZE_RATE_LIMIT_PER_MIN", "0")
    seen: dict = {}

    def fake_frames(frames, timestamps, source=None, page_metadata=None):
        seen["page_metadata"] = page_metadata
        return {"status": "COMPLETED", "verdict": "AUTHENTIC", "deepfake_score": 0.1}

    monkeypatch.setattr(main, "analyze_video_frames_base64", fake_frames)
    client = TestClient(main.app)
    tiny = base64.b64encode(b"\xff\xd8\xff\xe0tiny-jpeg").decode("ascii")
    resp = client.post("/analyze-deepfake", json={
        "url": VIDEO_URL, "video_frames": [tiny],
        "page_metadata": {"is_verified_account": True, "platform": "x", "author_name": "Some Author"},
    })
    assert resp.status_code == 200
    assert seen["page_metadata"] == {"is_verified_account": True, "platform": "x", "author_name": "Some Author"}


def test_extension_deepfake_contract_v14():
    popup = _read("extension/popup.js")
    content = _read("extension/content.js")
    background = _read("extension/background.js")

    # Background-owned deepfake scan survives popup close.
    assert "DOOMFILTER_DEEPFAKE_SCAN" in background
    assert "DOOMFILTER_GET_DEEPFAKE_STATE" in background
    assert "DOOMFILTER_CANCEL_DEEPFAKE" in background
    assert '"/analyze-deepfake"' in background
    assert "requestDeepfakeViaBackground" in popup
    assert "restoreDeepfakeState" in popup

    # Capture contract: 4 frames, 4 s race, page metadata, explicit no-frames.
    assert "count: 4" in popup and "}, 4000);" in popup
    assert "capture_error" in popup and "page_metadata" in popup
    assert "extractPageAuthenticityMetadata" in content
    assert "480000" in content
    assert "luminance / samples < 2" in content
    # X/IG SPA identity.
    assert 'return "ig:"' in content
    assert "status(?:es)?" in content
    # Tainted-canvas screenshot fallback gets its own 6 s budget.
    assert "}, 6000);" in popup


# ---------------------------------------------------------------------------
# PR #3 integration: pinned revisions, RAIW third family (fail-soft)
# ---------------------------------------------------------------------------

def test_model_revisions_cover_all_local_models():
    import deepfake_service as svc

    for model_id in (
        svc.DEFAULT_VIT_MODEL,
        svc.DEFAULT_VIT_FALLBACK_MODEL,
        svc.DEFAULT_SECONDARY_MODEL,
        svc.DEFAULT_AI_IMAGE_MODEL,
        svc.DEFAULT_AUDIO_MODEL,
        svc.FFPP_MODEL_ID,
    ):
        revision = svc.model_revision(model_id)
        assert revision and len(revision) == 40, model_id
        assert all(c in "0123456789abcdef" for c in revision), model_id
    assert svc.model_revision("custom/local-model") is None
    assert svc.model_revision(None) is None


def test_raiw_third_family_consensus_rules():
    import deepfake_service as svc

    # RAIW corroborates a single other family -> DEEPFAKE.
    verdict, _ = svc._ensemble_verdict_with_note(
        0.85, face_swap_fake=0.75, siglip2_fake=None, fft_score=0.0, raiw_high=True)
    assert verdict == "DEEPFAKE_DETECTED"
    # RAIW alone never convicts.
    verdict, note = svc._ensemble_verdict_with_note(
        0.85, face_swap_fake=None, siglip2_fake=None, fft_score=None, raiw_high=True)
    assert verdict == "SUSPICIOUS_MANIPULATION" and note
    # RAIW cannot satisfy the verified-account bar.
    verdict, _ = svc._ensemble_verdict_with_note(
        0.9, face_swap_fake=0.9, siglip2_fake=0.7, fft_score=0.5,
        page_metadata={"is_verified_account": True}, raiw_high=True)
    assert verdict == "SUSPICIOUS_MANIPULATION"


def test_raiw_frames_reporting_without_conviction(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    frames = [_jpeg_frame_b64(cv2, np) for _ in range(3)]
    _patch_frame_signals(monkeypatch, svc, vit=[0.2] * 3, siglip=[None] * 3, fft=0.1)
    monkeypatch.setattr(svc, "_raiw_classify_frames", lambda fs: [
        {"label": "synthetic", "synthetic_detected": True, "synthetic_probability": 0.9}
    ] * len(fs))
    result = svc.analyze_video_frames_base64(frames, [0.0, 0.8, 1.6], "canvas")
    # RAIW >=0.85 with >=2 hits is corroborated AI-generation on the AI
    # track (dual-track rules), so it convicts as AI-GENERATED.
    assert result["verdict"] == "DEEPFAKE_DETECTED"
    assert result["plain_verdict"] == "AI-GENERATED CONTENT"
    assert result["raiw_score"] == pytest.approx(0.9)
    assert result["raiw_hits"] == 3
    assert result["ai_generated_score"] == pytest.approx(0.9)
    assert svc.RAIW_SOURCE_MODEL_ID in result["models_used"]


def test_raiw_disabled_sentinel_and_missing_package_fail_soft(monkeypatch):
    import sys

    import deepfake_service as svc

    frame = object()
    monkeypatch.setattr(svc, "_RAIW_FAILED_AT", None)
    monkeypatch.setenv("RAIW_SOURCE_CLASSIFY_WEIGHTS", "off")
    assert svc._raiw_enabled() is False
    assert svc._raiw_classify_frames([frame]) == [None]
    monkeypatch.delenv("RAIW_SOURCE_CLASSIFY_WEIGHTS")
    monkeypatch.setitem(sys.modules, "raiw_source_classify", None)
    assert svc._raiw_enabled() is True
    assert svc._raiw_classify_frames([frame]) == [None]
    # Failure is recorded for cooldown, not fatal.
    assert svc._RAIW_FAILED_AT is not None
