"""ROI crop/range, provenance, forensic tags, Path A/B parity, prompt regressions."""

from __future__ import annotations

import base64
import sys
import time

import pytest


def _jpeg_b64(cv2, np, value: int = 128, size: int = 200) -> str:
    frame = np.full((size, size, 3), value, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", frame)
    assert ok
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _patch_signals(monkeypatch, svc, *, vit, siglip, fft=0.0, v2=None, gend=None):
    monkeypatch.setattr(svc, "_detect_face_box", lambda frame: (10, 10, 50, 50))
    monkeypatch.setattr(svc, "_new_frame_tracker", lambda: None)
    monkeypatch.setattr(svc, "_raiw_classify_frames", lambda frames: [None] * len(frames))
    monkeypatch.setattr(svc, "_v2_face_fake_probabilities", lambda crops: list(v2) if v2 is not None else [None] * len(crops))
    monkeypatch.setattr(svc, "_gend_fake_probabilities", lambda crops: list(gend) if gend is not None else [None] * len(crops))
    monkeypatch.setattr(svc, "_vit_fake_probabilities", lambda crops: list(vit))
    monkeypatch.setattr(svc, "_secondary_siglip2_probabilities", lambda crops: list(siglip))
    monkeypatch.setattr(svc, "compute_fft_artifact_score", lambda gray: fft)
    monkeypatch.setattr(svc, "_ffpp_fake_probabilities", lambda crops: [None] * len(crops))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)


# ---------------------------------------------------------------------------
# API schema validation (crop_box / time range)
# ---------------------------------------------------------------------------

def test_crop_box_accepts_valid_and_clamped_boundary():
    from main import AnalyzeDeepfakeRequest

    ok = AnalyzeDeepfakeRequest(
        url="https://x.com/home",
        crop_box={"x": 0.5, "y": 0.0, "w": 0.5001, "h": 1.0},
    )
    assert ok.crop_box["w"] == pytest.approx(0.5001)
    full = AnalyzeDeepfakeRequest(
        url="https://x.com/home", crop_box={"x": 0, "y": 0, "w": 1, "h": 1}
    )
    assert full.crop_box == {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}
    assert full.include_audio_lipsync is False


@pytest.mark.parametrize(
    "box",
    [
        {"x": 0.0, "y": 0.0, "w": 0.01, "h": 1.0},
        {"x": 0.5, "y": 0.0, "w": 0.6, "h": 1.0},
        {"x": -0.1, "y": 0.0, "w": 0.5, "h": 0.5},
        {"x": 0.0, "y": 0.0, "w": 0.5},
        {"x": 0.0, "y": 0.0, "w": 0.5, "h": 1.5},
    ],
)
def test_crop_box_rejects_invalid(box):
    from main import AnalyzeDeepfakeRequest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        AnalyzeDeepfakeRequest(url="https://x.com/home", crop_box=box)


@pytest.mark.parametrize(
    "start,end",
    [(10.0, 10.0), (20.0, 10.0), (0.0, 121.0)],
)
def test_time_range_rejects_invalid(start, end):
    from main import AnalyzeDeepfakeRequest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        AnalyzeDeepfakeRequest(url="https://x.com/home", start_sec=start, end_sec=end)


def test_time_range_accepts_valid():
    from main import AnalyzeDeepfakeRequest

    req = AnalyzeDeepfakeRequest(url="https://x.com/home", start_sec=5, end_sec=17)
    assert req.start_sec == 5 and req.end_sec == 17


# ---------------------------------------------------------------------------
# _apply_crop_box geometry
# ---------------------------------------------------------------------------

def test_apply_crop_box_pixels_and_noop():
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    frame = np.full((100, 200, 3), 128, dtype=np.uint8)
    cropped = svc._apply_crop_box(frame, {"x": 0.25, "y": 0.5, "w": 0.5, "h": 0.5})
    assert cropped.shape == (50, 100, 3)
    assert svc._apply_crop_box(frame, {"x": 0, "y": 0, "w": 1, "h": 1}).shape == (100, 200, 3)
    assert svc._apply_crop_box(frame, None).shape == (100, 200, 3)
    assert svc._apply_crop_box(frame, {"bad": True}).shape == (100, 200, 3)


def test_path_a_crop_applies_before_face_detection(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    seen_shapes: list[tuple] = []

    def recording_detect(frame):
        seen_shapes.append(tuple(frame.shape))
        return (10, 10, 50, 50)

    _patch_signals(monkeypatch, svc, vit=[0.1], siglip=[{"real": 0.9, "deepfake": 0.05, "ai_generated": 0.05}])
    monkeypatch.setattr(svc, "_detect_face_box", recording_detect)
    frames = [_jpeg_b64(cv2, np)]
    result = svc.analyze_video_frames_base64(
        frames, [0.0], "canvas", crop_box={"x": 0, "y": 0, "w": 0.5, "h": 0.5}
    )
    assert seen_shapes and seen_shapes[0] == (100, 100, 3)
    assert result["roi_applied"] is True
    assert "ROI SCOPED" in result["forensic_tags"]


# ---------------------------------------------------------------------------
# MediaPipe tracker ensure (no silent Haar downgrade when ensure succeeds)
# ---------------------------------------------------------------------------

def test_new_frame_tracker_ensures_landmarker(monkeypatch):
    import deepfake_service as svc

    calls = {"ensure": 0}

    class FakeTracker:
        available = True

        def close(self):
            pass

    monkeypatch.setattr(svc, "_module_available", lambda name: True)
    monkeypatch.setattr(svc, "_local_landmarker_model_path", lambda: None)
    monkeypatch.setattr(svc, "_ensure_landmarker_model", lambda: calls.__setitem__("ensure", calls["ensure"] + 1) or object())
    monkeypatch.setattr(svc, "_LipLandmarkTracker", FakeTracker)
    monkeypatch.setattr(svc, "_LANDMARKER_ENSURE_FAILED_AT", None)
    tracker = svc._new_frame_tracker()
    assert isinstance(tracker, FakeTracker)
    assert calls["ensure"] == 1


def test_new_frame_tracker_ensure_failure_cooldown(monkeypatch):
    import deepfake_service as svc

    monkeypatch.setenv("DEEPFAKE_MODEL_FAILURE_COOLDOWN_SEC", "300")
    calls = {"ensure": 0}

    def fake_ensure():
        calls["ensure"] += 1
        return None

    monkeypatch.setattr(svc, "_module_available", lambda name: True)
    monkeypatch.setattr(svc, "_local_landmarker_model_path", lambda: None)
    monkeypatch.setattr(svc, "_ensure_landmarker_model", fake_ensure)
    monkeypatch.setattr(svc, "_LANDMARKER_ENSURE_FAILED_AT", None)
    assert svc._new_frame_tracker() is None
    assert svc._new_frame_tracker() is None
    assert calls["ensure"] == 1


# ---------------------------------------------------------------------------
# Path B parity + explicit windows
# ---------------------------------------------------------------------------

def test_path_b_fuses_siglip2_with_consensus(monkeypatch):
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    frame = np.full((120, 160, 3), 128, dtype=np.uint8)

    class FakeTracker:
        available = False

        def landmarks(self, frame, ts):
            return None

        def close(self):
            pass

    monkeypatch.setattr(svc, "_LipLandmarkTracker", FakeTracker)
    monkeypatch.setattr(svc, "_download_clip", lambda *a, **k: (__import__("pathlib").Path("clip.mp4"), 0.0))
    monkeypatch.setattr(svc, "_extract_frames", lambda *a, **k: [(0.0, frame), (1.0, frame)])
    monkeypatch.setattr(svc, "_detect_face_box", lambda f: (10, 10, 40, 40))
    monkeypatch.setattr(svc, "compute_fft_artifact_score", lambda gray: 0.9)
    monkeypatch.setattr(svc, "_vit_fake_probabilities", lambda crops: [0.9] * len(crops))
    monkeypatch.setattr(
        svc,
        "_secondary_siglip2_probabilities",
        lambda crops: [{"real": 0.05, "deepfake": 0.9, "ai_generated": 0.05}] * len(crops),
    )
    monkeypatch.setattr(svc, "_ffpp_fake_probabilities", lambda crops: [None] * len(crops))
    monkeypatch.setattr(svc, "_is_sharp_crop", lambda crop: False)
    monkeypatch.setattr(svc, "_raiw_classify_frames", lambda frames: [None] * len(frames))

    result = svc._analyze_windows(
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        [[5.0, 9.0]],
        crop_box={"x": 0, "y": 0, "w": 0.5, "h": 1.0},
    )
    assert result["verdict"] == "DEEPFAKE_DETECTED"
    assert result["roi_applied"] is True
    assert "FACE SWAP" in result["forensic_tags"]


def test_explicit_windows_bypass_full_scan_choice(monkeypatch):
    import deepfake_service as svc

    captured: dict = {}

    def fake_windows(url, windows, resolved_info=None, page_metadata=None, crop_box=None, step_callback=None):
        captured["windows"] = windows
        captured["crop_box"] = crop_box
        return {"status": "COMPLETED", "verdict": "AUTHENTIC"}

    monkeypatch.setattr(svc, "_resolve_video_info", lambda url: {})
    monkeypatch.setattr(svc, "_duration_from_info", lambda info: 100.0)
    monkeypatch.setattr(svc, "_analyze_windows", fake_windows)
    box = {"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5}
    svc.analyze_video_full("https://x.com/a/status/1", windows=[[10.0, 20.0]], crop_box=box)
    assert captured["windows"] == [[10.0, 20.0]]
    assert captured["crop_box"] == box


# ---------------------------------------------------------------------------
# Targeted audio/lip-sync boost: bounded, fail-soft, corroborating
# ---------------------------------------------------------------------------

def test_run_bounded_subprocess_kills_on_timeout():
    import deepfake_service as svc

    started = time.monotonic()
    ok = svc._run_bounded_subprocess(
        [sys.executable, "-c", "import time; time.sleep(30)"], timeout_sec=0.3
    )
    assert ok is False
    assert time.monotonic() - started < 5.0


def test_targeted_boost_timeout_discarded(monkeypatch):
    import deepfake_service as svc

    def slow(*a, **k):
        time.sleep(0.5)
        return {"audio_clone_score": 0.99}

    monkeypatch.setattr(svc, "_targeted_audio_lipsync_boost", slow)
    assert svc._run_targeted_boost_bounded("https://x.com/a/status/1", 0.0, 5.0, None, budget_sec=0.05) is None


def test_targeted_boost_failure_is_fail_soft(monkeypatch):
    import deepfake_service as svc

    def boom(*a, **k):
        raise RuntimeError("403 login wall")

    monkeypatch.setattr(svc, "_targeted_audio_lipsync_boost", boom)
    assert svc._run_targeted_boost_bounded("https://x.com/a/status/1", 0.0, 5.0, None, budget_sec=2.0) is None


def test_path_a_voice_clone_boost_corroborates(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    _patch_signals(
        monkeypatch, svc, vit=[0.1, 0.1],
        siglip=[{"real": 0.9, "deepfake": 0.05, "ai_generated": 0.05}] * 2,
    )
    monkeypatch.setattr(
        svc,
        "_run_targeted_boost_bounded",
        lambda *a, **k: {
            "audio_clone_score": 0.93,
            "lip_corr": None,
            "lip_status": "UNKNOWN",
            "lip_lag_ms": None,
        },
    )
    frames = [_jpeg_b64(cv2, np)] * 2
    result = svc.analyze_video_frames_base64(
        frames, [10.0, 11.0], "canvas",
        start_sec=10.0, end_sec=14.0, include_audio_lipsync=True,
        url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    )
    assert result["verdict"] == "VOICE_CLONE_DETECTED"
    assert result["audio_clone_score"] == pytest.approx(0.93)
    assert "VOICE CLONE" in result["forensic_tags"]
    assert result["selected_window_sec"] == [10.0, 14.0]


def test_path_a_boost_failure_returns_visual_result(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    _patch_signals(
        monkeypatch, svc, vit=[0.1, 0.1],
        siglip=[{"real": 0.9, "deepfake": 0.05, "ai_generated": 0.05}] * 2,
    )
    monkeypatch.setattr(svc, "_run_targeted_boost_bounded", lambda *a, **k: None)
    frames = [_jpeg_b64(cv2, np)] * 2
    result = svc.analyze_video_frames_base64(
        frames, [10.0, 11.0], "canvas",
        start_sec=10.0, end_sec=14.0, include_audio_lipsync=True,
        url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    )
    assert result["verdict"] == "AUTHENTIC"
    assert result.get("audio_clone_score") is None


# ---------------------------------------------------------------------------
# Provenance precision (generative vs camera C2PA)
# ---------------------------------------------------------------------------

def test_provenance_generative_markers():
    import deepfake_service as svc

    for marker in (b"c2pa.actions trainedAlgorithmicMedia", b"OpenAI DALL-E", b"Seedance SynthID", b"Midjourney"):
        found = svc.inspect_media_provenance(b"\xff\xd8" + marker + b"\xff\xd9")
        assert found["generative_found"] is True, marker
        assert found["found"] is True


def test_provenance_camera_google_exif_not_generative():
    import deepfake_service as svc

    camera = svc.inspect_media_provenance(
        b"\xff\xd8Exif\x00\x00Make\x00Google Pixel\x00Model\x00c2pa digitalCapture\xff\xd9"
    )
    assert camera["generative_found"] is False
    assert camera["c2pa_present"] is True
    clean = svc.inspect_media_provenance(b"\xff\xd8plain-bytes\xff\xd9")
    assert clean["found"] is False and clean["c2pa_present"] is False


def test_provenance_tags_camera_vs_generative():
    import deepfake_service as svc

    camera_prov = svc.inspect_media_provenance(b"c2pa digitalCapture Make Google")
    analysis = svc._base_analysis("COMPLETED", "AUTHENTIC", (0.0, 0.0), provenance=camera_prov)
    assert "AI METADATA / C2PA" not in analysis["forensic_tags"]
    assert "C2PA PRESENT" in analysis["forensic_tags"]

    gen_prov = svc.inspect_media_provenance(b"c2pa trainedAlgorithmicMedia OpenAI")
    analysis2 = svc._base_analysis("COMPLETED", "AUTHENTIC", (0.0, 0.0), provenance=gen_prov)
    assert "AI METADATA / C2PA" in analysis2["forensic_tags"]


def test_image_bytes_generative_metadata_boosts_and_tags(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    frame = np.full((40, 40, 3), 128, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", frame)
    assert ok
    tagged = encoded.tobytes() + b"tEXtOpenAI generated"
    monkeypatch.setattr(
        svc,
        "score_image_ensemble",
        lambda arr: {
            "deepfake_score": 0.1, "verdict": "AUTHENTIC",
            "ai_generated_score": 0.1, "face_swap_score": 0.1,
            "visual_vit_prob": 0.1, "fft_artifact_score": 0.1,
            "face_detected": True, "models_used": [],
        },
    )
    result = svc.analyze_image_bytes(tagged)
    assert result["provenance"]["generative_found"] is True
    assert "AI METADATA / C2PA" in result["forensic_tags"]
    assert result["ai_generated_score"] >= 0.80


# ---------------------------------------------------------------------------
# Tags / plain verdicts
# ---------------------------------------------------------------------------

def test_disclosure_and_guardrail_and_verified_tags():
    import deepfake_service as svc

    analysis = svc._base_analysis(
        "COMPLETED", "SUSPICIOUS_MANIPULATION", (0.0, 4.0),
        score=0.9, face_swap=0.95,
        platform_ai_disclosure={"detected": True, "label": "AI info"},
    )
    analysis["guardrail_note"] = "without consensus"
    analysis["verified_account"] = True
    svc.build_forensic_tags_and_summary(analysis)
    assert "PLATFORM AI LABEL" in analysis["forensic_tags"]
    assert "CONSENSUS CAPPED" in analysis["forensic_tags"]
    assert "VERIFIED ACCOUNT" in analysis["forensic_tags"]
    assert "FACE SWAP" in analysis["forensic_tags"]


@pytest.mark.parametrize(
    "verdict,expected",
    [
        ("DEEPFAKE_DETECTED", "FAKE \u2014 DEEPFAKE DETECTED"),
        ("VOICE_CLONE_DETECTED", "FAKE \u2014 VOICE CLONE DETECTED"),
        ("AI_GENERATED", "AI-GENERATED CONTENT"),
        ("SUSPICIOUS_MANIPULATION", "SUSPICIOUS \u2014 NEEDS REVIEW"),
        ("AUTHENTIC", "AUTHENTIC \u2014 LIKELY REAL"),
        ("NO_FACE_DETECTED", "NO FACE DETECTED"),
    ],
)
def test_plain_verdict_mapping(verdict, expected):
    import deepfake_service as svc

    analysis = svc.build_forensic_tags_and_summary(
        {"status": "COMPLETED", "verdict": verdict, "deepfake_score": 0.5}
    )
    assert analysis["plain_verdict"] == expected
    assert analysis["plain_reason"]


def test_audio_result_carries_tags():
    import deepfake_service as svc

    analysis = svc._attach_forensic_summary({
        "status": "COMPLETED", "verdict": "VOICE_CLONE_DETECTED",
        "fake_probability": 0.91, "audio_clone_score": 0.91,
    })
    assert "VOICE CLONE" in analysis["forensic_tags"]


# ---------------------------------------------------------------------------
# Feed URL relaxation at the API layer
# ---------------------------------------------------------------------------

def test_feed_url_accepted_with_frames_and_rejected_without(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc
    import main as api_main
    from fastapi.testclient import TestClient

    captured: dict = {}

    def fake_frames(frames, timestamps=None, source=None, **kwargs):
        captured.update(kwargs)
        return svc._base_analysis("COMPLETED", "AUTHENTIC", (0.0, 0.0), score=0.1)

    monkeypatch.setattr(api_main, "analyze_video_frames_base64", fake_frames)
    client = TestClient(api_main.app)
    frame = _jpeg_b64(cv2, np)
    box = {"x": 0.1, "y": 0.1, "w": 0.6, "h": 0.7}
    resp = client.post(
        "/analyze-deepfake",
        json={
            "url": "https://x.com/home",
            "video_frames": [frame],
            "crop_box": box,
            "start_sec": 10,
            "end_sec": 14,
        },
    )
    assert resp.status_code == 200, resp.text
    assert captured["crop_box"] == box
    assert captured["start_sec"] == 10 and captured["end_sec"] == 14
    assert captured.get("include_audio_lipsync") in (None, False)

    resp_feed = client.post(
        "/analyze-deepfake", json={"url": "https://www.instagram.com/reels/"}
    )
    assert resp_feed.status_code == 400

    resp_bad = client.post(
        "/analyze-deepfake",
        json={"url": "https://example.com/page", "video_frames": [frame]},
    )
    assert resp_bad.status_code == 400


def test_deepfake_endpoint_rejects_bad_crop_with_422():
    import main as api_main
    from fastapi.testclient import TestClient

    client = TestClient(api_main.app)
    resp = client.post(
        "/analyze-deepfake",
        json={
            "url": "https://x.com/home",
            "video_frames": ["x"],
            "crop_box": {"x": 0.5, "y": 0.0, "w": 0.6, "h": 0.5},
        },
    )
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Prompt regressions
# ---------------------------------------------------------------------------

def test_prompt_upgrades_present_and_schema_intact():
    import factcheck_service as fc

    verdict = fc.VERDICT_SYSTEM
    assert "Tier 1 DIRECT" in verdict
    assert "Tier 2 INDIRECT" in verdict
    assert "Tier 3 ABSENT" in verdict
    assert "0.40-0.69" in verdict
    assert "at most 35 words" in verdict
    assert "22 words" not in verdict
    assert "NEVER output Arabic or Urdu" in verdict
    assert '"evidence_sufficient"' in verdict and '"source_indexes"' in verdict

    claim = fc.CLAIM_EXTRACTION_SYSTEM
    assert "unanchorable" in claim
    assert 'Do NOT append generic boilerplate such as "fake" or "debunked"' in claim
    assert "NEVER output Arabic or Urdu" in claim
    for key in ("counterevidence_query_en", "primary_query_en", "specific_detail", "importance"):
        assert key in claim


# ---------------------------------------------------------------------------
# Dual-track fusion (Obama scenario, false-positive guard, single model, AI)
# ---------------------------------------------------------------------------

def test_dual_track_obama_verified_channel_convicts():
    import deepfake_service as svc

    dual = svc.fuse_dual_track_scores(
        0.999, 0.941, 0.0, 0.026, 0, 0.0, is_verified=True
    )
    assert dual["score"] >= 0.94
    assert dual["verdict"] == "DEEPFAKE_DETECTED"
    assert dual["face_swap_track"] == pytest.approx(0.97)


def test_dual_track_obama_path_a_integration(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    _patch_signals(
        monkeypatch, svc, vit=[0.999] * 3,
        siglip=[{"real": 1.0, "deepfake": 0.0, "ai_generated": 0.0}] * 3, fft=0.0,
        v2=[0.90] * 3,
    )
    monkeypatch.setattr(svc, "_detect_face_box", lambda frame: (10, 10, 150, 150))
    monkeypatch.setattr(svc, "_is_sharp_crop", lambda crop: True)
    monkeypatch.setattr(svc, "_ffpp_fake_probabilities", lambda crops: [0.941] * len(crops))
    monkeypatch.setattr(
        svc, "_raiw_classify_frames",
        lambda frames: [{"label": "real", "synthetic_detected": False, "synthetic_probability": 0.026}] * len(frames),
    )
    frames = [_jpeg_b64(cv2, np)] * 3
    result = svc.analyze_video_frames_base64(
        frames, [1.0, 2.0, 3.0], "canvas",
        page_metadata={"is_verified_account": True, "platform": "youtube"},
    )
    assert result["deepfake_score"] >= 0.94
    assert result["verdict"] == "DEEPFAKE_DETECTED"
    assert result["plain_verdict"] == "FAKE \u2014 DEEPFAKE DETECTED"
    assert "FACE SWAP" in result["forensic_tags"]
    trace_models = {entry["model"] for entry in result["model_trace"]}
    assert {"Wvolf ViT", "FF++ EfficientNet", "SigLIP2", "RAIW", "OpenCV FFT", "Deep-Fake-Detector-v2"} <= trace_models
    v2_entry = next(e for e in result["model_trace"] if e["model"] == "Deep-Fake-Detector-v2")
    assert v2_entry["status"] == "ran" and v2_entry["score"] == pytest.approx(0.90)
    assert result["face_detector_used"]


def test_dual_track_disagreement_real_anchor_stays_authentic():
    import deepfake_service as svc

    dual = svc.fuse_dual_track_scores(0.999, 0.18, 0.0, 0.006, 0, 0.0)
    assert dual["score"] < 0.50
    assert dual["verdict"] == "AUTHENTIC"
    assert "MODEL DISAGREEMENT" in dual["tags"]


def test_dual_track_single_wvolf_signal_never_authentic():
    import deepfake_service as svc

    dual = svc.fuse_dual_track_scores(0.99, None, 0.0, None, 0, 0.0)
    assert dual["verdict"] == "SUSPICIOUS_MANIPULATION"
    assert "SINGLE MODEL SIGNAL" in dual["tags"]
    assert dual["score"] == pytest.approx(0.99)


def test_dual_track_ai_generated_convicts_on_ai_track():
    import deepfake_service as svc

    dual = svc.fuse_dual_track_scores(0.10, 0.12, 0.92, 0.88, 3, 0.0)
    assert dual["score"] >= 0.90
    assert dual["verdict"] == "DEEPFAKE_DETECTED"
    assert dual["plain_verdict"] == "AI-GENERATED CONTENT"


def test_strict_core_model_failure_surfaces_error(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    monkeypatch.delenv("DEEPFAKE_STRICT", raising=False)

    def boom(crops):
        raise RuntimeError("weights missing")

    _patch_signals(monkeypatch, svc, vit=[], siglip=[], fft=0.0)
    monkeypatch.setattr(svc, "_detect_face_box", lambda frame: (10, 10, 150, 150))
    monkeypatch.setattr(svc, "_is_sharp_crop", lambda crop: True)
    monkeypatch.setattr(svc, "_vit_fake_probabilities", boom)
    monkeypatch.setattr(svc, "_secondary_siglip2_probabilities", boom)
    monkeypatch.setattr(svc, "_ffpp_fake_probabilities", boom)
    monkeypatch.setattr(svc, "_gend_fake_probabilities", boom)
    frames = [_jpeg_b64(cv2, np)] * 2
    result = svc.analyze_video_frames_base64(frames, [0.0, 1.0], "canvas")
    assert result["status"] == "FAILED"
    assert result["verdict"] == "ERROR"
    assert result["plain_verdict"] == "SCAN ERROR \u2014 CORE MODELS FAILED"
    assert "Core visual detectors failed" in result["plain_reason"]
    error_models = {e["model"] for e in result["model_trace"] if e["status"] == "error"}
    assert {"Wvolf ViT", "FF++ EfficientNet", "SigLIP2"} <= error_models


def test_deepfake_stream_ndjson_steps_then_result(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import json as json_mod

    import deepfake_service as svc
    import main as api_main
    from fastapi.testclient import TestClient

    _patch_signals(
        monkeypatch, svc, vit=[0.9, 0.9],
        siglip=[{"real": 0.95, "deepfake": 0.05, "ai_generated": 0.0}] * 2, fft=0.1,
    )
    import factcheck_service as fc

    monkeypatch.setattr(
        fc, "verify_clip_authenticity_context",
        lambda **kw: {
            "status": "completed", "verdict": "UNVERIFIED_OR_NEUTRAL",
            "credibility_risk": 0.5, "summary": "Inconclusive.", "spoken_excerpt": "",
            "sources": [], "latency_ms": 7,
        },
    )
    client = TestClient(api_main.app)
    frame = _jpeg_b64(cv2, np)
    events = []
    with client.stream(
        "POST", "/analyze-deepfake/stream",
        json={"url": "https://x.com/home", "video_frames": [frame, frame],
              "frame_timestamps_sec": [1.0, 2.0], "capture_source": "canvas",
              "video_title": "A sufficiently long spoken title",
              "transcript_segments": [{"start": 0.0, "end": 2.0, "text": "hello world spoken words here"}],
              "transcript_source": "browser_text_tracks"},
    ) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.strip():
                events.append(json_mod.loads(line))
    step_ids = [e.get("step_id") for e in events if e.get("type") == "step"]
    assert {"decode", "faces", "wvolf", "siglip", "transcript", "factcheck"} <= set(step_ids)
    assert step_ids.index("transcript") < len(step_ids) - 1
    assert step_ids.index("factcheck") < len(step_ids)
    assert events[-1]["type"] == "result"
    payload = events[-1]["payload"]
    analysis = payload["deepfake_analysis"]
    assert analysis["model_trace"]
    assert analysis.get("semantic_check", {}).get("verdict") == "UNVERIFIED_OR_NEUTRAL"
    assert payload["url"] == "https://x.com/home"


def test_jaishankar_real_clip_telemetry_not_deepfake_unit():
    import deepfake_service as svc

    # Exact 1:28 PM live telemetry: 2/5 faces, Wvolf 1.00, FF++ 0.76 (2 sharp),
    # SigLIP2 0, RAIW 0.02, FFT 0, verified channel. MUST NOT convict.
    dual = svc.fuse_dual_track_scores(
        1.0, 0.76, 0.0, 0.02, 0, 0.0,
        is_verified=True, v2_prob=0.15,
        faces_detected=2, frames_analyzed=5, sharp_ffpp=2,
    )
    assert dual["verdict"] != "DEEPFAKE_DETECTED"
    assert dual["verdict"] in {"AUTHENTIC", "SUSPICIOUS_MANIPULATION"}


def test_jaishankar_real_clip_telemetry_not_deepfake_path_a(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    _patch_signals(
        monkeypatch, svc, vit=[1.0, 1.0],
        siglip=[{"real": 1.0, "deepfake": 0.0, "ai_generated": 0.0}] * 2, fft=0.0,
        v2=[0.15, 0.15],
    )
    calls = {"n": 0}

    def detect_two_of_five(frame):
        calls["n"] += 1
        return (10, 10, 150, 150) if calls["n"] <= 2 else None

    monkeypatch.setattr(svc, "_detect_face_box", detect_two_of_five)
    monkeypatch.setattr(svc, "_is_sharp_crop", lambda crop: True)
    monkeypatch.setattr(svc, "_ffpp_fake_probabilities", lambda crops: [0.76] * len(crops))
    monkeypatch.setattr(
        svc, "_raiw_classify_frames",
        lambda frames: [{"label": "real", "synthetic_detected": False, "synthetic_probability": 0.02}] * len(frames),
    )
    frames = [_jpeg_b64(cv2, np)] * 5
    result = svc.analyze_video_frames_base64(
        frames, [0.0, 1.0, 2.0, 3.0, 4.0], "canvas",
        page_metadata={"is_verified_account": True, "platform": "youtube"},
    )
    assert result["verdict"] != "DEEPFAKE_DETECTED"
    assert result["plain_verdict"] != "FAKE \u2014 DEEPFAKE DETECTED"


def test_obama_deepfake_telemetry_convicts_unit():
    import deepfake_service as svc

    dual = svc.fuse_dual_track_scores(
        0.999, 0.941, 0.0, 0.026, 0, 0.0,
        is_verified=True, v2_prob=0.90,
        faces_detected=6, frames_analyzed=6, sharp_ffpp=6,
    )
    assert dual["score"] >= 0.94
    assert dual["verdict"] == "DEEPFAKE_DETECTED"


def test_v2_tiebreaker_blocks_isolated_wvolf_spike():
    import deepfake_service as svc

    # Wvolf alone screams fake; the v2 voter (corrected) says real. The
    # median-of-voters + disagreement cap must not convict.
    dual = svc.fuse_dual_track_scores(1.0, None, 0.0, 0.02, 0, 0.0, v2_prob=0.10)
    assert dual["verdict"] == "AUTHENTIC"
    assert "MODEL DISAGREEMENT" in dual["tags"]


def test_low_face_coverage_caps_deepfake_verdict():
    import deepfake_service as svc

    dual = svc.fuse_dual_track_scores(
        0.99, 0.95, 0.92, 0.88, 3, 0.0,
        v2_prob=0.95, faces_detected=2, frames_analyzed=6, sharp_ffpp=2,
    )
    assert dual["verdict"] == "SUSPICIOUS_MANIPULATION"
    assert "LOW FACE COVERAGE (2/6)" in dual["tags"]


def test_gend_jaishankar_telemetry_not_deepfake_unit():
    import deepfake_service as svc

    # GenD (primary) says real (0.30) while demoted Wvolf screams 1.00 —
    # GenD wins; Wvolf alone can never override it.
    dual = svc.fuse_dual_track_scores(
        1.0, None, 0.0, 0.02, 0, 0.0,
        is_verified=True, v2_prob=0.10, gend_prob=0.30,
        faces_detected=2, frames_analyzed=5, sharp_ffpp=0,
    )
    assert dual["verdict"] == "AUTHENTIC"
    assert dual["face_swap_track"] == pytest.approx(0.30)
    assert "MODEL DISAGREEMENT" in dual["tags"]


def test_gend_jaishankar_telemetry_not_deepfake_path_a(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    _patch_signals(
        monkeypatch, svc, vit=[1.0, 1.0],
        siglip=[{"real": 1.0, "deepfake": 0.0, "ai_generated": 0.0}] * 2, fft=0.0,
        v2=[0.10, 0.10], gend=[0.30, 0.30],
    )
    calls = {"n": 0}

    def detect_two_of_five(frame):
        calls["n"] += 1
        return (10, 10, 150, 150) if calls["n"] <= 2 else None

    monkeypatch.setattr(svc, "_detect_face_box", detect_two_of_five)
    frames = [_jpeg_b64(cv2, np)] * 5
    result = svc.analyze_video_frames_base64(
        frames, [0.0, 1.0, 2.0, 3.0, 4.0], "canvas",
        page_metadata={"is_verified_account": True, "platform": "youtube"},
    )
    assert result["verdict"] != "DEEPFAKE_DETECTED"
    assert result["plain_verdict"] != "FAKE \u2014 DEEPFAKE DETECTED"
    gend_entry = next(e for e in result["model_trace"] if e["model"] == "GenD CLIP-L/14 (WACV 2026)")
    assert gend_entry["status"] == "ran" and gend_entry["score"] == pytest.approx(0.30)


def test_gend_obama_telemetry_convicts_unit():
    import deepfake_service as svc

    dual = svc.fuse_dual_track_scores(
        0.999, None, 0.0, 0.026, 0, 0.0,
        is_verified=True, v2_prob=0.73, gend_prob=0.91,
        faces_detected=6, frames_analyzed=6, sharp_ffpp=0,
    )
    assert dual["score"] >= 0.90
    assert dual["verdict"] == "DEEPFAKE_DETECTED"


def test_gend_uncorroborated_suspicious_and_corroborated_deepfake():
    import deepfake_service as svc

    lone = svc.fuse_dual_track_scores(0.40, None, 0.30, 0.0, 0, 0.0, gend_prob=0.70)
    assert lone["verdict"] == "SUSPICIOUS_MANIPULATION"
    corr = svc.fuse_dual_track_scores(0.40, None, 0.30, 0.0, 0, 0.0, v2_prob=0.65, gend_prob=0.85)
    assert corr["verdict"] == "DEEPFAKE_DETECTED"
    verified_weak_corr = svc.fuse_dual_track_scores(
        0.40, None, 0.30, 0.0, 0, 0.0,
        is_verified=True, v2_prob=0.65, gend_prob=0.86, faces_detected=3, frames_analyzed=3,
    )
    assert verified_weak_corr["verdict"] == "SUSPICIOUS_MANIPULATION"


def test_gend_obama_path_a_trace_and_verdict(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    _patch_signals(
        monkeypatch, svc, vit=[0.999] * 3,
        siglip=[{"real": 1.0, "deepfake": 0.0, "ai_generated": 0.0}] * 3, fft=0.0,
        v2=[0.73] * 3, gend=[0.91] * 3,
    )
    frames = [_jpeg_b64(cv2, np)] * 3
    result = svc.analyze_video_frames_base64(
        frames, [1.0, 2.0, 3.0], "canvas",
        page_metadata={"is_verified_account": True, "platform": "youtube"},
    )
    assert result["verdict"] == "DEEPFAKE_DETECTED"
    assert result["plain_verdict"] == "FAKE \u2014 DEEPFAKE DETECTED"
    gend_entry = next(e for e in result["model_trace"] if e["model"] == "GenD CLIP-L/14 (WACV 2026)")
    assert gend_entry["status"] == "ran"
    assert svc.GEND_MODEL_ID in result["models_used"]


def test_gend_generous_padding_crop_and_device_resolution(monkeypatch):
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    frame = np.full((300, 300, 3), 128, dtype=np.uint8)
    tight = svc._crop_face(frame, (100, 100, 100, 100), pad_frac=0.15)
    generous = svc._crop_face(frame, (100, 100, 100, 100), pad_frac=0.28)
    assert generous.shape[0] > tight.shape[0] and generous.shape[1] > tight.shape[1]
    monkeypatch.setenv("DEEPFAKE_DEVICE", "cpu")
    assert svc._gend_device() == "cpu"
    monkeypatch.setenv("DEEPFAKE_DEVICE", "mps")
    assert svc._gend_device() in {"mps", "cpu"}


def test_gend_revision_pinned_and_prefetch_parity():
    from pathlib import Path

    import deepfake_service as svc

    assert svc.MODEL_REVISIONS[svc.GEND_MODEL_ID] == "891ce014a0308386c4d7d25b3dcf436a22db5504"
    assert svc.MODEL_REVISIONS[svc.GEND_MODEL_ID] == svc.GEND_MODEL_REVISION
    assert svc.MODEL_REVISIONS[svc.TWIND_MODEL_ID] == svc.TWIND_MODEL_REVISION
    prefetch_src = Path(svc.__file__).with_name("scripts") .joinpath("prefetch_models.py").read_text()
    assert "GEND_MODEL_ID" in prefetch_src
    assert "clip-vit-large-patch14" in prefetch_src
    assert svc._ffpp_enabled() is False  # FF++ retired from default path


def test_semantic_runs_on_no_face_path(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc
    import factcheck_service as fc

    _patch_signals(
        monkeypatch, svc, vit=[0.5],
        siglip=[{"real": 1.0, "deepfake": 0.0, "ai_generated": 0.0}], fft=0.0,
    )
    monkeypatch.setattr(svc, "_detect_face_box", lambda frame: None)
    monkeypatch.setattr(
        fc, "verify_clip_authenticity_context",
        lambda **kw: {
            "status": "completed", "verdict": "VERIFIED_REAL_EVENT",
            "credibility_risk": 0.1, "summary": "Confirmed real event.",
            "spoken_excerpt": "x", "sources": [], "latency_ms": 3,
        },
    )
    frames = [_jpeg_b64(cv2, np)]
    result = svc.analyze_video_frames_base64(
        frames, [5.0], "canvas", url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        video_title="A sufficiently long spoken title",
        transcript_segments=[{"start": 4.0, "end": 6.0, "text": "spoken words inside the window"}],
        include_factcheck=True,
    )
    assert result["verdict"] == "NO_FACE_DETECTED"
    assert result["semantic_check"]["verdict"] == "VERIFIED_REAL_EVENT"
    assert any(e["model"] == "Fact-Check Context" and e["status"] == "ran" for e in result["model_trace"])


def test_badge_tag_allowlist_and_fallback():
    import factcheck_service as fc

    assert fc.BADGE_TAG_ALLOWLIST == (
        "NO CAP", "STRAIGHT CAP", "MISLEADING FACTS", "FACT BUT MISLEADING",
        "OUT OF CONTEXT", "CHERRY-PICKED", "HALF-TRUTH", "RECYCLED CLIP",
        "UNVERIFIED HYPE", "DEEPFAKE / AI ALERT",
    )
    assert fc.normalize_badge_tag("HALF-TRUTH", "FALSE") == "HALF-TRUTH"
    assert fc.normalize_badge_tag("no cap", "VERIFIED") == "NO CAP"
    assert fc.normalize_badge_tag("MADE UP LABEL", "FALSE") == "STRAIGHT CAP"
    assert fc.normalize_badge_tag(None, "MISLEADING") == "MISLEADING FACTS"
    assert fc.normalize_badge_tag("", "OUT_OF_CONTEXT") == "OUT OF CONTEXT"
    assert fc.normalize_badge_tag("bogus", "WHATEVER") == "UNVERIFIED HYPE"
    demo = fc.get_demo_timeline()
    for trigger in demo["triggers"]:
        assert trigger.get("badge_tag") in fc.BADGE_TAG_ALLOWLIST


def test_trigger_model_carries_badge_tag():
    from main import Trigger

    trigger = Trigger(
        id="claim_1", trigger_sec=1.0, verdict="FALSE", sticker="HULK_NO_CAP",
        headline="h", claim="c", explanation="e", voice_script="v", sources=[],
        badge_tag="HALF-TRUTH",
    )
    assert trigger.badge_tag == "HALF-TRUTH"
    default_trigger = Trigger(
        id="claim_2", trigger_sec=2.0, verdict="VERIFIED", sticker="VERIFIED_SHIELD",
        headline="h", claim="c", explanation="e", voice_script="v", sources=[],
    )
    assert default_trigger.badge_tag is None


def test_deepfake_log_line_includes_gend_and_v2(monkeypatch, caplog):
    import logging

    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    _patch_signals(
        monkeypatch, svc, vit=[0.9, 0.9],
        siglip=[{"real": 1.0, "deepfake": 0.0, "ai_generated": 0.0}] * 2, fft=0.0,
        v2=[0.73, 0.73], gend=[0.91, 0.91],
    )
    frames = [_jpeg_b64(cv2, np)] * 2
    with caplog.at_level(logging.INFO, logger="deepfake_service"):
        svc.analyze_video_frames_base64(frames, [0.0, 1.0], "canvas")
    assert "gend=0.91" in caplog.text
    assert "v2=0.73" in caplog.text


def test_ip_block_short_circuits_caption_retries(monkeypatch):
    import transcript_service as ts

    def boom_not_called(name):
        def _raise(*a, **k):
            raise AssertionError(f"{name} must be skipped on IP block")
        return _raise

    monkeypatch.setattr(
        ts, "_fetch_youtube_captions",
        lambda vid: (_ for _ in ()).throw(
            ts.TranscriptUnavailableError("YouTube blocked the caption request from this network (IP blocked)")
        ),
    )
    monkeypatch.setattr(ts, "_fetch_ytdlp_subtitles", boom_not_called("yt-dlp subs"))
    monkeypatch.setattr(ts, "_fetch_youtube_timedtext", boom_not_called("timedtext"))
    monkeypatch.setattr(ts, "_fetch_youtube_captions_any_language", boom_not_called("any-language"))
    monkeypatch.setattr(
        ts, "_transcribe_media_url",
        lambda *a, **k: ([{"start": 0.0, "end": 1.0, "text": "hello"}], "whisper"),
    )
    segments, source = ts.fetch_transcript_with_source(
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    )
    assert source == "whisper"
    assert segments and segments[0]["text"] == "hello"


# ---------------------------------------------------------------------------
# Cross-modal semantic fusion
# ---------------------------------------------------------------------------

def test_semantic_dampens_borderline_broadcast():
    import deepfake_service as svc

    dual = svc.fuse_dual_track_scores(
        0.99, None, 0.0, 0.02, 0, 0.0,
        gend_prob=0.68, semantic_verdict="VERIFIED_REAL_EVENT",
        faces_detected=5, frames_analyzed=5,
    )
    assert dual["verdict"] == "AUTHENTIC"
    assert dual["score"] == pytest.approx(0.50)
    assert "VERIFIED NEWS CONTEXT" in dual["tags"]


def test_semantic_known_deepfake_boosts_compressed_clip():
    import deepfake_service as svc

    dual = svc.fuse_dual_track_scores(
        0.90, None, 0.40, 0.30, 1, 0.0,
        gend_prob=0.64, semantic_verdict="KNOWN_DEEPFAKE_OR_PARODY",
        faces_detected=6, frames_analyzed=6,
    )
    assert dual["verdict"] == "DEEPFAKE_DETECTED"
    assert dual["score"] >= 0.88
    assert "KNOWN DEEPFAKE / PARODY" in dual["tags"]
    assert "FACT-CHECK CORROBORATED" in dual["tags"]


def test_semantic_fabricated_speech_on_real_visuals():
    import deepfake_service as svc

    dual = svc.fuse_dual_track_scores(
        0.20, None, 0.10, 0.05, 0, 0.0,
        gend_prob=0.22, semantic_verdict="FABRICATED_OR_FALSE",
        faces_detected=6, frames_analyzed=6,
    )
    assert dual["verdict"] == "SUSPICIOUS_MANIPULATION"
    assert dual["plain_verdict"] == "REAL VISUALS \u00b7 FALSE CLAIM"
    assert "FALSE SPEECH" in dual["tags"]
    assert "AUTHENTIC VISUALS" in dual["tags"]


def test_semantic_strong_obama_stays_deepfake():
    import deepfake_service as svc

    dual = svc.fuse_dual_track_scores(
        0.999, None, 0.0, 0.026, 0, 0.0,
        is_verified=True, v2_prob=0.73, gend_prob=0.931,
        semantic_verdict="UNVERIFIED_OR_NEUTRAL",
        faces_detected=6, frames_analyzed=6,
    )
    assert dual["verdict"] == "DEEPFAKE_DETECTED"
    assert dual["score"] >= 0.90


def test_semantic_jitter_floor_kills_borderline_suspicious():
    import deepfake_service as svc

    dual = svc.fuse_dual_track_scores(
        0.99, None, 0.0, 0.05, 0, 0.0,
        gend_prob=0.5377, faces_detected=6, frames_analyzed=6,
    )
    assert dual["verdict"] == "AUTHENTIC"


def test_semantic_path_a_dampens_with_trace(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc
    import factcheck_service as fc

    _patch_signals(
        monkeypatch, svc, vit=[0.99, 0.99],
        siglip=[{"real": 1.0, "deepfake": 0.0, "ai_generated": 0.0}] * 2, fft=0.0,
        v2=[0.20, 0.20], gend=[0.68, 0.68],
    )
    monkeypatch.setattr(
        fc, "verify_clip_authenticity_context",
        lambda **kw: {
            "status": "completed", "verdict": "VERIFIED_REAL_EVENT",
            "credibility_risk": 0.10, "summary": "Reuters confirms the speech happened.",
            "spoken_excerpt": "hello world",
            "sources": [{"title": "Reuters", "url": "https://example.com/a"}],
            "latency_ms": 42,
        },
    )
    frames = [_jpeg_b64(cv2, np)] * 2
    result = svc.analyze_video_frames_base64(
        frames, [10.0, 11.0], "canvas",
        url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        video_title="Minister address clip",
        transcript_segments=[{"start": 9.0, "end": 12.0, "text": "hello world this is the speech"}],
        transcript_source="browser_text_tracks",
        include_factcheck=True,
        start_sec=10.0, end_sec=14.0,
    )
    assert result["verdict"] == "AUTHENTIC"
    assert "VERIFIED NEWS CONTEXT" in result["forensic_tags"]
    assert result["semantic_check"]["verdict"] == "VERIFIED_REAL_EVENT"
    factcheck_entry = next(e for e in result["model_trace"] if e["model"] == "Fact-Check Context")
    assert factcheck_entry["status"] == "ran"


def test_semantic_verify_skips_without_context_and_errors_softly(monkeypatch):
    import factcheck_service as fc

    skipped = fc.verify_clip_authenticity_context(video_title="tiny", spoken_text="short")
    assert skipped["status"] == "skipped"
    monkeypatch.setenv("LLM_API_KEY", "test-key-semantic")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setattr(fc, "_semantic_search_evidence", lambda queries: (_ for _ in ()).throw(RuntimeError("search down")))
    errored = fc.verify_clip_authenticity_context(
        video_title="A sufficiently long video title here", spoken_text="x" * 40,
    )
    assert errored["status"] == "error"
    assert "search down" in errored["detail"]
