"""Face-box projection + structured NDJSON step tests for the FBI HUD feed."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
VIDEO_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def _jpeg_frame_b64(cv2, np, value: int = 128) -> str:
    frame = np.full((200, 200, 3), value, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", frame)
    assert ok
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _patch_signals(monkeypatch, svc):
    monkeypatch.setattr(svc, "_detect_face_box", lambda frame: (10, 10, 50, 50))
    monkeypatch.setattr(svc, "_new_frame_tracker", lambda: None)
    monkeypatch.setattr(svc, "_raiw_classify_frames", lambda frames: [None] * len(frames))
    monkeypatch.setattr(svc, "_v2_face_fake_probabilities", lambda crops: [None] * len(crops))
    monkeypatch.setattr(svc, "_gend_fake_probabilities", lambda crops: [0.1] * len(crops))
    monkeypatch.setattr(svc, "_vit_fake_probabilities", lambda crops: [0.1] * len(crops))
    monkeypatch.setattr(svc, "_secondary_siglip2_probabilities", lambda crops: [None] * len(crops))
    monkeypatch.setattr(svc, "compute_fft_artifact_score", lambda gray: 0.0)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)


# ---------------------------------------------------------------------------
# Projection helper (unit)
# ---------------------------------------------------------------------------

def test_project_face_box_full_frame_no_roi():
    import deepfake_service as svc

    box = svc._project_face_box_to_full_frame(
        (50, 25, 100, 50), 400, 200, None, False, 1.25, 2, "mediapipe", 0.9
    )
    assert box == {
        "frame_index": 2,
        "timestamp_sec": 1.25,
        "x": 0.125,
        "y": 0.125,
        "w": 0.25,
        "h": 0.25,
        "detector": "mediapipe",
        "confidence": 0.9,
    }


def test_project_face_box_roi_offset_and_scale():
    import deepfake_service as svc

    # Cropped frame is 100x100 from a 200x200 original at (.25,.25,.5,.5);
    # a (10,10,50,50) cropped-pixel box projects to (.30,.30,.25,.25).
    box = svc._project_face_box_to_full_frame(
        (10, 10, 50, 50), 100, 100, (0.25, 0.25, 0.5, 0.5), True, 0.0, 0, "opencv-haar"
    )
    assert box["x"] == pytest.approx(0.30)
    assert box["y"] == pytest.approx(0.30)
    assert box["w"] == pytest.approx(0.25)
    assert box["h"] == pytest.approx(0.25)
    assert box["detector"] == "opencv-haar"
    assert box["confidence"] is None


def test_project_face_box_clamps_to_unit_square():
    import deepfake_service as svc

    box = svc._project_face_box_to_full_frame(
        (390, 190, 50, 50), 400, 200, None, False, 0.0, 0, "opencv-haar"
    )
    assert box["x"] == pytest.approx(0.975)
    assert box["w"] == pytest.approx(0.025)
    assert box["x"] + box["w"] <= 1.0 + 1e-9
    assert svc._project_face_box_to_full_frame((0, 0, 0, 0), 400, 200, None, False, 0.0, 0, "x") is None


# ---------------------------------------------------------------------------
# analyze_video_frames_base64 integration
# ---------------------------------------------------------------------------

def test_frames_face_boxes_roi_applied(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    _patch_signals(monkeypatch, svc)
    frames = [_jpeg_frame_b64(cv2, np) for _ in range(2)]
    result = svc.analyze_video_frames_base64(
        frames, [0.0, 0.8], "canvas",
        crop_box={"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5},
    )
    assert result["roi_applied"] is True
    boxes = result["face_boxes"]
    assert len(boxes) == 2
    assert boxes[0]["x"] == pytest.approx(0.30)
    assert boxes[0]["y"] == pytest.approx(0.30)
    assert boxes[0]["w"] == pytest.approx(0.25)
    assert boxes[0]["timestamp_sec"] == pytest.approx(0.0)
    assert boxes[1]["timestamp_sec"] == pytest.approx(0.8)
    assert boxes[0]["detector"] == "opencv-haar"
    assert 0.0 <= boxes[0]["x"] <= 1.0 and 0.0 <= boxes[0]["y"] <= 1.0


def test_frames_face_boxes_full_frame(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    _patch_signals(monkeypatch, svc)
    frames = [_jpeg_frame_b64(cv2, np) for _ in range(2)]
    result = svc.analyze_video_frames_base64(frames, [0.0, 0.8], "canvas")
    assert result["roi_applied"] is False
    boxes = result["face_boxes"]
    assert len(boxes) == 2
    assert boxes[0]["x"] == pytest.approx(0.05)
    assert boxes[0]["y"] == pytest.approx(0.05)
    assert boxes[0]["w"] == pytest.approx(0.25)
    assert boxes[0]["h"] == pytest.approx(0.25)


def test_frames_step_callback_structured_fields(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc

    _patch_signals(monkeypatch, svc)
    frames = [_jpeg_frame_b64(cv2, np) for _ in range(2)]
    events = []

    def capture(step_id, status, message, extra=None):
        events.append({"step_id": step_id, "status": status, "message": message, "extra": extra})

    result = svc.analyze_video_frames_base64(
        frames, [0.0, 0.8], "canvas",
        crop_box={"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5},
        step_callback=capture,
    )
    assert result["face_boxes"]
    faces = next(e for e in events if e["step_id"] == "faces")
    assert faces["extra"] is not None
    assert faces["extra"]["face_boxes"]
    assert faces["extra"]["face_boxes"][0]["x"] == pytest.approx(0.30)
    for step_id in ("wvolf", "gend", "provenance", "verdict"):
        step = next(e for e in events if e["step_id"] == step_id)
        assert step["extra"] is not None, step_id
        assert "model" in step["extra"]
        assert "score" in step["extra"]
        assert "latency_ms" in step["extra"]


# ---------------------------------------------------------------------------
# NDJSON stream endpoint
# ---------------------------------------------------------------------------

def test_deepfake_stream_faces_and_structured_steps(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import deepfake_service as svc
    import main
    from fastapi.testclient import TestClient

    _patch_signals(monkeypatch, svc)
    monkeypatch.setenv("ANALYZE_RATE_LIMIT_PER_MIN", "0")
    frames = [_jpeg_frame_b64(cv2, np) for _ in range(2)]
    client = TestClient(main.app)
    resp = client.post("/analyze-deepfake/stream", json={
        "url": VIDEO_URL,
        "video_frames": frames,
        "frame_timestamps_sec": [0.0, 0.8],
        "capture_source": "canvas",
        "crop_box": {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5},
    })
    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    steps = [e for e in events if e.get("type") == "step"]
    faces = next(e for e in steps if e.get("step_id") == "faces")
    assert faces["face_boxes"]
    assert faces["face_boxes"][0]["x"] == pytest.approx(0.30)
    assert faces["face_boxes"][0]["detector"] == "opencv-haar"
    for step_id in ("wvolf", "gend"):
        step = next(e for e in steps if e.get("step_id") == step_id)
        assert "model" in step
        assert "score" in step
        assert "status" in step
    result_event = next(e for e in events if e.get("type") == "result")
    analysis = result_event["payload"]["deepfake_analysis"]
    assert analysis["face_boxes"]
    assert analysis["face_boxes"][0]["w"] == pytest.approx(0.25)


def test_semantic_llm_token_budget_not_starved(monkeypatch):
    import factcheck_service as svc

    captured: dict = {}

    def fake_chat(client, config, messages, **kwargs):
        captured.update(kwargs)
        return {"verdict": "VERIFIED_REAL_EVENT", "credibility_risk": 0.1, "summary": "ok"}

    monkeypatch.setattr(svc, "_chat_json", fake_chat)
    monkeypatch.setattr(svc, "_semantic_search_evidence", lambda queries: [])
    monkeypatch.setattr(svc, "_make_client", lambda cfg: object())
    monkeypatch.setattr(
        svc, "get_llm_config",
        lambda: svc.LLMConfig(api_key="x", base_url="https://opencode.ai", model="m", timeout=30),
    )
    result = svc.verify_clip_authenticity_context(
        video_title="A long enough spoken excerpt for the semantic check to run",
        spoken_text="The minister announced a new policy during the speech today.",
        url=VIDEO_URL,
    )
    assert result["status"] == "completed"
    assert captured.get("max_tokens", 0) >= 1200


def test_caption_ip_block_ttl_skips_probe(monkeypatch):
    import transcript_service as ts

    monkeypatch.setattr(ts, "_CAPTION_IP_BLOCKED_UNTIL", 0.0)
    assert ts._caption_ip_blocked_recently() is False
    ts._remember_caption_ip_block()
    assert ts._caption_ip_blocked_recently() is True

    def must_not_run(*args, **kwargs):
        raise AssertionError("caption probe ran despite active IP-block TTL")

    monkeypatch.setattr(ts, "_fetch_youtube_captions", must_not_run)
    monkeypatch.setattr(
        ts, "_transcript_hint_or_whisper",
        lambda *a, **k: ([{"start": 0.0, "end": 1.0, "text": "hi"}], "extension_hint"),
    )
    segments, source = ts.fetch_transcript_with_source(VIDEO_URL)
    assert source == "extension_hint"
    assert segments[0]["text"] == "hi"
    # Expired TTL probes again.
    monkeypatch.setattr(ts, "_CAPTION_IP_BLOCKED_UNTIL", 0.0)
    assert ts._caption_ip_blocked_recently() is False
