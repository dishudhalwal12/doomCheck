"""OpenCV live tracker tests: real synthetic motion + strict error states."""

from __future__ import annotations

import base64

import pytest

VIDEO_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def _frame_bytes(cv2, np, x: int, y: int = 60):
    img = np.full((200, 320, 3), 30, dtype=np.uint8)
    cv2.rectangle(img, (x, y), (x + 59, y + 59), (220, 180, 60), -1)
    cv2.circle(img, (x + 30, y + 30), 10, (10, 10, 10), -1)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    return enc.tobytes()


def _frame_b64(*args) -> str:
    return base64.b64encode(_frame_bytes(*args)).decode("ascii")


def test_opencv_tracker_tracks_moving_target():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from opencv_tracker import OpenCVLiveTracker

    mgr = OpenCVLiveTracker()
    init = mgr.init_session(
        _frame_bytes(cv2, np, 40),
        {"x": 0.125, "y": 0.3, "w": 0.1875, "h": 0.3},
    )
    assert init["ok"] is True
    assert init["tracker_name"].startswith("OpenCV")
    assert init["target_type"] == "item"
    assert init["box"]["x"] == pytest.approx(0.125, abs=0.02)
    sid = init["session_id"]
    last_box = init["box"]
    for i in range(1, 5):
        res = mgr.update_session(sid, _frame_bytes(cv2, np, 40 + i * 8, 60 + i * 3))
        assert res["ok"] is True
        assert res["tracking"] is True
        assert res["tracker_name"] == init["tracker_name"]
        expected_x = (40 + i * 8) / 320
        assert res["box"]["x"] == pytest.approx(expected_x, abs=0.035), res
        assert res["box"]["w"] == pytest.approx(0.1875, abs=0.05)
        last_box = res["box"]
    assert last_box["x"] > init["box"]["x"] + 0.07
    assert mgr.close_session(sid) is True
    assert mgr.active_session_count == 0


def test_opencv_tracker_pyr_lk_tracks_without_contrib(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import opencv_tracker as tracker_module
    from opencv_tracker import OpenCVLiveTracker

    # Simulate a contrib-less CI build: no CSRT/KCF/MIL factories at all.
    monkeypatch.setattr(tracker_module, "_native_tracker_factories", lambda: [])
    mgr = OpenCVLiveTracker()
    init = mgr.init_session(
        _frame_bytes(cv2, np, 40), {"x": 0.125, "y": 0.3, "w": 0.1875, "h": 0.3}
    )
    assert init["tracker_name"] == "OpenCV PyrLK Optical Flow"
    sid = init["session_id"]
    last_box = init["box"]
    for i in range(1, 5):
        res = mgr.update_session(sid, _frame_bytes(cv2, np, 40 + i * 8, 60 + i * 3))
        assert res["tracking"] is True, res
        assert res["box"]["x"] == pytest.approx((40 + i * 8) / 320, abs=0.04), res
        last_box = res["box"]
    assert last_box["x"] > init["box"]["x"] + 0.07
    assert mgr.close_session(sid) is True


def test_opencv_tracker_no_fallback_on_corrupt_frame():
    pytest.importorskip("cv2")
    pytest.importorskip("numpy")
    from opencv_tracker import OpenCVLiveTracker, OpenCVTrackerError

    mgr = OpenCVLiveTracker()
    with pytest.raises(OpenCVTrackerError):
        mgr.init_session(b"this is not an image", {"x": 0.0, "y": 0.0, "w": 0.5, "h": 0.5})
    assert mgr.active_session_count == 0


def test_opencv_tracker_invalid_roi_and_unknown_session():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from opencv_tracker import OpenCVLiveTracker, SessionNotFoundError

    mgr = OpenCVLiveTracker()
    with pytest.raises(ValueError):
        mgr.init_session(_frame_bytes(cv2, np, 40), {})
    with pytest.raises(ValueError):
        mgr.init_session(_frame_bytes(cv2, np, 40), {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.5})
    with pytest.raises(SessionNotFoundError):
        mgr.update_session("no-such-session", _frame_bytes(cv2, np, 40))
    with pytest.raises(SessionNotFoundError):
        mgr.close_session("no-such-session")
    # Closed sessions stay closed (no resurrection, no fake boxes).
    init = mgr.init_session(_frame_bytes(cv2, np, 40), {"x": 0.125, "y": 0.3, "w": 0.1875, "h": 0.3})
    assert mgr.close_session(init["session_id"]) is True
    with pytest.raises(SessionNotFoundError):
        mgr.update_session(init["session_id"], _frame_bytes(cv2, np, 48))


def test_track_opencv_api_happy_path_and_errors(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import main
    from fastapi.testclient import TestClient

    monkeypatch.delenv("DOOMFILTER_API_KEY", raising=False)
    client = TestClient(main.app)
    frame0 = _frame_b64(cv2, np, 40)
    frame1 = _frame_b64(cv2, np, 48)

    init_resp = client.post("/track-opencv/init", json={
        "frame_b64": frame0,
        "crop_box": {"x": 0.125, "y": 0.3, "w": 0.1875, "h": 0.3},
    })
    assert init_resp.status_code == 200, init_resp.text
    init = init_resp.json()
    assert init["session_id"]
    assert init["tracker_name"].startswith("OpenCV")
    assert init["box"]["x"] == pytest.approx(0.125, abs=0.02)
    sid = init["session_id"]
    try:
        upd_resp = client.post("/track-opencv/update", json={
            "session_id": sid, "frame_b64": frame1,
        })
        assert upd_resp.status_code == 200, upd_resp.text
        upd = upd_resp.json()
        assert upd["tracking"] is True
        assert upd["box"]["x"] > init["box"]["x"]

        missing_resp = client.post("/track-opencv/update", json={
            "session_id": "no-such-session", "frame_b64": frame1,
        })
        assert missing_resp.status_code == 404

        bad_crop_resp = client.post("/track-opencv/init", json={
            "frame_b64": frame0, "crop_box": {},
        })
        assert bad_crop_resp.status_code == 422

        garbage_b64 = base64.b64encode(b"not an image").decode("ascii")
        corrupt_resp = client.post("/track-opencv/init", json={
            "frame_b64": garbage_b64,
            "crop_box": {"x": 0.0, "y": 0.0, "w": 0.5, "h": 0.5},
        })
        assert corrupt_resp.status_code == 422
    finally:
        close_resp = client.post("/track-opencv/close", json={"session_id": sid})
    assert close_resp.status_code == 200
    again_resp = client.post("/track-opencv/close", json={"session_id": sid})
    assert again_resp.status_code == 404


def test_track_opencv_api_key_enforced(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import main
    from fastapi.testclient import TestClient

    monkeypatch.setenv("DOOMFILTER_API_KEY", "test-track-secret")
    client = TestClient(main.app)
    frame0 = _frame_b64(cv2, np, 40)
    payload = {"frame_b64": frame0, "crop_box": {"x": 0.125, "y": 0.3, "w": 0.1875, "h": 0.3}}

    assert client.post("/track-opencv/init", json=payload).status_code == 401
    assert client.post(
        "/track-opencv/init", json=payload, headers={"X-API-Key": "wrong"}
    ).status_code == 401
    ok_resp = client.post(
        "/track-opencv/init", json=payload, headers={"X-API-Key": "test-track-secret"}
    )
    assert ok_resp.status_code == 200, ok_resp.text
    sid = ok_resp.json()["session_id"]
    assert client.post(
        "/track-opencv/close", json={"session_id": sid},
        headers={"X-API-Key": "test-track-secret"},
    ).status_code == 200
