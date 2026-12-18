"""Real-time OpenCV face/item tracking sessions (zero HTTP coupling).

A session locks onto whatever the user selected in the ROI studio: an
OpenCV face detector tightens the box when a real face fills enough of
the ROI, otherwise the exact ROI is tracked as an item. Tracking itself
is 100% native OpenCV — CSRT/KCF/MIL when the build provides them, else
Lucas-Kanade sparse optical flow with template verification. There is
NO fallback box: decode failures, tracker-init failures and unknown
sessions raise explicit errors instead of inventing coordinates.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MAX_SESSIONS = 8
SESSION_TTL_SEC = 120.0
_FACE_COVERAGE_MIN = 0.15


class OpenCVTrackerError(RuntimeError):
    """Explicit tracker failure (decode/init) — never a fake box."""


class SessionNotFoundError(LookupError):
    """Unknown or already-closed tracking session."""


def _decode_frame(frame_bytes: bytes) -> Any:
    if not frame_bytes:
        raise OpenCVTrackerError("OpenCV could not decode frame: empty frame bytes")
    arr = np.frombuffer(frame_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None or getattr(frame, "size", 0) == 0:
        raise OpenCVTrackerError("OpenCV could not decode frame bytes (not a JPEG/PNG image)")
    return frame


def _normalize_roi_box(roi_box: Any) -> tuple[float, float, float, float]:
    if not isinstance(roi_box, dict):
        raise ValueError("crop_box must be an object with x, y, w, h")
    try:
        x = float(roi_box.get("x"))
        y = float(roi_box.get("y"))
        w = float(roi_box.get("w"))
        h = float(roi_box.get("h"))
    except (TypeError, ValueError):
        raise ValueError("crop_box x/y/w/h must be numbers") from None
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        raise ValueError("crop_box x/y/w/h must be finite")
    x = min(1.0, max(0.0, x))
    y = min(1.0, max(0.0, y))
    w = min(1.0 - x, max(0.0, w))
    h = min(1.0 - y, max(0.0, h))
    if w < 0.01 or h < 0.01:
        raise ValueError("crop_box must cover at least 1% of the frame in both dimensions")
    return (x, y, w, h)


_CASCADE: Any = None
_CASCADE_LOCK = threading.Lock()


def _load_face_cascade() -> Any:
    global _CASCADE
    with _CASCADE_LOCK:
        if _CASCADE is not None:
            return _CASCADE
        data_dir = getattr(getattr(cv2, "data", None), "haarcascades", "") or ""
        cascade_path = Path(data_dir) / "haarcascade_frontalface_default.xml"
        if not data_dir or not cascade_path.is_file():
            _CASCADE = False
            return _CASCADE
        cascade = cv2.CascadeClassifier(str(cascade_path))
        _CASCADE = cascade if not cascade.empty() else False
        return _CASCADE


def _detect_face_in_region(frame_bgr: Any) -> tuple[int, int, int, int] | None:
    """Largest Haar frontal face in a region, or None (real OpenCV only)."""
    cascade = _load_face_cascade()
    if not cascade:
        return None
    try:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
    except Exception:
        return None
    if faces is None or len(faces) == 0:
        return None
    best = max(faces, key=lambda f: int(f[2]) * int(f[3]))
    return (int(best[0]), int(best[1]), int(best[2]), int(best[3]))


def _native_tracker_factories() -> list[tuple[str, Any]]:
    """(display name, constructor) in preference order, attribute-guarded."""
    candidates: list[tuple[str, Any]] = []
    legacy = getattr(cv2, "legacy", None)
    for label, factory in (
        ("OpenCV CSRT", getattr(cv2, "TrackerCSRT_create", None)),
        ("OpenCV CSRT", getattr(legacy, "TrackerCSRT_create", None) if legacy is not None else None),
        ("OpenCV KCF", getattr(cv2, "TrackerKCF_create", None)),
        ("OpenCV KCF", getattr(legacy, "TrackerKCF_create", None) if legacy is not None else None),
        ("OpenCV MIL", getattr(cv2, "TrackerMIL_create", None)),
        ("OpenCV MIL", getattr(legacy, "TrackerMIL_create", None) if legacy is not None else None),
    ):
        if callable(factory):
            candidates.append((label, factory))
    return candidates


def _tracker_init(tracker: Any, frame: Any, box_px: tuple[int, int, int, int]) -> bool:
    """Init across cv2 API generations (cv2 5 returns None on success)."""
    result = tracker.init(frame, box_px)
    return result is not False


def _tracker_update(tracker: Any, frame: Any) -> tuple[bool, tuple[float, float, float, float] | None]:
    result = tracker.update(frame)
    if isinstance(result, tuple) and len(result) == 2:
        ok, box = result
        if not ok or box is None:
            return False, None
        return True, (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    return False, None


class _Session:
    __slots__ = (
        "tracker", "tracker_name", "kind", "target_type", "box_px",
        "frame_w", "frame_h", "last_seen", "lk_points", "prev_gray", "template",
    )

    def __init__(self) -> None:
        self.tracker: Any = None
        self.tracker_name = ""
        self.kind = ""
        self.target_type = "item"
        self.box_px: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.frame_w = 0
        self.frame_h = 0
        self.last_seen = time.monotonic()
        self.lk_points: Any = None
        self.prev_gray: Any = None
        self.template: Any = None


class OpenCVLiveTracker:
    """In-memory native-OpenCV tracking sessions (max 8, 120s TTL reaped)."""

    def __init__(self) -> None:
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()

    # -- internals ---------------------------------------------------------

    def _reap_locked(self, now: float) -> None:
        stale = [sid for sid, s in self._sessions.items() if now - s.last_seen > SESSION_TTL_SEC]
        for sid in stale:
            del self._sessions[sid]

    @staticmethod
    def _normalized_box(box_px: tuple[float, float, float, float], frame_w: int, frame_h: int) -> dict[str, float]:
        x, y, w, h = box_px
        nx = min(1.0, max(0.0, x / frame_w)) if frame_w else 0.0
        ny = min(1.0, max(0.0, y / frame_h)) if frame_h else 0.0
        nw = min(1.0 - nx, max(0.0, w / frame_w)) if frame_w else 0.0
        nh = min(1.0 - ny, max(0.0, h / frame_h)) if frame_h else 0.0
        return {"x": round(nx, 4), "y": round(ny, 4), "w": round(nw, 4), "h": round(nh, 4)}

    def _init_pyr_lk(self, session: _Session, frame: Any, box_px: tuple[int, int, int, int]) -> bool:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x, y, w, h = box_px
        roi_gray = gray[y:y + h, x:x + w]
        points = cv2.goodFeaturesToTrack(roi_gray, maxCorners=64, qualityLevel=0.01, minDistance=4)
        if points is None or len(points) == 0:
            return False
        points = points.reshape(-1, 1, 2).astype(np.float32)
        points[:, 0, 0] += float(x)
        points[:, 0, 1] += float(y)
        template = frame[y:y + h, x:x + w].copy()
        if template.size == 0:
            return False
        session.kind = "pyr-lk"
        session.tracker_name = "OpenCV PyrLK Optical Flow"
        session.lk_points = points
        session.prev_gray = gray
        session.template = template
        return True

    def _create_tracker(
        self, session: _Session, frame: Any, box_px: tuple[int, int, int, int]
    ) -> bool:
        factories = _native_tracker_factories()
        # CSRT/KCF first (most precise); then template-verified PyrLK,
        # which tracks accurately even on contrib-less CI builds where
        # MIL drifts on low-texture targets; MIL is the last resort.
        preferred = [f for f in factories if f[0] != "OpenCV MIL"]
        mil = [f for f in factories if f[0] == "OpenCV MIL"]
        for name, factory in preferred:
            try:
                tracker = factory()
                if _tracker_init(tracker, frame, box_px):
                    session.tracker = tracker
                    session.tracker_name = name
                    session.kind = "native"
                    return True
            except Exception:
                continue
        if self._init_pyr_lk(session, frame, box_px):
            return True
        for name, factory in mil:
            try:
                tracker = factory()
                if _tracker_init(tracker, frame, box_px):
                    session.tracker = tracker
                    session.tracker_name = name
                    session.kind = "native"
                    return True
            except Exception:
                continue
        return False

    def _pyr_lk_step(self, session: _Session, frame: Any) -> tuple[bool, tuple[float, float, float, float] | None]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if session.lk_points is None or session.prev_gray is None:
            return False, None
        nxt, status, _err = cv2.calcOpticalFlowPyrLK(
            session.prev_gray, gray, session.lk_points, None,
            winSize=(21, 21), maxLevel=3,
        )
        session.prev_gray = gray
        if nxt is None or status is None:
            session.lk_points = None
            return False, None
        ok_idx = status.reshape(-1).astype(bool)
        if ok_idx.sum() < 4:
            session.lk_points = None
            return False, None
        prev_pts = session.lk_points.reshape(-1, 2)[ok_idx]
        next_pts = nxt.reshape(-1, 2)[ok_idx]
        disp = np.median(next_pts - prev_pts, axis=0)
        bx, by, bw, bh = session.box_px
        nb = (bx + float(disp[0]), by + float(disp[1]), bw, bh)
        # Template verification: the tracked region must still look like
        # the locked target (guards against silent LK drift).
        x1 = int(min(max(0, round(nb[0])), frame.shape[1] - 1))
        y1 = int(min(max(0, round(nb[1])), frame.shape[0] - 1))
        x2 = int(min(frame.shape[1], round(nb[0] + bw)))
        y2 = int(min(frame.shape[0], round(nb[1] + bh)))
        region = frame[y1:y2, x1:x2]
        if region.size == 0 or session.template is None:
            return False, None
        try:
            templ = cv2.resize(session.template, (region.shape[1], region.shape[0]))
            match = cv2.matchTemplate(region, templ, cv2.TM_CCOEFF_NORMED)
            score = float(cv2.minMaxLoc(match)[1]) if match.size else -1.0
        except Exception:
            return False, None
        if score < 0.45:
            session.lk_points = None
            return False, None
        session.lk_points = next_pts.reshape(-1, 1, 2).astype(np.float32)
        return True, nb

    def _reacquire_face(
        self, session: _Session, frame: Any
    ) -> tuple[float, float, float, float] | None:
        """One live Haar re-acquisition near the last box (face targets)."""
        bx, by, bw, bh = session.box_px
        pad_x = bw * 0.75
        pad_y = bh * 0.75
        x1 = int(max(0, bx - pad_x))
        y1 = int(max(0, by - pad_y))
        x2 = int(min(frame.shape[1], bx + bw + pad_x))
        y2 = int(min(frame.shape[0], by + bh + pad_y))
        if x2 - x1 < 16 or y2 - y1 < 16:
            return None
        region = frame[y1:y2, x1:x2]
        local = _detect_face_in_region(region)
        if local is None:
            return None
        return (float(x1 + local[0]), float(y1 + local[1]), float(local[2]), float(local[3]))

    # -- public API --------------------------------------------------------

    @property
    def active_session_count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def init_session(self, frame_bytes: bytes, roi_box: dict[str, float]) -> dict[str, Any]:
        started = time.monotonic()
        frame = _decode_frame(frame_bytes)
        norm = _normalize_roi_box(roi_box)
        frame_h, frame_w = int(frame.shape[0]), int(frame.shape[1])
        if frame_w < 8 or frame_h < 8:
            raise OpenCVTrackerError("OpenCV tracker initialization failed: frame too small")
        rx, ry, rw, rh = norm
        px = int(round(rx * frame_w))
        py = int(round(ry * frame_h))
        pw = int(round(rw * frame_w))
        ph = int(round(rh * frame_h))
        px = min(max(0, px), frame_w - 1)
        py = min(max(0, py), frame_h - 1)
        pw = min(max(8, pw), frame_w - px)
        ph = min(max(8, ph), frame_h - py)
        box_px: tuple[int, int, int, int] = (px, py, pw, ph)
        target_type = "item"
        roi_region = frame[py:py + ph, px:px + pw]
        face = _detect_face_in_region(roi_region) if roi_region.size else None
        if face is not None and face[2] * face[3] >= _FACE_COVERAGE_MIN * pw * ph:
            box_px = (px + face[0], py + face[1], max(8, face[2]), max(8, face[3]))
            target_type = "face"
        session = _Session()
        session.target_type = target_type
        session.frame_w = frame_w
        session.frame_h = frame_h
        if not self._create_tracker(session, frame, box_px):
            raise RuntimeError("OpenCV tracker initialization failed")
        session.box_px = (float(box_px[0]), float(box_px[1]), float(box_px[2]), float(box_px[3]))
        session.last_seen = time.monotonic()
        session_id = uuid.uuid4().hex
        with self._lock:
            self._reap_locked(session.last_seen)
            if len(self._sessions) >= MAX_SESSIONS:
                raise OpenCVTrackerError(
                    f"OpenCV tracker session limit reached ({MAX_SESSIONS} concurrent sessions)"
                )
            self._sessions[session_id] = session
        return {
            "session_id": session_id,
            "ok": True,
            "tracker_name": session.tracker_name,
            "target_type": target_type,
            "box": self._normalized_box(session.box_px, frame_w, frame_h),
            "latency_ms": int((time.monotonic() - started) * 1000),
        }

    def update_session(self, session_id: str, frame_bytes: bytes) -> dict[str, Any]:
        started = time.monotonic()
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise SessionNotFoundError(f"OpenCV tracking session not found: {session_id}")
        frame = _decode_frame(frame_bytes)
        frame_h, frame_w = int(frame.shape[0]), int(frame.shape[1])
        if session.kind == "native" and session.tracker is not None:
            ok, new_box = _tracker_update(session.tracker, frame)
        else:
            ok, new_box = self._pyr_lk_step(session, frame)
        if not ok or new_box is None:
            if session.target_type == "face":
                reacquired = self._reacquire_face(session, frame)
                if reacquired is not None:
                    face_px = (
                        int(round(reacquired[0])), int(round(reacquired[1])),
                        max(8, int(round(reacquired[2]))), max(8, int(round(reacquired[3]))),
                    )
                    fresh = _Session()
                    fresh.target_type = "face"
                    fresh.frame_w, fresh.frame_h = frame_w, frame_h
                    if self._create_tracker(fresh, frame, face_px):
                        fresh.box_px = (float(face_px[0]), float(face_px[1]), float(face_px[2]), float(face_px[3]))
                        fresh.last_seen = time.monotonic()
                        with self._lock:
                            self._sessions[session_id] = fresh
                        return {
                            "ok": True,
                            "tracking": True,
                            "tracker_name": fresh.tracker_name,
                            "target_type": "face",
                            "box": self._normalized_box(fresh.box_px, frame_w, frame_h),
                            "latency_ms": int((time.monotonic() - started) * 1000),
                        }
            session.last_seen = time.monotonic()
            return {
                "ok": True,
                "tracking": False,
                "lost": True,
                "tracker_name": session.tracker_name,
                "target_type": session.target_type,
                "box": None,
                "latency_ms": int((time.monotonic() - started) * 1000),
            }
        bx = min(max(0.0, new_box[0]), float(frame_w - 1))
        by = min(max(0.0, new_box[1]), float(frame_h - 1))
        bw = min(max(1.0, new_box[2]), float(frame_w) - bx)
        bh = min(max(1.0, new_box[3]), float(frame_h) - by)
        session.box_px = (bx, by, bw, bh)
        session.frame_w, session.frame_h = frame_w, frame_h
        session.last_seen = time.monotonic()
        return {
            "ok": True,
            "tracking": True,
            "tracker_name": session.tracker_name,
            "target_type": session.target_type,
            "box": self._normalized_box(session.box_px, frame_w, frame_h),
            "latency_ms": int((time.monotonic() - started) * 1000),
        }

    def close_session(self, session_id: str) -> bool:
        with self._lock:
            if session_id not in self._sessions:
                raise SessionNotFoundError(f"OpenCV tracking session not found: {session_id}")
            del self._sessions[session_id]
        return True


# Process-wide manager used by the HTTP endpoints.
LIVE_TRACKER = OpenCVLiveTracker()
