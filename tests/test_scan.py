"""
Tests for POST /scans: device HMAC auth, quality gate, outbox, delivery worker
(fake pipeline + fake repositories, no models / PostgreSQL / network).
"""

import dataclasses
import functools
from datetime import datetime, timedelta, timezone
from typing import Dict, List

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routers import scans
from src.face.selector import select_primary_face
from src.scan import delivery
from src.scan.auth import DeviceAuthError, ReplayCache, sign, verify_request
from src.scan.service import ScanConfig, build_payload, check_frames, process_scan
from src.identification.service import Candidate, IdentifyResult

from test_enrollment import CFG as ENROLL_CFG
from test_enrollment import PERSON_A, PERSON_B, FakeRepo, _landmarks, _near

SECRET = "3f9a0c" + "0" * 58  # 64-char hex, used as ASCII key
RNG = np.random.default_rng(7)
CENTER = [220.0, 120.0, 420.0, 360.0]
SMALL = [300.0, 200.0, 350.0, 250.0]           # 50 px face => too_far
LEFT, RIGHT = [170.0, 140.0, 310.0, 320.0], [330.0, 140.0, 470.0, 320.0]
CFG = ScanConfig(quality=ENROLL_CFG.quality, consistency_threshold=0.35)
NOW = 1_796_457_662


def _jpeg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 30])
    assert ok
    return buf.tobytes()


SHARP = _jpeg(RNG.integers(0, 255, (480, 640, 3), dtype=np.uint8))
FLAT = _jpeg(np.full((480, 640, 3), 128, np.uint8))  # Laplacian variance 0 => blurry


class FakeScanPipeline:
    """Detector returns preset boxes per frame (optionally custom landmarks)."""

    rec_model_id = "face_recognition/test.onnx"
    sim_threshold = 0.45

    def __init__(self, boxes_per_frame, embeddings=(), landmarks_per_frame=None,
                 scores_per_frame=None):
        self.boxes = boxes_per_frame
        self.lmks = landmarks_per_frame
        self.scores = scores_per_frame
        self.embedded_scores: List[float] = []
        self.embeddings = list(embeddings)
        self.detect_calls = 0
        self.embed_calls = 0

    def detect(self, img, conf_threshold=None, iou_threshold=None):
        i = self.detect_calls
        self.detect_calls += 1
        b = np.array(self.boxes[i], dtype=np.float32).reshape(-1, 4)
        if self.lmks is not None and self.lmks[i] is not None:
            lmk = np.asarray(self.lmks[i], dtype=np.float32)
        else:
            lmk = np.stack([_landmarks(list(x)) for x in b]) if len(b) else None
        score = 0.9 if self.scores is None else self.scores[i]
        return b, np.full(len(b), score, dtype=np.float32), lmk

    def select_primary(self, img, boxes, scores):
        return select_primary_face(boxes, scores, img.shape)

    def embed_face(self, img, box, score, landmarks=None):
        emb = self.embeddings[self.embed_calls]
        self.embed_calls += 1
        self.embedded_scores.append(round(float(score), 2))
        return {"embedding": emb, "confidence": score}


class FakeOutbox:
    """In-memory stand-in for src.db.outbox."""

    def __init__(self) -> None:
        self.rows: Dict[str, Dict] = {}

    def enqueue(self, scan_id, device_id, captured_at, payload):
        self.rows[scan_id] = {"device_id": device_id, "captured_at": captured_at,
                              "payload": payload, "state": "pending", "attempts": 0,
                              "created_at": datetime.now(timezone.utc), "delay": None}

    def claim_due(self, limit, lease_seconds):
        due = [(k, r) for k, r in self.rows.items() if r["state"] == "pending" and r["delay"] is None]
        return [delivery_item(k, r) for k, r in due[:limit]]

    def mark_delivered(self, scan_id):
        self.rows[scan_id].update(state="delivered")
        self.rows[scan_id]["attempts"] += 1

    def mark_failed(self, scan_id, error):
        self.rows[scan_id].update(state="failed", error=error)
        self.rows[scan_id]["attempts"] += 1

    def reschedule(self, scan_id, delay_seconds, error):
        self.rows[scan_id].update(delay=delay_seconds, error=error)
        self.rows[scan_id]["attempts"] += 1


def delivery_item(scan_id, row):
    from src.db.outbox import OutboxItem
    return OutboxItem(scan_id, row["payload"], row["attempts"], row["created_at"])


# ---------------------------------------------------------------------------
# auth
# ---------------------------------------------------------------------------
def _verify(frames=(SHARP,), ts=str(NOW), device="ESP32-CAM-A1", cap="2026-12-05T08:01:02Z",
            dist="28.4", flash="0", sig=None, cache=None, now=NOW, secret=SECRET):
    sig = sign(SECRET, ts, device, cap, dist, flash, frames) if sig is None else sig
    verify_request(secret, device, ts, sig, cap, dist, flash, frames, cache or ReplayCache(), 300,
                   now=now)


def _sig(**kw):
    args = dict(ts=str(NOW), device="ESP32-CAM-A1", cap="2026-12-05T08:01:02Z", dist="28.4",
                flash="0", frames=[SHARP])
    args.update(kw)
    return sign(SECRET, args["ts"], args["device"], args["cap"], args["dist"], args["flash"],
                args["frames"])


def test_signature_matches_documented_string_to_sign():
    import hashlib
    import hmac
    frames = [b"abc", b"def"]
    fh = hashlib.sha256(b"abcdef").hexdigest()
    msg = f"{NOW}\nESP32-CAM-A1\n2026-12-05T08:01:02Z\n28.4\n01\n{fh}"
    expected = hmac.new(SECRET.encode(), msg.encode(), hashlib.sha256).hexdigest()
    assert sign(SECRET, str(NOW), "ESP32-CAM-A1", "2026-12-05T08:01:02Z", "28.4", "01",
                frames) == expected


def test_signature_matches_iot_guide_test_vector():
    """Data uji in docs/panduan-iot-scan.md, Bagian 4: firmware must produce these values."""
    from src.scan.auth import frames_sha256
    secret = "0123456789abcdef" * 4
    frames = [f"frame-{i}".encode() for i in range(1, 5)]
    assert frames_sha256(frames) == "86ed9b6c6a5d1fcf3265ad237e8ea4af9f35c5c6b05df8f1ce6eeda8271d6dfb"
    assert sign(secret, "1796457662", "ESP32-CAM-A1", "2026-12-05T08:01:02Z", "28.4", "0101",
                frames) == "4bca46357e35834e629ec16782a2c5203aa2657393e32fe2198ab9c8519a73f1"


def test_empty_distance_is_signed_as_empty_line():
    import hashlib
    import hmac
    fh = hashlib.sha256(SHARP).hexdigest()
    msg = f"{NOW}\nESP32-CAM-A1\n2026-12-05T08:01:02Z\n\n0\n{fh}"
    expected = hmac.new(SECRET.encode(), msg.encode(), hashlib.sha256).hexdigest()
    assert _sig(dist="") == expected
    _verify(dist="")


def test_valid_signature_passes():
    _verify()


def test_uppercase_signature_is_accepted():
    _verify(sig=_sig().upper())


@pytest.mark.parametrize("change", ["device", "cap", "dist", "flash", "frames", "secret"])
def test_tampered_request_is_rejected(change):
    sig = _sig()
    kw = {"device": dict(device="ESP32-CAM-B2"), "cap": dict(cap="2026-12-05T09:00:00Z"),
          "dist": dict(dist="12.0"), "flash": dict(flash="1"),
          "frames": dict(frames=(FLAT,)), "secret": dict(secret="other")}[change]
    with pytest.raises(DeviceAuthError) as e:
        _verify(sig=sig, **kw)
    assert e.value.code == "invalid_signature"


@pytest.mark.parametrize("missing", ["device", "ts", "sig"])
def test_missing_header_is_invalid_signature(missing):
    with pytest.raises(DeviceAuthError) as e:
        verify_request(SECRET, None if missing == "device" else "A1",
                       None if missing == "ts" else str(NOW),
                       None if missing == "sig" else "0" * 64,
                       "2026-12-05T08:01:02Z", "28.4", "0", [SHARP], ReplayCache(),
                           now=NOW)
    assert e.value.code == "invalid_signature"


def test_old_timestamp_is_rejected():
    with pytest.raises(DeviceAuthError) as e:
        _verify(ts=str(NOW - 301))
    assert e.value.code == "timestamp_out_of_range"


def test_replay_is_rejected():
    cache = ReplayCache()
    _verify(cache=cache)
    with pytest.raises(DeviceAuthError) as e:
        _verify(cache=cache, now=NOW + 10)
    assert e.value.code == "replayed_request"


def test_empty_secret_rejects_everything():
    with pytest.raises(DeviceAuthError) as e:
        _verify(secret="")
    assert e.value.code == "device_auth_disabled"


# ---------------------------------------------------------------------------
# quality gate
# ---------------------------------------------------------------------------
def test_only_two_best_frames_are_embedded():
    pipe = FakeScanPipeline([[CENTER]] * 4, [_near(PERSON_A) for _ in range(2)],
                            scores_per_frame=[0.6, 0.95, 0.7, 0.9])
    r = check_frames(pipe, [SHARP] * 4, CFG)
    assert r.status == "accepted" and r.frames_used == 2
    assert pipe.embed_calls == 2 and pipe.embedded_scores == [0.95, 0.9]
    assert abs(float(np.linalg.norm(r.embedding)) - 1.0) < 1e-5
    assert float(r.embedding @ PERSON_A) > 0.8


def test_embed_frame_limit_is_configurable():
    cfg = dataclasses.replace(CFG, max_embed_frames=4)
    pipe = FakeScanPipeline([[CENTER]] * 4, [_near(PERSON_A) for _ in range(4)])
    assert check_frames(pipe, [SHARP] * 4, cfg).frames_used == 4


def test_single_embedded_frame_skips_consistency():
    cfg = dataclasses.replace(CFG, max_embed_frames=1)
    pipe = FakeScanPipeline([[CENTER]] * 2, [_near(PERSON_A), _near(PERSON_B)],
                            scores_per_frame=[0.9, 0.8])
    r = check_frames(pipe, [SHARP] * 2, cfg)
    assert r.status == "accepted" and r.frames_used == 1 and pipe.embed_calls == 1


def test_no_flash_frames_are_preferred():
    pipe = FakeScanPipeline([[CENTER]] * 4, [_near(PERSON_A) for _ in range(2)],
                            scores_per_frame=[0.6, 0.95, 0.7, 0.9])
    r = check_frames(pipe, [SHARP] * 4, CFG, flash="0101")
    assert r.status == "accepted" and r.frames_used == 2
    assert pipe.embedded_scores == [0.7, 0.6]  # frames 1 and 3 (flash 0), best first
    assert [f.index for f in r.faces] == [0, 1, 2, 3]


def test_flash_frames_are_fallback_when_no_flash_frames_fail():
    pipe = FakeScanPipeline([[], [CENTER], [], [CENTER]], [_near(PERSON_A) for _ in range(2)],
                            scores_per_frame=[0.9, 0.8, 0.9, 0.85])
    r = check_frames(pipe, [SHARP] * 4, CFG, flash="0101")
    assert r.status == "accepted" and pipe.embedded_scores == [0.85, 0.8]


def test_bad_frames_are_skipped_if_one_passes():
    pipe = FakeScanPipeline([[], [CENTER], [SMALL], [LEFT, RIGHT]], [_near(PERSON_A)])
    r = check_frames(pipe, [SHARP] * 4, CFG)
    assert r.status == "accepted" and r.frames_used == 1 and pipe.embed_calls == 1


@pytest.mark.parametrize("boxes,frames,reason", [
    ([[]] * 4, [SHARP] * 4, "no_face"),
    ([[LEFT, RIGHT]] * 2, [SHARP] * 2, "multiple_faces"),
    ([[SMALL]] * 2, [SHARP] * 2, "too_far"),
    ([[CENTER]] * 2, [FLAT] * 2, "blurry"),
    ([[]] * 2, [b"not a jpeg", b""], "invalid_image"),
])
def test_retake_reasons_and_no_recognizer(boxes, frames, reason):
    pipe = FakeScanPipeline(boxes)
    r = check_frames(pipe, frames, CFG)
    assert r.status == "retake" and r.reason == reason
    assert pipe.embed_calls == 0


def test_reason_comes_from_frame_that_got_furthest():
    pipe = FakeScanPipeline([[], [], [CENTER]])
    r = check_frames(pipe, [SHARP, SHARP, FLAT], CFG)
    assert r.reason == "blurry"


def test_bad_pose():
    lmk = _landmarks(CENTER).copy()
    lmk[2, 0] += 90  # nose far to the side => large yaw
    pipe = FakeScanPipeline([[CENTER]], landmarks_per_frame=[lmk[None]])
    r = check_frames(pipe, [SHARP], CFG)
    assert r.status == "retake" and r.reason == "bad_pose"


def test_two_people_across_frames_is_inconsistent():
    pipe = FakeScanPipeline([[CENTER]] * 2, [_near(PERSON_A), _near(PERSON_B)])
    r = check_frames(pipe, [SHARP] * 2, CFG)
    assert r.status == "retake" and r.reason == "inconsistent_identity"


# ---------------------------------------------------------------------------
# process_scan + payload
# ---------------------------------------------------------------------------
CAPTURED = datetime(2026, 12, 5, 8, 1, 2, tzinfo=timezone.utc)


def test_accepted_scan_is_identified_and_enqueued():
    repo = FakeRepo(stored={"A": [_near(PERSON_A) for _ in range(3)], "B": [_near(PERSON_B)]})
    outbox, woke = FakeOutbox(), []
    pipe = FakeScanPipeline([[CENTER]] * 2, [_near(PERSON_A) for _ in range(2)])
    r = process_scan(pipe, [SHARP] * 2, "ESP32-CAM-A1", CAPTURED, cfg=CFG, repo=repo,
                     outbox=outbox, on_enqueued=lambda: woke.append(1))
    assert r.status == "accepted" and r.frames_used == 2 and woke == [1]
    p = outbox.rows[r.scan_id]["payload"]
    assert p["scan_id"] == r.scan_id and p["device_id"] == "ESP32-CAM-A1"
    assert p["captured_at"] == "2026-12-05T08:01:02Z"
    assert p["status"] == "match" and p["nim"] == "A" and p["candidates"] == []
    assert p["needs_secondary_verification"] is False
    assert p["model_id"] == "face_recognition/test.onnx" and p["frames_used"] == 2
    assert "embedding" not in p


def test_unregistered_face_is_still_enqueued_as_no_match():
    outbox = FakeOutbox()
    pipe = FakeScanPipeline([[CENTER]], [_near(PERSON_B)])
    r = process_scan(pipe, [SHARP], "A1", CAPTURED, cfg=CFG,
                     repo=FakeRepo(stored={"A": [_near(PERSON_A)]}), outbox=outbox)
    assert r.status == "accepted"
    assert outbox.rows[r.scan_id]["payload"]["status"] == "no_match"


def test_retake_is_not_enqueued():
    outbox = FakeOutbox()
    r = process_scan(FakeScanPipeline([[]]), [SHARP], "A1", CAPTURED, cfg=CFG,
                     repo=FakeRepo(), outbox=outbox)
    assert r.status == "retake" and r.message == "Wajah tidak terlihat" and outbox.rows == {}


def test_ambiguous_needs_secondary_verification():
    res = IdentifyResult("ambiguous", None, 0.6, [Candidate("A", 0.6), Candidate("B", 0.58)],
                         model_id="m")
    p = build_payload("id", "A1", CAPTURED, res, 3)
    assert p["needs_secondary_verification"] is True
    assert p["candidates"] == [{"nim": "A", "similarity": 0.6}, {"nim": "B", "similarity": 0.58}]


# ---------------------------------------------------------------------------
# HTTP endpoint
# ---------------------------------------------------------------------------
@pytest.fixture
def api(monkeypatch):
    outbox = FakeOutbox()
    repo = FakeRepo(stored={"A": [_near(PERSON_A) for _ in range(3)]})
    state = {"pipe": FakeScanPipeline([[CENTER]] * 4, [_near(PERSON_A) for _ in range(4)])}
    monkeypatch.setattr(scans, "settings", dataclasses.replace(scans.settings, device_secret=SECRET))
    monkeypatch.setattr(scans, "replay_cache", ReplayCache())
    monkeypatch.setattr(scans, "get_loaded_pipeline", lambda: state["pipe"])
    monkeypatch.setattr(scans, "process_scan",
                        functools.partial(process_scan, cfg=CFG, repo=repo, outbox=outbox))
    app = FastAPI()
    app.include_router(scans.router)
    return TestClient(app), outbox, state


def _post(client, frames, cap="2026-12-05T08:01:02Z", device="ESP32-CAM-A1", ts=None, sig=None,
          dist="28.4", flash=None):
    import time
    ts = str(int(time.time())) if ts is None else ts
    flash = "01" * (len(frames) // 2) + "0" * (len(frames) % 2) if flash is None else flash
    sig = sign(SECRET, ts, device, cap, dist, flash, frames) if sig is None else sig
    return client.post(
        "/scans",
        data={"captured_at": cap, "distance_cm": dist, "flash": flash},
        files=[("image", (f"frame-{i}.jpg", f, "image/jpeg")) for i, f in enumerate(frames, 1)],
        headers={"X-Device-Id": device, "X-Device-Timestamp": ts, "X-Device-Signature": sig},
    )


def test_api_accepted(api):
    client, outbox, _ = api
    r = _post(client, [SHARP] * 2)
    assert r.status_code == 200
    body = r.json()
    # flash "01": only the no-flash frame is used for recognition
    assert body["status"] == "accepted" and body["frames_used"] == 1
    assert set(body) == {"status", "scan_id", "frames_used"}
    assert outbox.rows[body["scan_id"]]["payload"]["nim"] == "A"


def test_api_retake(api):
    client, _, state = api
    state["pipe"] = FakeScanPipeline([[]])
    r = _post(client, [SHARP])
    assert r.status_code == 200
    assert r.json() == {"status": "retake", "reason": "no_face", "message": "Wajah tidak terlihat"}


def test_api_wrong_signature_is_401(api):
    client, outbox, _ = api
    r = _post(client, [SHARP], sig="0" * 64)
    assert r.status_code == 401 and r.json()["detail"] == "invalid_signature"
    assert outbox.rows == {}


def test_api_replay_is_401(api):
    import time
    client = api[0]
    ts = str(int(time.time()))
    assert _post(client, [SHARP], ts=ts).status_code == 200
    r = _post(client, [SHARP], ts=ts)
    assert r.status_code == 401 and r.json()["detail"] == "replayed_request"


def test_api_too_many_images_is_400(api):
    assert _post(api[0], [SHARP] * 5).status_code == 400


def test_api_bad_captured_at_is_400(api):
    assert _post(api[0], [SHARP], cap="kemarin").status_code == 400
    assert _post(api[0], [SHARP], cap="2026-12-05T08:01:02").status_code == 400  # no timezone


def test_api_empty_distance_is_accepted(api):
    r = _post(api[0], [SHARP], dist="")
    assert r.status_code == 200 and r.json()["status"] == "accepted"


@pytest.mark.parametrize("dist", ["abc", "-3", "28,4", "1e3"])
def test_api_bad_distance_is_400(api, dist):
    assert _post(api[0], [SHARP], dist=dist).status_code == 400


@pytest.mark.parametrize("flash", ["01", "2", "0101", "o"])
def test_api_flash_not_matching_images_is_400(api, flash):
    assert _post(api[0], [SHARP], flash=flash).status_code == 400


def test_api_missing_flash_is_rejected(api):
    import time
    ts = str(int(time.time()))
    r = api[0].post(
        "/scans",
        data={"captured_at": "2026-12-05T08:01:02Z"},
        files=[("image", ("f.jpg", SHARP, "image/jpeg"))],
        headers={"X-Device-Id": "ESP32-CAM-A1", "X-Device-Timestamp": ts,
                 "X-Device-Signature": "0" * 64},
    )
    assert r.status_code == 422


def test_api_old_signature_format_is_401(api):
    """Firmware still signing timestamp/device_id/captured_at/frames_sha256 only."""
    import hashlib
    import hmac
    import time
    ts = str(int(time.time()))
    msg = f"{ts}\nESP32-CAM-A1\n2026-12-05T08:01:02Z\n{hashlib.sha256(SHARP).hexdigest()}"
    old = hmac.new(SECRET.encode(), msg.encode(), hashlib.sha256).hexdigest()
    r = _post(api[0], [SHARP], ts=ts, sig=old, flash="0")
    assert r.status_code == 401 and r.json()["detail"] == "invalid_signature"


def test_api_large_file_is_413(api):
    big = SHARP + b"\0" * (300 * 1024)
    r = _post(api[0], [big])
    assert r.status_code == 413 and r.json()["detail"] == "file_too_large"


def test_api_without_secret_is_503(api, monkeypatch):
    monkeypatch.setattr(scans, "settings", dataclasses.replace(scans.settings, device_secret=""))
    r = _post(api[0], [SHARP])
    assert r.status_code == 503 and r.json()["detail"] == "device_auth_not_configured"


def test_api_database_error_is_503(api, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("Database pool is not initialized")
    monkeypatch.setattr(scans, "process_scan", boom)
    r = _post(api[0], [SHARP])
    assert r.status_code == 503 and r.json()["detail"] == "service_unavailable"


def test_api_models_not_loaded_is_503(api, monkeypatch):
    monkeypatch.setattr(scans, "get_loaded_pipeline", lambda: None)
    assert _post(api[0], [SHARP]).status_code == 503


# ---------------------------------------------------------------------------
# delivery
# ---------------------------------------------------------------------------
def test_retry_schedule():
    assert [delivery.retry_delay(n) for n in range(1, 8)] == [2, 10, 30, 120, 300, 600, 600]


@pytest.mark.parametrize("code,verdict", [
    (200, "delivered"), (201, "delivered"), (204, "delivered"), (409, "delivered"),
    (400, "rejected"), (401, "rejected"), (422, "rejected"),
    (500, "retry"), (502, "retry"), (503, "retry"),
])
def test_classify_status(code, verdict):
    assert delivery.classify_status(code) == verdict


def _worker_with(outbox, verdict, now=None):
    sent: List[Dict] = []

    def sender(payload):
        sent.append(payload)
        return delivery.SendResult(verdict, "HTTP x")
    kw = {"now": now} if now else {}
    return delivery.DeliveryWorker(sender, outbox=outbox, max_age_hours=24, **kw), sent


@pytest.mark.parametrize("verdict,state", [("delivered", "delivered"), ("rejected", "failed")])
def test_worker_final_states(verdict, state):
    outbox = FakeOutbox()
    outbox.enqueue("s1", "A1", CAPTURED, {"scan_id": "s1"})
    worker, sent = _worker_with(outbox, verdict)
    assert worker.process_once() == 1
    assert sent == [{"scan_id": "s1"}] and outbox.rows["s1"]["state"] == state


def test_worker_reschedules_with_backoff():
    outbox = FakeOutbox()
    outbox.enqueue("s1", "A1", CAPTURED, {"scan_id": "s1"})
    outbox.rows["s1"]["attempts"] = 2
    worker, _ = _worker_with(outbox, "retry")
    worker.process_once()
    assert outbox.rows["s1"]["state"] == "pending" and outbox.rows["s1"]["delay"] == 30


def test_worker_gives_up_after_max_age():
    outbox = FakeOutbox()
    outbox.enqueue("s1", "A1", CAPTURED, {"scan_id": "s1"})
    later = outbox.rows["s1"]["created_at"] + timedelta(hours=25)
    worker, sent = _worker_with(outbox, "delivered", now=lambda: later)
    worker.process_once()
    assert sent == [] and outbox.rows["s1"]["state"] == "failed"


def test_http_send_keeps_error_body(monkeypatch):
    import io
    import urllib.error

    def fake_urlopen(req, timeout):
        body = io.BytesIO(b'{"error": {"code": "validation_error",\n "field": "captured_at"}}')
        raise urllib.error.HTTPError(req.full_url, 422, "Unprocessable", {}, body)
    monkeypatch.setattr(delivery.urllib.request, "urlopen", fake_urlopen)
    r = delivery.http_send("https://ws/face-results", "t", {"a": 1}, timeout=1)
    assert r.verdict == "rejected"
    assert r.detail == 'HTTP 422: {"error": {"code": "validation_error", "field": "captured_at"}}'


def test_http_send_never_raises_on_connection_error():
    r = delivery.http_send("http://127.0.0.1:9/face-results", "t", {"a": 1}, timeout=1)
    assert r.verdict == "retry"


# ---------------------------------------------------------------------------
# liveness (report-only)
# ---------------------------------------------------------------------------
from src.scan.liveness import (FaceFrame, LivenessConfig, assess_liveness,  # noqa: E402
                               eye_distance_px)

LCFG = LivenessConfig(focal_px=300.0, eye_cm_min=5.0, eye_cm_max=8.0,
                      flash_min_gain=1.15, flash_max_glare=0.02)
_BOX = np.array(CENTER, dtype=np.float32)
_EYE_PX = float(np.linalg.norm(_landmarks(CENTER)[1] - _landmarks(CENTER)[0]))  # ~62.9 px


def _face_img(level: float, glare: float = 0.0) -> np.ndarray:
    """Textured gray image; ``glare`` = share of the face box set to 255."""
    base = np.clip(RNG.normal(level, 10, (480, 640)), 0, 254).astype(np.uint8)
    if glare:
        x1, y1, x2, y2 = (int(v) for v in CENTER)
        rows = int((y2 - y1) * glare)
        base[y1:y1 + rows, x1:x2] = 255
    return cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)


def _ff(i, img, yaw=0.0, lmk=True):
    return FaceFrame(i, img, _BOX, _landmarks(CENTER) if lmk else None, yaw)


def test_eye_distance_is_corrected_for_yaw():
    lmk = _landmarks(CENTER)
    assert abs(eye_distance_px(lmk) - _EYE_PX) < 1e-6
    assert abs(eye_distance_px(lmk, yaw=60.0) - 2 * _EYE_PX) < 1e-6
    assert abs(eye_distance_px(lmk, yaw=80.0) - 2 * _EYE_PX) < 1e-6  # capped


@pytest.mark.parametrize("dist,verdict", [(30.0, "pass"), (12.0, "fail"), (None, "skipped")])
def test_distance_check(dist, verdict):
    r = assess_liveness([_ff(0, _face_img(80))], "0", dist, LCFG)
    assert r.distance == verdict and r.flash == "skipped"
    if dist == 30.0:
        assert abs(r.eye_cm - _EYE_PX * 30 / 300) < 1e-6  # ~6.3 cm
    assert r.overall == {"pass": "pass", "fail": "fail", "skipped": "unknown"}[verdict]


def test_distance_check_off_without_focal_length():
    r = assess_liveness([_ff(0, _face_img(80))], "0", 30.0,
                        dataclasses.replace(LCFG, focal_px=0))
    assert r.distance == "skipped" and r.eye_px is not None and r.eye_cm is None


def test_distance_check_can_be_switched_off():
    off = dataclasses.replace(LCFG, distance_enabled=False)
    off_img = _face_img(70)
    on_img = np.clip(off_img.astype(np.float32) * 1.7, 0, 254).astype(np.uint8)
    # 12 cm would fail the distance check; switched off it is skipped but still measured
    r = assess_liveness([_ff(0, off_img), _ff(1, on_img)], "01", 12.0, off)
    assert r.distance == "skipped" and r.eye_cm is not None
    assert r.flash == "pass" and r.overall == "pass"


def test_distance_uses_no_flash_frames():
    faces = [_ff(0, _face_img(80)), _ff(1, _face_img(140), lmk=False)]
    r = assess_liveness(faces, "01", 30.0, LCFG)
    assert r.distance == "pass"


def test_real_face_brightens_with_flash():
    off = _face_img(70)
    on = np.clip(off.astype(np.float32) * 1.7, 0, 254).astype(np.uint8)
    r = assess_liveness([_ff(0, off), _ff(1, on)], "01", None, LCFG)
    assert r.flash == "pass" and r.flash_pairs == 1 and r.flash_gain > 1.5
    assert r.flash_glare == 0.0 and r.overall == "pass"


def test_screen_gets_glare_but_no_brightening():
    r = assess_liveness([_ff(0, _face_img(120)), _ff(1, _face_img(120, glare=0.08))],
                        "01", None, LCFG)
    assert r.flash == "fail" and r.flash_gain < 1.15 and r.flash_glare > 0.05
    assert r.overall == "fail"


def test_flash_pairs_need_a_face_in_both_frames():
    off, on = _face_img(70), _face_img(130)
    r = assess_liveness([_ff(0, off), _ff(1, on), _ff(2, off)], "0101", None, LCFG)
    assert r.flash_pairs == 1  # frame 3 has no face
    assert assess_liveness([_ff(0, off), _ff(1, off)], "00", None, LCFG).flash == "skipped"


def test_flash_pairs_work_in_either_order():
    off = _face_img(70)
    on = np.clip(off.astype(np.float32) * 1.7, 0, 254).astype(np.uint8)
    r = assess_liveness([_ff(0, on), _ff(1, off), _ff(2, on), _ff(3, off)], "1010", None, LCFG)
    assert r.flash_pairs == 2 and r.flash == "pass" and r.flash_gain > 1.5


def test_flash_pair_skips_frame_without_face():
    off = _face_img(70)
    on = np.clip(off.astype(np.float32) * 1.7, 0, 254).astype(np.uint8)
    # frame 1 has no face: (0,1) unusable, (1,2) unusable, (2,3) used
    r = assess_liveness([_ff(0, off), _ff(2, off), _ff(3, on)], "0101", None, LCFG)
    assert r.flash_pairs == 1 and r.face_mask == "1011" and r.flash_seq == "0101"
    assert "flash_seq=0101 faces=1011 flash_pairs=1" in r.log_fields()


def test_liveness_fail_still_accepts_and_is_not_sent():
    outbox = FakeOutbox()
    repo = FakeRepo(stored={"A": [_near(PERSON_A) for _ in range(3)]})
    pipe = FakeScanPipeline([[CENTER]] * 2, [_near(PERSON_A)])
    out = process_scan(pipe, [SHARP] * 2, "ESP32-CAM-A1", datetime.now(timezone.utc), cfg=CFG,
                       repo=repo, outbox=outbox, flash="01", distance_cm=12.0,
                       liveness_cfg=LCFG)
    assert out.status == "accepted" and out.liveness.distance == "fail"
    assert "liveness" not in outbox.rows[out.scan_id]["payload"]


def test_api_writes_liveness_log_line(api, caplog):
    import logging
    with caplog.at_level(logging.INFO, logger=scans.logger.name):
        r = _post(api[0], [SHARP] * 2, dist="28.4", flash="01")
    assert r.status_code == 200 and r.json()["status"] == "accepted"
    lines = [m for m in caplog.messages if m.startswith("Liveness scan=")]
    assert len(lines) == 1
    assert "distance_cm=28.4" in lines[0] and "flash_pairs=1" in lines[0]


def test_api_unknown_device_is_403_when_allowlist_set(api, monkeypatch):
    monkeypatch.setattr(scans, "settings",
                        dataclasses.replace(scans.settings, device_ids=("ESP32-CAM-A1",)))
    assert _post(api[0], [SHARP]).status_code == 200
    r = _post(api[0], [SHARP], device="ESP32-CAM-Z9")
    assert r.status_code == 403 and r.json()["detail"] == "unknown_device"
