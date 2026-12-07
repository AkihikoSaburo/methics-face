"""Tests for POST /devices/ping (HMAC auth, allowlist, last_seen; no PostgreSQL)."""

import dataclasses
import time
from datetime import datetime, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routers import devices
from src.scan.auth import ReplayCache, sign, sign_ping

SECRET = "0123456789abcdef" * 4


@pytest.fixture
def ping(monkeypatch):
    seen = {}
    monkeypatch.setattr(devices, "settings",
                        dataclasses.replace(devices.settings, device_secret=SECRET, device_ids=()))
    monkeypatch.setattr(devices, "replay_cache", ReplayCache())
    monkeypatch.setattr(devices.devices_repo, "touch_last_seen",
                        lambda d, t: seen.__setitem__(d, t))
    app = FastAPI()
    app.include_router(devices.router)
    client = TestClient(app)

    def call(device="ESP32-CAM-A1", ts=None, sig=None, headers=None):
        ts = str(int(time.time())) if ts is None else ts
        sig = sign_ping(SECRET, ts, device) if sig is None else sig
        h = {"X-Device-Id": device, "X-Device-Timestamp": ts, "X-Device-Signature": sig}
        return client.post("/devices/ping", headers=h if headers is None else headers)

    return call, seen, monkeypatch


def test_ping_string_to_sign():
    import hashlib
    import hmac
    expected = hmac.new(SECRET.encode(), b"1796457662\nESP32-CAM-A1\nping",
                        hashlib.sha256).hexdigest()
    assert sign_ping(SECRET, "1796457662", "ESP32-CAM-A1") == expected


def test_ping_ok_stores_last_seen(ping):
    call, seen, _ = ping
    r = call()
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["device_id"] == "ESP32-CAM-A1"
    assert body["message"] == "Perangkat berhasil terhubung dan status aktif."
    last = datetime.fromisoformat(body["last_seen"].replace("Z", "+00:00"))
    assert body["last_seen"].endswith("Z") and seen["ESP32-CAM-A1"] == last
    assert abs((datetime.now(timezone.utc) - last).total_seconds()) < 5


@pytest.mark.parametrize("kind,code", [
    ("wrong_sig", "invalid_signature"),
    ("no_headers", "invalid_signature"),
    ("old_clock", "timestamp_out_of_range"),
    ("scan_sig", "invalid_signature"),
])
def test_ping_auth_errors_are_401(ping, kind, code):
    call, seen, _ = ping
    ts = str(int(time.time()))
    r = {
        "wrong_sig": lambda: call(sig="0" * 64),
        "no_headers": lambda: call(headers={}),
        "old_clock": lambda: call(ts=str(int(time.time()) - 400)),
        # a /scans signature must not work as a ping signature
        "scan_sig": lambda: call(ts=ts, sig=sign(SECRET, ts, "ESP32-CAM-A1", "", "", "", [])),
    }[kind]()
    assert r.status_code == 401
    assert r.json()["error"]["code"] == code and r.json()["error"]["message"]
    assert seen == {}


def test_ping_replay_is_401(ping):
    call = ping[0]
    ts = str(int(time.time()))
    assert call(ts=ts).status_code == 200
    r = call(ts=ts)
    assert r.status_code == 401 and r.json()["error"]["code"] == "replayed_request"


def test_ping_without_secret_is_401(ping):
    call, _, mp = ping
    mp.setattr(devices, "settings", dataclasses.replace(devices.settings, device_secret=""))
    r = call()
    assert r.status_code == 401 and r.json()["error"]["code"] == "device_auth_not_configured"


def test_ping_unknown_device_is_403(ping):
    call, seen, mp = ping
    mp.setattr(devices, "settings",
               dataclasses.replace(devices.settings, device_ids=("ESP32-CAM-A1",)))
    assert call().status_code == 200
    r = call(device="ESP32-CAM-Z9")
    assert r.status_code == 403
    assert r.json() == {"error": {"code": "unknown_device", "message": "Perangkat tidak terdaftar."}}
    assert "ESP32-CAM-Z9" not in seen


def test_ping_database_error_is_500(ping):
    call, _, mp = ping

    def boom(*a):
        raise RuntimeError("Database pool is not initialized")
    mp.setattr(devices.devices_repo, "touch_last_seen", boom)
    r = call()
    assert r.status_code == 500 and r.json()["error"]["code"] == "database_error"
