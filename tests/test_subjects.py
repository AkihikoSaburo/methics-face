"""Tests for /subjects/{nim} and the /health database field (fake repo, no DB/models)."""

from datetime import datetime, timezone
from typing import Dict, List, Optional

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.deps import verify_token
from app.routers import subjects, system

ACTIVE = "face_recognition/arcface_r50_fp16.onnx"
NOW = datetime(2026, 12, 2, tzinfo=timezone.utc)


class FakeSubjectRepo:
    """In-memory stand-in for src.db.repository (subjects + twin groups)."""

    def __init__(self) -> None:
        self.subjects: Dict[str, Dict] = {}
        self.groups: Dict[str, Optional[int]] = {}
        self.alive = True

    def add(self, nim: str, embeddings: Dict[str, int], group: Optional[int] = None) -> None:
        self.subjects[nim] = {"nim": nim, "embeddings": embeddings,
                              "enrolled_at": NOW, "updated_at": NOW}
        self.groups[nim] = group

    def _members(self, group: Optional[int]) -> List[str]:
        return sorted(n for n, g in self.groups.items() if g is not None and g == group)

    def get_subject(self, nim: str) -> Optional[Dict]:
        if nim not in self.subjects:
            return None
        twins = [n for n in self._members(self.groups[nim]) if n != nim]
        return {**self.subjects[nim], "twin_nims": twins}

    def delete_subject(self, nim: str) -> Optional[List[str]]:
        if nim not in self.subjects:
            return None
        del self.subjects[nim]
        group = self.groups.pop(nim)
        rest = self._members(group) if group is not None else []
        if len(rest) == 1:
            self.groups[rest[0]] = None
            return rest
        return []

    def ping(self) -> bool:
        return self.alive


class FakePipeline:
    rec_model_id = ACTIVE
    det_model_path = "face_detection/scrfd_2.5g_bnkps.onnx"
    rec_model_path = ACTIVE
    runtime = {"face_detection": "openvino:CPU", "face_recognition": "openvino:CPU"}


@pytest.fixture
def repo(monkeypatch) -> FakeSubjectRepo:
    fake = FakeSubjectRepo()
    monkeypatch.setattr(subjects, "repository", fake)
    monkeypatch.setattr(system, "repository", fake)
    monkeypatch.setattr(subjects, "get_loaded_pipeline", lambda: FakePipeline())
    monkeypatch.setattr(system, "get_loaded_pipeline", lambda: FakePipeline())
    return fake


@pytest.fixture
def client(repo) -> TestClient:
    app = FastAPI()
    app.include_router(system.router)
    app.include_router(subjects.router)
    app.dependency_overrides[verify_token] = lambda: "test"
    return TestClient(app)


def test_get_subject(client, repo):
    repo.add("A1", {ACTIVE: 8, "face_recognition/old.onnx": 5})
    r = client.get("/subjects/A1")
    assert r.status_code == 200
    body = r.json()
    assert body["nim"] == "A1" and body["twin_nims"] == []
    assert body["embeddings"] == {ACTIVE: 8, "face_recognition/old.onnx": 5}
    assert body["active_model_id"] == ACTIVE and body["enrolled_for_active_model"] is True
    assert "embedding" not in str(body).replace("embeddings", "")  # never vectors


def test_get_subject_enrolled_with_other_model_only(client, repo):
    repo.add("A1", {"face_recognition/old.onnx": 5})
    assert client.get("/subjects/A1").json()["enrolled_for_active_model"] is False


def test_get_subject_shows_twins(client, repo):
    repo.add("A1", {ACTIVE: 8}, group=1)
    repo.add("A2", {ACTIVE: 8}, group=1)
    assert client.get("/subjects/A1").json()["twin_nims"] == ["A2"]


def test_get_unknown_subject_is_404(client):
    assert client.get("/subjects/NOPE").status_code == 404


def test_invalid_nim_is_422(client):
    assert client.get("/subjects/" + "x" * 21).status_code == 422
    assert client.delete("/subjects/a%20b").status_code == 422


def test_delete_subject(client, repo):
    repo.add("A1", {ACTIVE: 8})
    r = client.delete("/subjects/A1")
    assert r.status_code == 200
    assert r.json() == {"nim": "A1", "deleted": True, "twin_group_dissolved": []}
    assert client.get("/subjects/A1").status_code == 404
    assert client.delete("/subjects/A1").status_code == 404


def test_delete_twin_dissolves_pair(client, repo):
    repo.add("A1", {ACTIVE: 8}, group=1)
    repo.add("A2", {ACTIVE: 8}, group=1)
    assert client.delete("/subjects/A1").json()["twin_group_dissolved"] == ["A2"]
    assert client.get("/subjects/A2").json()["twin_nims"] == []


def test_delete_one_of_three_keeps_group(client, repo):
    for n in ("A1", "A2", "A3"):
        repo.add(n, {ACTIVE: 8}, group=1)
    assert client.delete("/subjects/A1").json()["twin_group_dissolved"] == []
    assert client.get("/subjects/A2").json()["twin_nims"] == ["A3"]


@pytest.mark.parametrize("alive,expected", [(True, "ok"), (False, "unreachable")])
def test_health_database_field(client, repo, alive, expected):
    repo.alive = alive
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["database"] == expected
    assert r.json()["status"] == "ok"  # status reflects models only
