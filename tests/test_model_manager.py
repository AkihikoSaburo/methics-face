"""Regression tests: model paths must map back to their models_config.json entry."""

import json

from src.inference.model_manager import ModelManager

REC_ID = "face_recognition/custom_rec.onnx"


def _manager(tmp_path) -> ModelManager:
    cfg = tmp_path / "models_config.json"
    cfg.write_text(json.dumps({
        "models": {REC_ID: {"name": "Custom", "norm_type": "custom_norm", "sim_threshold": 0.31}},
    }))
    models = tmp_path / "models"
    (models / "face_recognition").mkdir(parents=True)
    (models / REC_ID).write_bytes(b"")
    return ModelManager(config_path=str(cfg), models_dir=str(models))


def test_absolute_path_inside_models_dir_uses_config(tmp_path):
    mgr = _manager(tmp_path)
    abs_path = str((tmp_path / "models" / REC_ID).resolve())  # what ensure_model() returns
    assert mgr.resolve_model_id(abs_path) == REC_ID
    cfg = mgr.get_model_config(abs_path, category="face_recognition")
    assert cfg["norm_type"] == "custom_norm" and cfg["sim_threshold"] == 0.31


def test_ensure_model_roundtrip(tmp_path):
    mgr = _manager(tmp_path)
    path = mgr.ensure_model(REC_ID, category="face_recognition")
    assert mgr.resolve_model_id(path) == REC_ID


def test_path_outside_models_dir_is_unchanged(tmp_path):
    mgr = _manager(tmp_path)
    outside = tmp_path / "elsewhere.onnx"
    outside.write_bytes(b"")
    assert mgr.resolve_model_id(str(outside)) == str(outside)
