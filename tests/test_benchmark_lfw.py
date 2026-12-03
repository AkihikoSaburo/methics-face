"""Tes logika benchmark LFW (parser pairs.txt, metrik, split 1:N, ringkasan) tanpa model/DB."""

from pathlib import Path

import numpy as np
import pytest

from tests.benchmark import lfw


def test_parse_pairs_folds_and_paths():
    text = "2 1\nA 1 2\nA 1 B 3\nC 4 5\nD 1 E 2\n"
    pairs = lfw.parse_pairs(text)
    assert [p.same for p in pairs] == [True, False, True, False]
    assert [p.fold for p in pairs] == [0, 0, 1, 1]
    assert pairs[0].a == "A/A_0001.jpg" and pairs[0].b == "A/A_0002.jpg"
    assert pairs[1].b == "B/B_0003.jpg"


def test_parse_pairs_rejects_wrong_count():
    with pytest.raises(ValueError):
        lfw.parse_pairs("1 2\nA 1 2\n")


def test_perfectly_separable_scores():
    sims = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.0])
    labels = np.array([True, True, True, False, False, False])
    assert lfw.auc(sims, labels) == pytest.approx(1.0)
    assert lfw.eer(sims, labels)["eer"] == pytest.approx(0.0)
    assert lfw.accuracy_at(sims, labels, 0.5) == 1.0
    t = lfw.tar_at_far(sims, labels, 0.01)
    assert t["tar"] == 1.0 and t["far"] == 0.0


def test_kfold_uses_threshold_from_other_folds():
    rng = np.random.default_rng(0)
    labels = np.tile([True, False], 100)
    sims = np.where(labels, rng.normal(0.7, 0.1, 200), rng.normal(0.1, 0.1, 200))
    folds = np.repeat(np.arange(10), 20)
    k = lfw.kfold_accuracy(sims, labels, folds)
    assert k["mean"] > 0.97 and len(k["per_fold"]) == 10
    assert 0.2 < k["threshold_mean"] < 0.6


def test_tar_at_far_allows_exact_impostor_count():
    neg = np.linspace(0.0, 0.5, 1000)
    sims = np.concatenate([np.full(10, 0.9), neg])
    labels = np.concatenate([np.ones(10, bool), np.zeros(1000, bool)])
    t = lfw.tar_at_far(sims, labels, 1e-2)
    assert t["impostor_pairs_allowed"] == 10
    assert t["far"] <= 0.01


def _make_lfw(tmp_path: Path, counts):
    for name, n in counts.items():
        d = tmp_path / name
        d.mkdir()
        for i in range(1, n + 1):
            (d / f"{name}_{i:04d}.jpg").write_bytes(b"")
    return tmp_path


def test_identify_split_has_no_leakage(tmp_path):
    root = _make_lfw(tmp_path, {f"P{i}": 4 for i in range(20)} | {f"S{i}": 1 for i in range(5)})
    s = lfw.build_identify_split(root, gallery_size=1, unknown_frac=0.1, max_probes=2, max_singles=3, seed=1)
    assert len(s.gallery) == 18
    gallery_imgs = {r for imgs in s.gallery.values() for r in imgs}
    probe_imgs = {p for p, _ in s.known_probes}
    assert not gallery_imgs & probe_imgs
    enrolled_names = set(s.nim_to_name.values())
    assert all(p.split("/")[0] not in enrolled_names for p in s.unknown_probes)
    assert sum(1 for p in s.unknown_probes if p.startswith("S")) == 3
    assert all(nim.startswith(lfw.NIM_PREFIX) and len(nim) <= 20 for nim in s.gallery)


def test_summarize_identify_counts():
    rows = [
        {"truth": "LFW1", "status": "match", "nim": "LFW1", "top1_nim": "LFW1", "top1_sim": 0.7, "candidates": []},
        {"truth": "LFW2", "status": "match", "nim": "LFW3", "top1_nim": "LFW3", "top1_sim": 0.5, "candidates": []},
        {"truth": "LFW4", "status": "no_match", "nim": None, "top1_nim": "LFW4", "top1_sim": 0.3, "candidates": []},
        {"truth": "LFW5", "status": "error_no_face"},
        {"truth": None, "status": "no_match", "nim": None, "top1_nim": "LFW1", "top1_sim": 0.2, "candidates": []},
        {"truth": None, "status": "match", "nim": "LFW2", "top1_nim": "LFW2", "top1_sim": 0.6, "candidates": []},
    ]
    r = lfw.summarize_identify(rows, 0.45)
    k, u = r["known"], r["unknown"]
    assert k["n"] == 4 and u["n"] == 2
    assert k["rank1_ignoring_threshold"] == pytest.approx(2 / 3)
    assert k["match_correct"] == 0.25 and k["match_WRONG_person"] == 0.25
    assert k["no_match_FNIR"] == 0.25 and k["rejected_no_or_multi_face"] == 0.25
    assert u["match_FPIR"] == 0.5 and u["no_match_correct_reject"] == 0.5
    at = next(x for x in r["threshold_sweep"] if x["threshold"] == 0.45)
    assert at["known_TPIR"] == pytest.approx(1 / 3) and at["unknown_FPIR"] == 0.5
