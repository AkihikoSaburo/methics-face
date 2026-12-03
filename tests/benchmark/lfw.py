"""
Benchmark LFW untuk pipeline methics-face (deteksi -> alignment -> embedding).

Dua mode:
  verify    Protokol resmi LFW: 6000 pasang (3000 sama, 3000 beda) dalam 10 fold.
            Keluaran: akurasi 10-fold, akurasi pada sim_threshold produksi,
            TAR@FAR, EER, AUC, histogram + ROC.
  identify  1:N lewat DATABASE SUNGGUHAN: identitas LFW di-enroll ke Postgres
            (repository.replace_embeddings) dengan NIM "LFW00001" dst., lalu tiap
            foto probe dicocokkan memakai identify() produksi (search_nearest
            pgvector + best_per_nim + decide). Hasil DB dibandingkan dengan
            pencarian numpy exact untuk memastikan query pgvector benar.

Dataset (unduh manual, ekstrak ke --lfw-dir, default bench/lfw):
  bench/lfw/lfw/<Nama>/<Nama>_0001.jpg   (lfw.tgz, foto 250x250 TANPA alignment)
  bench/lfw/pairs.txt

Database untuk mode identify WAJIB database terpisah (mis. methics_face_bench).
Script menolak jalan bila database berisi NIM selain "LFW*", dan menghapus
baris LFW* setelah selesai (kecuali --keep-db).

Contoh:
  python -m tests.benchmark.lfw --mode verify
  python -m tests.benchmark.lfw --mode all \
      --db-url postgresql://methics_face:PASS@localhost:5432/methics_face_bench
  python -m tests.benchmark.lfw --mode verify --backend onnxruntime
  python -m tests.benchmark.lfw --mode verify --rec-model face_recognition/arcface_webface42m.onnx
"""

import argparse
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

NIM_PREFIX = "LFW"
FAR_TARGETS = (1e-3, 1e-2)
SWEEP_THRESHOLDS = tuple(round(t, 2) for t in np.arange(0.25, 0.651, 0.05))


# ============================================================================
# Dataset
# ============================================================================
@dataclass(frozen=True)
class Pair:
    a: str          # path relatif terhadap folder gambar, mis. "Abel_Pacheco/Abel_Pacheco_0001.jpg"
    b: str
    same: bool
    fold: int


def lfw_image(name: str, num: int) -> str:
    return f"{name}/{name}_{num:04d}.jpg"


def parse_pairs(text: str) -> List[Pair]:
    """Parse pairs.txt LFW (baris pertama '10 300', lalu per fold 300 sama + 300 beda)."""
    lines = [ln.split() for ln in text.strip().splitlines()]
    n_folds, n_per = int(lines[0][0]), int(lines[0][1])
    body = lines[1:]
    if len(body) != n_folds * n_per * 2:
        raise ValueError(f"pairs.txt: diharapkan {n_folds * n_per * 2} baris, dapat {len(body)}")
    pairs: List[Pair] = []
    for i, parts in enumerate(body):
        fold = i // (n_per * 2)
        if len(parts) == 3:
            name, n1, n2 = parts
            pairs.append(Pair(lfw_image(name, int(n1)), lfw_image(name, int(n2)), True, fold))
        elif len(parts) == 4:
            name1, n1, name2, n2 = parts
            pairs.append(Pair(lfw_image(name1, int(n1)), lfw_image(name2, int(n2)), False, fold))
        else:
            raise ValueError(f"pairs.txt baris {i + 2} tidak dikenal: {parts}")
    return pairs


def find_image_root(lfw_dir: Path) -> Path:
    if (lfw_dir / "lfw").is_dir():
        return lfw_dir / "lfw"
    if lfw_dir.is_dir() and any(lfw_dir.glob("*/*.jpg")):
        return lfw_dir
    raise FileNotFoundError(f"Folder gambar LFW tidak ditemukan di {lfw_dir} (harapkan {lfw_dir}/lfw/<Nama>/)")


# ============================================================================
# Metrik (numpy murni, bisa dites tanpa model)
# ============================================================================
def accuracy_at(sims: np.ndarray, labels: np.ndarray, thr: float) -> float:
    return float(np.mean((sims >= thr) == labels))


def best_threshold(sims: np.ndarray, labels: np.ndarray) -> float:
    cands = np.unique(np.concatenate([sims, [sims.min() - 1e-6, sims.max() + 1e-6]]))
    accs = [accuracy_at(sims, labels, t) for t in cands]
    return float(cands[int(np.argmax(accs))])


def kfold_accuracy(sims: np.ndarray, labels: np.ndarray, folds: np.ndarray) -> Dict[str, Any]:
    """Protokol LFW: threshold dicari di 9 fold, diuji di fold sisanya."""
    accs, thrs = [], []
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        thr = best_threshold(sims[train], labels[train])
        thrs.append(thr)
        accs.append(accuracy_at(sims[test], labels[test], thr))
    return {
        "mean": float(np.mean(accs)),
        "std": float(np.std(accs)),
        "per_fold": [round(a, 4) for a in accs],
        "threshold_mean": float(np.mean(thrs)),
    }


def roc_points(sims: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(far, tar, thresholds) untuk semua threshold unik, threshold menurun."""
    thr = np.unique(sims)[::-1]
    pos, neg = sims[labels], sims[~labels]
    tar = np.array([(pos >= t).mean() for t in thr])
    far = np.array([(neg >= t).mean() for t in thr])
    return np.concatenate([[0.0], far, [1.0]]), np.concatenate([[0.0], tar, [1.0]]), thr


def tar_at_far(sims: np.ndarray, labels: np.ndarray, far_target: float) -> Dict[str, float]:
    """TAR pada threshold terkecil yang FAR-nya masih <= target."""
    neg = np.sort(sims[~labels])[::-1]
    n_allowed = int(np.floor(far_target * len(neg)))
    thr = float(neg[n_allowed]) + 1e-9 if n_allowed < len(neg) else float(neg[-1])
    return {
        "threshold": thr,
        "tar": float((sims[labels] >= thr).mean()),
        "far": float((sims[~labels] >= thr).mean()),
        "impostor_pairs_allowed": n_allowed,
    }


def eer(sims: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    far, tar, thr = roc_points(sims, labels)
    frr = 1 - tar[1:-1]
    i = int(np.argmin(np.abs(far[1:-1] - frr)))
    return {"eer": float((far[1:-1][i] + frr[i]) / 2), "threshold": float(thr[i])}


def auc(sims: np.ndarray, labels: np.ndarray) -> float:
    far, tar, _ = roc_points(sims, labels)
    return float(np.sum(np.diff(far) * (tar[1:] + tar[:-1]) / 2))


# ============================================================================
# Embedding + cache
# ============================================================================
class EmbeddingCache:
    """Embedding per gambar, disimpan ke .npz supaya rerun / ganti mode cepat."""

    def __init__(self, path: Path):
        self.path = path
        self.data: Dict[str, Dict[str, Any]] = {}
        if path.exists():
            z = np.load(path, allow_pickle=False)
            for k, e, s, sf, c in zip(z["keys"], z["embs"], z["status"], z["strict_ok"], z["conf"]):
                self.data[str(k)] = {"emb": e, "status": str(s), "strict_ok": bool(sf), "conf": float(c)}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(self.data)
        np.savez(
            self.path,
            keys=np.array(keys),
            embs=np.stack([self.data[k]["emb"] for k in keys]).astype(np.float32),
            status=np.array([self.data[k]["status"] for k in keys]),
            strict_ok=np.array([self.data[k]["strict_ok"] for k in keys]),
            conf=np.array([self.data[k]["conf"] for k in keys], dtype=np.float32),
        )


def embed_image(pipe: Any, img_bgr: np.ndarray) -> Dict[str, Any]:
    """
    status (sama dengan produksi): ok | ambiguous | no_face.
    Untuk verifikasi tetap dibuat embedding cadangan: wajah paling dekat pusat
    (ambiguous) atau crop tengah (no_face), praktik umum benchmark LFW.
    """
    from src.face.pipeline import _landmark_at

    h, w = img_bgr.shape[:2]
    boxes, scores, lms = pipe.detect(img_bgr)
    if len(boxes) == 0:
        box = np.array([w * 0.27, h * 0.27, w * 0.73, h * 0.73], dtype=np.float32)
        face = pipe.embed_face(img_bgr, box, 0.0, None)
        return {"emb": face["embedding"], "status": "no_face", "strict_ok": False, "conf": 0.0}

    sel = pipe.select_primary(img_bgr, boxes, scores)
    if sel.status == "ok":
        i = sel.index
    else:
        centers = (boxes[:, :2] + boxes[:, 2:4]) / 2
        i = int(np.argmin(np.linalg.norm(centers - np.array([w / 2, h / 2]), axis=1)))
    face = pipe.embed_face(img_bgr, boxes[i], scores[i], _landmark_at(lms, i))
    return {
        "emb": np.asarray(face["embedding"], dtype=np.float32),
        "status": sel.status,
        "strict_ok": sel.status == "ok",
        "conf": float(scores[i]),
    }


def ensure_embeddings(pipe: Any, cache: EmbeddingCache, img_root: Path, rels: Sequence[str]) -> None:
    import cv2

    todo = [r for r in dict.fromkeys(rels) if r not in cache.data]
    if not todo:
        return
    print(f"Menghitung embedding {len(todo)} gambar (cache: {cache.path})...")
    t0 = time.perf_counter()
    for n, rel in enumerate(todo, 1):
        img = cv2.imread(str(img_root / rel))
        if img is None:
            raise FileNotFoundError(img_root / rel)
        cache.data[rel] = embed_image(pipe, img)
        if n % 500 == 0 or n == len(todo):
            dt = time.perf_counter() - t0
            print(f"  {n}/{len(todo)}  ({dt / n * 1000:.0f} ms/gambar)")
            cache.save()


def status_counts(cache: EmbeddingCache, rels: Sequence[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in dict.fromkeys(rels):
        s = cache.data[r]["status"]
        out[s] = out.get(s, 0) + 1
    return out


# ============================================================================
# Mode verify
# ============================================================================
def run_verify(pairs: List[Pair], cache: EmbeddingCache, prod_thr: float) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    e1 = np.stack([cache.data[p.a]["emb"] for p in pairs])
    e2 = np.stack([cache.data[p.b]["emb"] for p in pairs])
    sims = np.sum(e1 * e2, axis=1)
    labels = np.array([p.same for p in pairs])
    folds = np.array([p.fold for p in pairs])
    strict = np.array([cache.data[p.a]["strict_ok"] and cache.data[p.b]["strict_ok"] for p in pairs])

    report = {
        "pairs": len(pairs),
        "pairs_with_fallback_face": int((~strict).sum()),
        "image_status": status_counts(cache, [p.a for p in pairs] + [p.b for p in pairs]),
        "kfold_accuracy": kfold_accuracy(sims, labels, folds),
        "production_threshold": {
            "threshold": prod_thr,
            "accuracy": accuracy_at(sims, labels, prod_thr),
            "tar": float((sims[labels] >= prod_thr).mean()),
            "far": float((sims[~labels] >= prod_thr).mean()),
        },
        "tar_at_far": {f"{f:g}": tar_at_far(sims, labels, f) for f in FAR_TARGETS},
        "eer": eer(sims, labels),
        "auc": auc(sims, labels),
        "score_stats": {
            "genuine_mean": float(sims[labels].mean()),
            "genuine_p05": float(np.percentile(sims[labels], 5)),
            "impostor_mean": float(sims[~labels].mean()),
            "impostor_p99": float(np.percentile(sims[~labels], 99)),
        },
    }
    return report, sims, labels


def print_verify(r: Dict[str, Any]) -> None:
    k, p = r["kfold_accuracy"], r["production_threshold"]
    print("\n=== VERIFIKASI 1:1 (protokol LFW, 6000 pasang) ===")
    print(f"Akurasi 10-fold        : {k['mean'] * 100:.2f}% ± {k['std'] * 100:.2f}  (threshold rata-rata {k['threshold_mean']:.3f})")
    print(f"Pada sim_threshold {p['threshold']:.2f} : akurasi {p['accuracy'] * 100:.2f}%, TAR {p['tar'] * 100:.2f}%, FAR {p['far'] * 100:.2f}%")
    for f, v in r["tar_at_far"].items():
        print(f"TAR @ FAR={f:<6}       : {v['tar'] * 100:.2f}%  (threshold {v['threshold']:.3f}, {v['impostor_pairs_allowed']} pasang impostor boleh lolos)")
    print(f"EER                    : {r['eer']['eer'] * 100:.2f}%  (threshold {r['eer']['threshold']:.3f})")
    print(f"AUC                    : {r['auc']:.5f}")
    s = r["score_stats"]
    print(f"Skor genuine  mean {s['genuine_mean']:.3f} | p5 {s['genuine_p05']:.3f}")
    print(f"Skor impostor mean {s['impostor_mean']:.3f} | p99 {s['impostor_p99']:.3f}")
    print(f"Status gambar          : {r['image_status']}  -> {r['pairs_with_fallback_face']} pasang memakai wajah cadangan")


# ============================================================================
# Mode identify (database sungguhan)
# ============================================================================
@dataclass
class IdentifySplit:
    gallery: Dict[str, List[str]]          # nim -> gambar gallery
    known_probes: List[Tuple[str, str]]    # (gambar, nim benar)
    unknown_probes: List[str]
    nim_to_name: Dict[str, str]


def build_identify_split(
    img_root: Path, gallery_size: int, unknown_frac: float, max_probes: int,
    max_singles: int, seed: int,
) -> IdentifySplit:
    rng = random.Random(seed)
    people = {
        d.name: sorted(f"{d.name}/{f.name}" for f in d.iterdir() if f.suffix.lower() == ".jpg")
        for d in sorted(img_root.iterdir()) if d.is_dir()
    }
    multi = sorted(n for n, imgs in people.items() if len(imgs) > gallery_size)
    singles = sorted(n for n, imgs in people.items() if len(imgs) <= gallery_size)
    unknown_ids = set(rng.sample(multi, int(round(len(multi) * unknown_frac))))

    gallery: Dict[str, List[str]] = {}
    known: List[Tuple[str, str]] = []
    nim_to_name: Dict[str, str] = {}
    for i, name in enumerate(n for n in multi if n not in unknown_ids):
        nim = f"{NIM_PREFIX}{i + 1:05d}"
        nim_to_name[nim] = name
        imgs = people[name]
        gallery[nim] = imgs[:gallery_size]
        probes = imgs[gallery_size:]
        known.extend((p, nim) for p in rng.sample(probes, min(max_probes, len(probes))))

    unknown: List[str] = []
    for name in sorted(unknown_ids):
        unknown.extend(rng.sample(people[name], min(max_probes, len(people[name]))))
    for name in rng.sample(singles, min(max_singles, len(singles))):
        unknown.extend(people[name])
    return IdentifySplit(gallery, known, unknown, nim_to_name)


class _CachedPipeline:
    """Pengganti pipeline untuk identify(): pakai embedding dari cache, tanpa inferensi ulang."""

    def __init__(self, model_id: str, sim_threshold: float):
        self.rec_model_id = model_id
        self.sim_threshold = sim_threshold
        self.next: Optional[Dict[str, Any]] = None

    def process_primary_face(self, img_bgr: Any, conf_threshold: Optional[float] = None) -> Any:
        from types import SimpleNamespace

        e = self.next
        if not e["strict_ok"]:
            return SimpleNamespace(status=e["status"], face=None)
        return SimpleNamespace(status="ok", face={"embedding": e["emb"], "confidence": e["conf"]})


class _RecordingRepo:
    """Meneruskan ke repository asli sambil mencatat hasil + latensi search_nearest."""

    def __init__(self, inner: Any):
        self.inner = inner
        self.last: List[Tuple[str, float]] = []
        self.times_ms: List[float] = []

    def search_nearest(self, query: np.ndarray, model_id: str, k: int) -> List[Tuple[str, float]]:
        t0 = time.perf_counter()
        self.last = self.inner.search_nearest(query, model_id, k)
        self.times_ms.append((time.perf_counter() - t0) * 1000)
        return self.last

    def get_twin_members(self, nim: str) -> List[str]:
        return self.inner.get_twin_members(nim)


def _connect_bench_db(db_url: str) -> Any:
    from src.config import settings
    from src.db import pool

    if settings.database_url != db_url:
        sys.exit("DIBATALKAN: --db-url tidak terpakai (src.config sudah di-import sebelum DATABASE_URL di-set).")
    pool.init_pool()
    with pool.get_pool().connection() as conn:
        n_other = conn.execute(
            "SELECT count(*) FROM face_subject WHERE nim NOT LIKE %s", (NIM_PREFIX + "%",)
        ).fetchone()[0]
    if n_other:
        pool.close_pool()
        sys.exit(
            f"DIBATALKAN: database berisi {n_other} NIM non-LFW. Mode identify hanya boleh "
            "memakai database benchmark terpisah, jangan database produksi."
        )
    return pool


def _delete_lfw_rows(pool: Any) -> int:
    with pool.get_pool().connection() as conn:
        return conn.execute(
            "DELETE FROM face_subject WHERE nim LIKE %s", (NIM_PREFIX + "%",)
        ).rowcount


def run_identify(
    split: IdentifySplit, cache: EmbeddingCache, model_id: str, sim_threshold: float,
    db_url: str, keep_db: bool,
) -> Dict[str, Any]:
    from src.config import settings
    from src.db import repository
    from src.db.repository import EmbeddingItem
    from src.enrollment.service import best_per_nim
    from src.identification.service import MultipleFacesError, NoFaceError, identify

    pool = _connect_bench_db(db_url)
    try:
        removed = _delete_lfw_rows(pool)
        if removed:
            print(f"Menghapus {removed} NIM LFW sisa run sebelumnya.")

        # --- Enroll: hanya gambar gallery yang lolos seleksi wajah (seperti /register).
        print(f"Enroll {len(split.gallery)} identitas ke database...")
        g_nims, g_embs = [], []
        skipped = 0
        for nim, imgs in split.gallery.items():
            items = [EmbeddingItem(cache.data[r]["emb"]) for r in imgs if cache.data[r]["strict_ok"]]
            if not items:
                skipped += 1
                continue
            repository.replace_embeddings(nim, model_id, items)
            for it in items:
                g_nims.append(nim)
                g_embs.append(it.embedding)
        enrolled = set(g_nims)
        G = np.stack(g_embs)
        known = [(p, nim) for p, nim in split.known_probes if nim in enrolled]

        # --- Probe lewat identify() produksi.
        cpipe = _CachedPipeline(model_id, sim_threshold)
        repo = _RecordingRepo(repository)
        top_k = settings.identify_top_k
        rows: List[Dict[str, Any]] = []
        db_mismatch, max_sim_diff = 0, 0.0
        probes = [(p, nim) for p, nim in known] + [(p, None) for p in split.unknown_probes]
        print(f"Identify {len(probes)} probe ({len(known)} terdaftar, {len(split.unknown_probes)} unknown)...")
        for n, (rel, truth) in enumerate(probes, 1):
            entry = cache.data[rel]
            cpipe.next = entry
            repo.last = []
            row: Dict[str, Any] = {"img": rel, "truth": truth}
            try:
                res = identify(cpipe, None, repo=repo, top_k=top_k)
                row.update(status=res.status, nim=res.nim, sim=res.similarity,
                           candidates=[c.nim for c in res.candidates])
            except NoFaceError:
                row.update(status="error_no_face")
            except MultipleFacesError:
                row.update(status="error_multi_face")

            if repo.last:
                ranked = sorted(best_per_nim(repo.last, set()).items(), key=lambda x: -x[1])
                row["top1_nim"], row["top1_sim"] = ranked[0]
                # Cek konsistensi pgvector vs numpy exact search.
                s = G @ entry["emb"]
                j = int(np.argmax(s))
                if g_nims[j] != ranked[0][0] and abs(float(s[j]) - ranked[0][1]) > 1e-4:
                    db_mismatch += 1
                max_sim_diff = max(max_sim_diff, abs(float(s[j]) - ranked[0][1]))
            rows.append(row)
            if n % 1000 == 0:
                print(f"  {n}/{len(probes)}")

        report = summarize_identify(rows, sim_threshold)
        report["setup"] = {
            "enrolled_identities": len(enrolled),
            "gallery_embeddings": len(g_nims),
            "gallery_skipped_no_clean_face": skipped,
            "top_k": top_k,
            "margin": settings.identify_margin,
        }
        report["database"] = {
            "top1_mismatch_vs_numpy": db_mismatch,
            "max_top1_similarity_diff": max_sim_diff,
            "query_ms_mean": float(np.mean(repo.times_ms)) if repo.times_ms else None,
            "query_ms_p95": float(np.percentile(repo.times_ms, 95)) if repo.times_ms else None,
            "queries": len(repo.times_ms),
        }
        report["errors_sample"] = [
            {**r, "truth_name": split.nim_to_name.get(r["truth"]), "pred_name": split.nim_to_name.get(r.get("nim"))}
            for r in rows if r["truth"] and r.get("status") == "match" and r.get("nim") != r["truth"]
        ][:20]
        # Unknown yang lolos: di LFW sering foto orang yang sama dengan nama lain (label noise).
        report["unknown_matches_sample"] = [
            {**r, "pred_name": split.nim_to_name.get(r.get("nim"))}
            for r in rows if not r["truth"] and r.get("status") == "match"
        ][:20]
        return report
    finally:
        if not keep_db:
            print(f"Membersihkan {_delete_lfw_rows(pool)} NIM LFW dari database benchmark.")
        pool.close_pool()


def summarize_identify(rows: List[Dict[str, Any]], thr: float) -> Dict[str, Any]:
    def frac(cond: Any, sub: List[Dict[str, Any]]) -> float:
        return float(np.mean([bool(cond(r)) for r in sub])) if sub else 0.0

    kn = [r for r in rows if r["truth"]]
    un = [r for r in rows if not r["truth"]]
    searched_kn = [r for r in kn if "top1_nim" in r]

    out: Dict[str, Any] = {
        "known": {
            "n": len(kn),
            "rank1_ignoring_threshold": frac(lambda r: r["top1_nim"] == r["truth"], searched_kn),
            "match_correct": frac(lambda r: r.get("status") == "match" and r["nim"] == r["truth"], kn),
            "match_WRONG_person": frac(lambda r: r.get("status") == "match" and r["nim"] != r["truth"], kn),
            "ambiguous": frac(lambda r: r.get("status") == "ambiguous", kn),
            "ambiguous_truth_in_candidates": frac(
                lambda r: r.get("status") == "ambiguous" and r["truth"] in r["candidates"], kn),
            "no_match_FNIR": frac(lambda r: r.get("status") == "no_match", kn),
            "rejected_no_or_multi_face": frac(lambda r: str(r.get("status")).startswith("error"), kn),
        },
        "unknown": {
            "n": len(un),
            "no_match_correct_reject": frac(lambda r: r.get("status") == "no_match", un),
            "match_FPIR": frac(lambda r: r.get("status") == "match", un),
            "ambiguous": frac(lambda r: r.get("status") == "ambiguous", un),
            "rejected_no_or_multi_face": frac(lambda r: str(r.get("status")).startswith("error"), un),
        },
    }
    # Sweep threshold (hanya threshold, tanpa margin) dari skor top-1 DB.
    sweep = []
    un_s = [r for r in un if "top1_sim" in r]
    for t in sorted(set(SWEEP_THRESHOLDS) | {round(thr, 3)}):
        sweep.append({
            "threshold": t,
            "known_TPIR": frac(lambda r: r["top1_sim"] >= t and r["top1_nim"] == r["truth"], searched_kn),
            "known_wrong": frac(lambda r: r["top1_sim"] >= t and r["top1_nim"] != r["truth"], searched_kn),
            "unknown_FPIR": frac(lambda r: r["top1_sim"] >= t, un_s),
        })
    out["threshold_sweep"] = sweep
    return out


def print_identify(r: Dict[str, Any], thr: float) -> None:
    s, k, u, d = r["setup"], r["known"], r["unknown"], r["database"]
    pct = lambda x: f"{x * 100:6.2f}%"
    print("\n=== IDENTIFIKASI 1:N (lewat database + identify() produksi) ===")
    print(f"Gallery: {s['enrolled_identities']} identitas, {s['gallery_embeddings']} embedding "
          f"(threshold {thr:.2f}, margin {s['margin']}, top_k {s['top_k']})")
    print(f"\nProbe TERDAFTAR (n={k['n']})")
    print(f"  Rank-1 (abaikan threshold) : {pct(k['rank1_ignoring_threshold'])}")
    print(f"  match benar                : {pct(k['match_correct'])}")
    print(f"  match SALAH ORANG          : {pct(k['match_WRONG_person'])}   <- paling berbahaya")
    print(f"  ambiguous                  : {pct(k['ambiguous'])}  (yang benar ada di kandidat: {pct(k['ambiguous_truth_in_candidates'])})")
    print(f"  no_match (FNIR)            : {pct(k['no_match_FNIR'])}")
    print(f"  ditolak (no/multi face)    : {pct(k['rejected_no_or_multi_face'])}")
    print(f"\nProbe UNKNOWN / tidak terdaftar (n={u['n']})")
    print(f"  no_match (benar ditolak)   : {pct(u['no_match_correct_reject'])}")
    print(f"  match (FPIR, salah terima) : {pct(u['match_FPIR'])}   <- paling berbahaya")
    print(f"  ambiguous                  : {pct(u['ambiguous'])}")
    print(f"  ditolak (no/multi face)    : {pct(u['rejected_no_or_multi_face'])}")
    print("\nSweep threshold (top-1, tanpa margin):")
    print("  thr    TPIR     salah-orang  FPIR-unknown")
    for row in r["threshold_sweep"]:
        mark = "  <- sekarang" if abs(row["threshold"] - thr) < 1e-9 else ""
        print(f"  {row['threshold']:.2f}  {pct(row['known_TPIR'])}  {pct(row['known_wrong'])}     {pct(row['unknown_FPIR'])}{mark}")
    ok = "OK" if d["top1_mismatch_vs_numpy"] == 0 else "BEDA!"
    print(f"\nDatabase: {d['queries']} query, {d['query_ms_mean']:.1f} ms rata-rata, p95 {d['query_ms_p95']:.1f} ms")
    print(f"  Konsistensi pgvector vs numpy: {ok} (mismatch top-1 {d['top1_mismatch_vs_numpy']}, "
          f"selisih skor maks {d['max_top1_similarity_diff']:.2e})")


# ============================================================================
# Plot (opsional, butuh matplotlib)
# ============================================================================
def save_plots(out_prefix: Path, sims: np.ndarray, labels: np.ndarray, prod_thr: float) -> List[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib tidak terpasang, grafik dilewati)")
        return []
    paths = []
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(-0.3, 1.0, 66)
    ax.hist(sims[labels], bins=bins, alpha=0.6, label="genuine (orang sama)")
    ax.hist(sims[~labels], bins=bins, alpha=0.6, label="impostor (orang beda)")
    ax.axvline(prod_thr, color="k", ls="--", label=f"sim_threshold {prod_thr:.2f}")
    ax.set_xlabel("cosine similarity"); ax.set_ylabel("jumlah pasang"); ax.legend()
    ax.set_title("LFW: distribusi skor")
    p = out_prefix.with_name(out_prefix.name + "_hist.png"); fig.tight_layout(); fig.savefig(p, dpi=120); paths.append(p)
    plt.close(fig)

    far, tar, _ = roc_points(sims, labels)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(np.maximum(far, 1e-4), tar)
    ax.set_xscale("log"); ax.set_xlim(1e-4, 1); ax.set_xlabel("FAR"); ax.set_ylabel("TAR")
    ax.set_title(f"LFW ROC (AUC {auc(sims, labels):.4f})"); ax.grid(True, which="both", alpha=0.3)
    p = out_prefix.with_name(out_prefix.name + "_roc.png"); fig.tight_layout(); fig.savefig(p, dpi=120); paths.append(p)
    plt.close(fig)
    return paths


# ============================================================================
# Main
# ============================================================================
def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Benchmark LFW (verifikasi 1:1 + identifikasi 1:N via database).")
    ap.add_argument("--mode", choices=["verify", "identify", "all"], default="verify")
    ap.add_argument("--lfw-dir", type=Path, default=ROOT / "bench" / "lfw")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "bench" / "results")
    ap.add_argument("--backend", choices=["auto", "openvino", "onnxruntime"], default=None)
    ap.add_argument("--det-model", default=None, help="default: DET_MODEL_PATH")
    ap.add_argument("--rec-model", default=None, help="default: REC_MODEL_PATH")
    ap.add_argument("--threshold", type=float, default=None, help="default: sim_threshold model")
    ap.add_argument("--db-url", default=None, help="WAJIB untuk identify: database benchmark terpisah")
    ap.add_argument("--keep-db", action="store_true", help="jangan hapus NIM LFW setelah selesai")
    ap.add_argument("--gallery-size", type=int, default=1, help="foto per identitas yang di-enroll")
    ap.add_argument("--unknown-frac", type=float, default=0.1, help="porsi identitas multi-foto yang dijadikan unknown")
    ap.add_argument("--max-probes", type=int, default=5, help="probe maksimum per identitas")
    ap.add_argument("--max-singles", type=int, default=1000, help="identitas 1-foto tambahan sebagai unknown")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    if args.mode in ("identify", "all") and not args.db_url:
        ap.error("--db-url wajib untuk mode identify (pakai database benchmark terpisah, bukan produksi)")
    # Settings adalah frozen dataclass yang dibaca dari env saat import,
    # jadi override harus di-set sebelum import src.*.
    if args.backend:
        os.environ["INFERENCE_BACKEND"] = args.backend
    if args.db_url:
        os.environ["DATABASE_URL"] = args.db_url

    sys.path.insert(0, str(ROOT))
    from src.face.pipeline import FacePipeline

    img_root = find_image_root(args.lfw_dir)
    pipe = FacePipeline(det_model_path=args.det_model, rec_model_path=args.rec_model)
    thr = pipe.sim_threshold if args.threshold is None else args.threshold
    runtime = pipe.runtime
    tag = re.sub(r"[^A-Za-z0-9]+", "_", f"{Path(pipe.det_model_id).stem}__{Path(pipe.rec_model_id).stem}__{runtime['face_recognition']}")
    print(f"Detektor : {pipe.det_model_id} ({runtime['face_detection']})")
    print(f"Recognizer: {pipe.rec_model_id} ({runtime['face_recognition']}), sim_threshold {thr}")

    cache = EmbeddingCache(ROOT / "bench" / "cache" / f"lfw__{tag}.npz")
    report: Dict[str, Any] = {
        "dataset": "LFW", "det_model": pipe.det_model_id, "rec_model": pipe.rec_model_id,
        "runtime": runtime, "sim_threshold": thr, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    stamp = time.strftime("%Y%m%d-%H%M%S")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_prefix = args.out_dir / f"lfw_{tag}_{stamp}"

    if args.mode in ("verify", "all"):
        pairs_file = args.lfw_dir / "pairs.txt"
        pairs = parse_pairs(pairs_file.read_text())
        ensure_embeddings(pipe, cache, img_root, [p.a for p in pairs] + [p.b for p in pairs])
        cache.save()
        report["verify"], sims, labels = run_verify(pairs, cache, thr)
        print_verify(report["verify"])
        report["verify"]["plots"] = [str(p) for p in save_plots(out_prefix, sims, labels, thr)]

    if args.mode in ("identify", "all"):
        split = build_identify_split(img_root, args.gallery_size, args.unknown_frac,
                                     args.max_probes, args.max_singles, args.seed)
        rels = [r for imgs in split.gallery.values() for r in imgs] + [p for p, _ in split.known_probes] + split.unknown_probes
        ensure_embeddings(pipe, cache, img_root, rels)
        cache.save()
        report["identify"] = run_identify(split, cache, pipe.rec_model_id, thr, args.db_url, args.keep_db)
        report["identify"]["split"] = {k: getattr(args, k) for k in ("gallery_size", "unknown_frac", "max_probes", "max_singles", "seed")}
        print_identify(report["identify"], thr)

    out_json = out_prefix.with_suffix(".json")
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nLaporan: {out_json}")


if __name__ == "__main__":
    main()
