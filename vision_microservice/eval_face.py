"""Offline face recognition evaluation harness and latency benchmarker.

Strictly local / zero-cloud: evaluates enrolled `known_faces/`, `unknown_faces/`,
and optional local benchmark pair datasets (LFW/CFP-FP/AgeDB-30) without leaking
any biometric data externally.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from vision_microservice.face_engine import (  # noqa: E402
    FaceEngine,
    _load_image_exif_bgr,
    estimate_arcface_affine,
)


def _cosine_metrics(
    templates: Dict[str, List[np.ndarray]],
) -> Dict[str, Any]:
    """Compute leave-one-out 1:N identification and pairwise intra/inter stats."""
    names = sorted(templates.keys())
    intra_scores: List[float] = []
    inter_scores: List[float] = []
    per_person: Dict[str, Dict[str, float]] = {}

    for i, n1 in enumerate(names):
        vecs = templates[n1]
        p_intra: List[float] = []
        for a in range(len(vecs)):
            for b in range(a + 1, len(vecs)):
                sim = float(np.dot(vecs[a], vecs[b]))
                intra_scores.append(sim)
                p_intra.append(sim)
        if p_intra:
            per_person[n1] = {
                "count": float(len(vecs)),
                "intra_min": round(float(min(p_intra)), 4),
                "intra_mean": round(float(np.mean(p_intra)), 4),
                "intra_max": round(float(max(p_intra)), 4),
            }
        else:
            per_person[n1] = {"count": float(len(vecs))}

        for n2 in names[i + 1 :]:
            for v1 in vecs:
                for v2 in templates[n2]:
                    inter_scores.append(float(np.dot(v1, v2)))

    # Leave-one-out Rank-1 accuracy & worst-margin
    loo_total = 0
    loo_correct = 0
    loo_margins: List[float] = []
    for target in names:
        vecs = templates[target]
        if len(vecs) < 2:
            continue
        for idx, query in enumerate(vecs):
            best_name = ""
            best_sim = -2.0
            best_impostor = -2.0
            target_sim = -2.0
            for cand in names:
                c_vecs = [v for j, v in enumerate(templates[cand]) if not (cand == target and j == idx)]
                if not c_vecs:
                    continue
                sim = max(float(np.dot(query, v)) for v in c_vecs)
                if sim > best_sim:
                    best_sim = sim
                    best_name = cand
                if cand == target:
                    target_sim = sim
                elif sim > best_impostor:
                    best_impostor = sim
            loo_total += 1
            if best_name == target:
                loo_correct += 1
            if best_impostor > -1.5:
                loo_margins.append(target_sim - best_impostor)

    # ROC-style summary (genuine = intra, impostor = inter)
    tar_at_far: Dict[str, Optional[float]] = {}
    eer: Optional[float] = None
    auc: Optional[float] = None
    if intra_scores and inter_scores:
        gen = np.asarray(intra_scores, dtype=np.float64)
        imp = np.asarray(inter_scores, dtype=np.float64)
        imp_sorted = np.sort(imp)
        for far_label, far_val in (("1e-2", 0.01), ("1e-3", 0.001), ("1e-4", 0.0001)):
            # Threshold where fraction of impostors >= thr is <= far_val
            if len(imp_sorted) >= int(round(1.0 / far_val)):
                thr = float(np.quantile(imp_sorted, 1.0 - far_val))
            else:
                thr = float(imp_sorted[-1]) + 1e-6
            tar_at_far[far_label] = round(float(np.mean(gen >= thr)), 4)

        # Exact pairwise ROC-AUC (Mann-Whitney U) & EER on fine threshold grid
        auc = round(float(np.mean(gen[:, None] > imp[None, :]) + 0.5 * np.mean(gen[:, None] == imp[None, :])), 6)
        thresholds = np.linspace(-0.2, 1.0, 1201)
        fars = np.array([np.mean(imp >= t) for t in thresholds])
        frrs = np.array([np.mean(gen < t) for t in thresholds])
        idx_eer = int(np.argmin(np.abs(fars - frrs)))
        eer = round(float(0.5 * (fars[idx_eer] + frrs[idx_eer])), 4)

    return {
        "people_count": len(names),
        "templates_count": sum(len(v) for v in templates.values()),
        "per_person": per_person,
        "intra_min": round(float(min(intra_scores)), 4) if intra_scores else None,
        "intra_mean": round(float(np.mean(intra_scores)), 4) if intra_scores else None,
        "inter_max": round(float(max(inter_scores)), 4) if inter_scores else None,
        "inter_mean": round(float(np.mean(inter_scores)), 4) if inter_scores else None,
        "separation_gap": (
            round(float(min(intra_scores) - max(inter_scores)), 4)
            if (intra_scores and inter_scores)
            else None
        ),
        "loo_rank1": round(loo_correct / max(1, loo_total), 4) if loo_total else None,
        "loo_total": loo_total,
        "loo_min_margin": round(float(min(loo_margins)), 4) if loo_margins else None,
        "tar_at_far": tar_at_far,
        "eer": eer,
        "roc_auc": auc,
    }


def _benchmark_latency(
    engine: FaceEngine, sample_img_path: str, iterations: int = 10
) -> Dict[str, float]:
    """Measure p50/p95 detection and embedding latency on a 1280x720 frame."""
    assert engine.detector is not None and engine.embedder is not None
    bgr = _load_image_exif_bgr(sample_img_path, max_dim=1280)
    frame720 = cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)

    # Warmup
    dets, kpss = engine.detector.detect(frame720, score_threshold=0.40, target_width=640)
    if len(dets) == 0:
        padded = cv2.copyMakeBorder(
            frame720, 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=(128, 128, 128)
        )
        dets, kpss = engine.detector.detect(padded, score_threshold=0.25, target_width=640)
        src = padded
    else:
        src = frame720

    det_times: List[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        engine.detector.detect(frame720, score_threshold=0.45, target_width=640)
        det_times.append((time.perf_counter() - t0) * 1000.0)

    rec_times: List[float] = []
    if len(dets) > 0:
        mat = estimate_arcface_affine(kpss[0])
        if mat is not None:
            aligned = cv2.warpAffine(src, mat, (112, 112), borderValue=0.0)
            engine.embedder.embed_aligned(aligned, flip_tta=False)
            for _ in range(iterations):
                t0 = time.perf_counter()
                engine.embedder.embed_aligned(aligned, flip_tta=False)
                rec_times.append((time.perf_counter() - t0) * 1000.0)

    def _stats(vals: List[float]) -> Tuple[float, float]:
        if not vals:
            return 0.0, 0.0
        return round(float(np.percentile(vals, 50)), 2), round(float(np.percentile(vals, 95)), 2)

    det_p50, det_p95 = _stats(det_times)
    rec_p50, rec_p95 = _stats(rec_times)
    return {
        "det_p50_ms": det_p50,
        "det_p95_ms": det_p95,
        "rec_p50_ms": rec_p50,
        "rec_p95_ms": rec_p95,
        "total_p50_ms": round(det_p50 + rec_p50, 2),
    }


def _evaluate_unknowns(engine: FaceEngine, unknown_dir: str) -> Dict[str, Any]:
    if not os.path.isdir(unknown_dir):
        return {"count": 0}
    valid_exts = (".jpg", ".jpeg", ".png", ".webp")
    files = sorted(
        os.path.join(unknown_dir, f)
        for f in os.listdir(unknown_dir)
        if f.lower().endswith(valid_exts)
    )
    max_sims: List[float] = []
    false_accepts = 0
    unreadable_or_no_face = 0
    for fpath in files:
        bgr = _load_image_exif_bgr(fpath, max_dim=1280)
        info = engine.inspect_bgr_for_enrollment(bgr, compute_embedding=True)
        if info.embedding is None:
            unreadable_or_no_face += 1
            continue
        name, sim, _ = engine.match_embedding(info.embedding)
        max_sims.append(float(sim))
        if name != "Unknown":
            false_accepts += 1
    return {
        "count": len(files),
        "no_face_count": unreadable_or_no_face,
        "false_accepts_at_thr": false_accepts,
        "max_sim_to_known": round(float(max(max_sims)), 4) if max_sims else None,
        "mean_sim_to_known": round(float(np.mean(max_sims)), 4) if max_sims else None,
    }


def _evaluate_pairs_dir(
    engine: FaceEngine, pairs_file: str, images_root: str
) -> Dict[str, Any]:
    """Optional standard verification pair evaluation (tab/space-separated: img1 img2 label)."""
    sims: List[float] = []
    labels: List[int] = []
    skipped = 0
    with open(pairs_file, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            p1 = os.path.join(images_root, parts[0])
            p2 = os.path.join(images_root, parts[1])
            lbl = int(parts[2])
            if not (os.path.isfile(p1) and os.path.isfile(p2)):
                skipped += 1
                continue
            e1 = engine._encode_enrollment_image(p1)
            e2 = engine._encode_enrollment_image(p2)
            if e1 is None or e2 is None:
                skipped += 1
                continue
            sims.append(float(np.dot(e1, e2)))
            labels.append(lbl)

    if not sims:
        return {"evaluated": 0, "skipped": skipped}

    s_arr = np.asarray(sims, dtype=np.float64)
    y_arr = np.asarray(labels, dtype=np.int32)
    thresholds = np.linspace(-0.2, 1.0, 601)
    best_acc = 0.0
    best_thr = 0.0
    for thr in thresholds:
        acc = float(np.mean((s_arr >= thr) == (y_arr == 1)))
        if acc > best_acc:
            best_acc = acc
            best_thr = float(thr)
    return {
        "evaluated": len(sims),
        "skipped": skipped,
        "best_accuracy": round(best_acc, 4),
        "best_threshold": round(best_thr, 4),
    }


def run_evaluation(
    models_dir: str,
    known_dir: str,
    unknown_dir: str,
    threshold: float = 0.40,
    iterations: int = 10,
    pairs_file: Optional[str] = None,
    pairs_root: Optional[str] = None,
    extra_engine_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        kwargs = dict(extra_engine_kwargs or {})
        engine = FaceEngine(
            models_dir=models_dir,
            known_faces_dir=known_dir,
            unknown_faces_dir=unknown_dir,
            db_path=os.path.join(tmp, "eval_cache.db"),
            similarity_threshold=threshold,
            **kwargs,
        )
        try:
            engine.max_unknown_files = 0
            engine.load()

            metrics = _cosine_metrics(engine.person_templates)
            unknown_metrics = _evaluate_unknowns(engine, unknown_dir)

            # Pick largest enrolled reference photo so latency measures both detect & embed reliably
            sample_path: Optional[str] = None
            best_area = -1
            for entry in engine.list_enrolled_people():
                for fp in entry["files"]:
                    im = cv2.imread(fp)
                    if im is not None:
                        area = im.shape[0] * im.shape[1]
                        if area > best_area:
                            best_area = area
                            sample_path = fp
            latency = (
                _benchmark_latency(engine, sample_path, iterations=iterations)
                if sample_path
                else {}
            )

            result: Dict[str, Any] = {
                "backend": engine.backend_name,
                "similarity_threshold": engine.similarity_threshold,
                "gallery": metrics,
                "unknowns": unknown_metrics,
                "latency": latency,
            }
            if pairs_file and pairs_root:
                result["pairs"] = _evaluate_pairs_dir(engine, pairs_file, pairs_root)
            return result
        finally:
            engine.close()


def main() -> None:
    base = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Offline face recognition evaluator")
    parser.add_argument("--models-dir", default=os.path.join(base, "models"))
    parser.add_argument("--known-dir", default=os.path.join(base, "known_faces"))
    parser.add_argument("--unknown-dir", default=os.path.join(base, "unknown_faces"))
    parser.add_argument("--threshold", type=float, default=0.40)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--pairs-file", default=None)
    parser.add_argument("--pairs-root", default=None)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    report = run_evaluation(
        models_dir=args.models_dir,
        known_dir=args.known_dir,
        unknown_dir=args.unknown_dir,
        threshold=args.threshold,
        iterations=args.iterations,
        pairs_file=args.pairs_file,
        pairs_root=args.pairs_root,
    )
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as fh:
            fh.write(rendered + "\n")


if __name__ == "__main__":
    main()
