import os
import shutil
import tempfile
import unittest

import cv2
import numpy as np

from vision_microservice.face_engine import (
    FaceEmbeddingCacheDB,
    FaceEngine,
    assess_face_quality,
    sanitize_person_name,
    similarity_to_confidence,
)


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


class TestFaceEngine(unittest.TestCase):
    def test_similarity_to_confidence_is_monotonic_without_cliff(self):
        vals = [similarity_to_confidence(s, 0.40) for s in [0.10, 0.30, 0.39, 0.40, 0.50, 0.65, 0.80]]
        self.assertEqual(vals, sorted(vals))
        self.assertLessEqual(vals[3] - vals[2], 5)
        self.assertGreaterEqual(vals[-1], 98)

    def test_sqlite_cache_roundtrip_and_prune(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = FaceEmbeddingCacheDB(os.path.join(tmp, "test.db"))
            try:
                vec = _unit_vec(42)
                vec2 = _unit_vec(43)
                db.put_embedding("a.jpg", "Alice", "sha1", "arcface_w600k_r50", vec, quality=0.8)
                # Multi-model composite PK stores both models independently for same filepath
                db.put_embedding("a.jpg", "Alice", "sha1", "lvface_b", vec2, quality=0.9)
                loaded = db.get_embedding("a.jpg", "Alice", "sha1", "arcface_w600k_r50")
                loaded2 = db.get_embedding("a.jpg", "Alice", "sha1", "lvface_b")
                self.assertIsNotNone(loaded)
                self.assertIsNotNone(loaded2)
                self.assertAlmostEqual(float(np.dot(vec, loaded)), 1.0, places=5)
                self.assertAlmostEqual(float(np.dot(vec2, loaded2)), 1.0, places=5)
                self.assertIsNone(db.get_embedding("a.jpg", "Alice", "sha_changed", "arcface_w600k_r50"))
                db.prune_missing(set(), "arcface_w600k_r50")
                self.assertIsNone(db.get_embedding("a.jpg", "Alice", "sha1", "arcface_w600k_r50"))
                self.assertIsNotNone(db.get_embedding("a.jpg", "Alice", "sha1", "lvface_b"))

                # Persistent unknown-face embedding cache roundtrip & missing-file prune
                unk_path = os.path.join(tmp, "unk_1.jpg")
                with open(unk_path, "wb") as f:
                    f.write(b"fake")
                unk_vec = _unit_vec(99)
                db.put_unknown_embedding(unk_path, "arcface_w600k_r50", unk_vec, sharpness=85.0)
                loaded_unk = db.load_unknown_embeddings("arcface_w600k_r50")
                self.assertEqual(len(loaded_unk), 1)
                self.assertAlmostEqual(float(np.dot(unk_vec, loaded_unk[0])), 1.0, places=5)
                os.remove(unk_path)
                self.assertEqual(db.load_unknown_embeddings("arcface_w600k_r50"), [])
            finally:
                db.close()

    def test_sqlite_legacy_single_pk_migration(self):
        import sqlite3

        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "legacy.db")
            conn = sqlite3.connect(db_path)
            conn.execute(
                """
                CREATE TABLE face_embeddings_cache (
                    filepath TEXT PRIMARY KEY,
                    person_name TEXT NOT NULL,
                    file_sha256 TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            vec = _unit_vec(11)
            conn.execute(
                "INSERT INTO face_embeddings_cache VALUES (?, ?, ?, ?, ?, ?)",
                ("old.jpg", "Bob", "sha_old", "arcface_w600k_r50", vec.tobytes(), 1.0),
            )
            conn.commit()
            conn.close()

            db = FaceEmbeddingCacheDB(db_path)
            try:
                loaded = db.get_embedding("old.jpg", "Bob", "sha_old", "arcface_w600k_r50")
                self.assertIsNotNone(loaded)
                self.assertAlmostEqual(float(np.dot(vec, loaded)), 1.0, places=5)
                db.put_embedding("old.jpg", "Bob", "sha_old", "lvface_b", _unit_vec(12))
                self.assertIsNotNone(db.get_embedding("old.jpg", "Bob", "sha_old", "arcface_w600k_r50"))
                self.assertIsNotNone(db.get_embedding("old.jpg", "Bob", "sha_old", "lvface_b"))
            finally:
                db.close()

    def test_umeyama_alignment_is_exact_under_similarity_transform(self):
        from vision_microservice.face_engine import ARCFACE_DST, estimate_arcface_affine

        # Build exact scaled+rotated+translated landmarks from ARCFACE_DST
        theta = np.deg2rad(18.0)
        scale = 1.8
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        src = (scale * (ARCFACE_DST @ rot.T)) + np.array([120.0, 65.0])
        mat = estimate_arcface_affine(src)
        self.assertIsNotNone(mat)
        ones = np.ones((5, 1), dtype=np.float32)
        projected = (np.hstack([src, ones]) @ mat.T).astype(np.float32)
        max_err = float(np.max(np.abs(projected - ARCFACE_DST)))
        self.assertLess(max_err, 0.05)

    def test_raw_frame_used_for_embedding_and_track_pooling_resets_on_switch(self):
        from vision_microservice.face_engine import _FaceTrack

        class _FakeDet:
            def detect(self, frame, score_threshold=0.45, target_width=640):
                det = np.array([[100.0, 100.0, 220.0, 220.0, 0.95]], dtype=np.float32)
                kps = np.array([[[130.0, 140.0], [190.0, 140.0], [160.0, 165.0], [135.0, 195.0], [185.0, 195.0]]], dtype=np.float32)
                return det, kps

        seen_means = []

        class _FakeEmb:
            def embed_aligned(self, crop, flip_tta=False):
                seen_means.append(float(np.mean(crop)))
                return _unit_vec(7)

        with tempfile.TemporaryDirectory() as tmp:
            fe = FaceEngine(tmp, tmp, tmp, os.path.join(tmp, "v.db"), enable_fiqa=False, enable_headpose=False)
            fe.detector = _FakeDet()
            fe.embedder = _FakeEmb()
            fe.person_templates = {"Alice": [_unit_vec(7)]}
            fe.person_centroids = {"Alice": _unit_vec(7)}

            enhanced = np.full((320, 320, 3), 210, dtype=np.uint8)
            raw = np.full((320, 320, 3), 100, dtype=np.uint8)
            fe.process_frame(enhanced, raw_bgr=raw)
            self.assertTrue(seen_means)
            # Raw crop mean (~100 inside warped mask) must be far below enhanced (~210)
            self.assertLess(seen_means[0], 130.0)

            # Verify ID-switch guard clears pooled history when embedding flips sharply
            trk = _FaceTrack(track_id=1, box=(0, 0, 10, 10))
            v1 = _unit_vec(1)
            v2 = -v1
            fe._pool_track_embedding(trk, v1, 0.9)
            self.assertEqual(len(trk.pooled_history), 1)
            fe._pool_track_embedding(trk, v2, 0.9)
            self.assertEqual(len(trk.pooled_history), 1)
            self.assertAlmostEqual(float(np.dot(trk.pooled_history[0][0], v2)), 1.0, places=5)
            fe.close()

    def test_match_embedding_ambiguity_margin_rejects_ties(self):
        with tempfile.TemporaryDirectory() as tmp:
            fe = FaceEngine(
                models_dir=tmp,
                known_faces_dir=tmp,
                unknown_faces_dir=tmp,
                db_path=os.path.join(tmp, "v.db"),
                similarity_threshold=0.40,
                ambiguity_margin=0.07,
            )
            base_a = _unit_vec(1)
            base_b = _unit_vec(2)
            fe.person_templates = {"Alice": [base_a], "Bob": [base_b]}
            fe.person_centroids = {"Alice": base_a, "Bob": base_b}
            try:
                # Query halfway between Alice and Bob -> rejected due to ambiguity margin
                mid = base_a + base_b
                mid /= np.linalg.norm(mid)
                name, _, _ = fe.match_embedding(mid)
                self.assertEqual(name, "Unknown")

                # Query clearly aligned with Alice -> accepted
                name_a, sim_a, conf_a = fe.match_embedding(base_a)
                self.assertEqual(name_a, "Alice")
                self.assertGreater(sim_a, 0.95)
                self.assertEqual(conf_a, 100)
            finally:
                fe.close()

    def test_quality_gate_rejects_blur_and_tiny_crops(self):
        blurry = np.full((120, 120, 3), 120, dtype=np.uint8)
        kps = np.array([[40, 40], [80, 40], [60, 60], [45, 85], [75, 85]], dtype=np.float32)
        acc, hq, _ = assess_face_quality(blurry, (10, 10, 110, 110), kps)
        self.assertFalse(acc)
        self.assertFalse(hq)

    def test_empirical_known_and_unknown_separation_when_assets_present(self):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        det_path = os.path.join(base, "models", "face", "det_10g.onnx")
        known_dir = os.path.join(base, "known_faces")
        if not (os.path.exists(det_path) and os.path.isdir(known_dir)):
            self.skipTest("Local face models or known_faces fixtures not present.")

        with tempfile.TemporaryDirectory() as tmp:
            fe = FaceEngine(
                models_dir=os.path.join(base, "models"),
                known_faces_dir=known_dir,
                unknown_faces_dir=tmp,
                db_path=os.path.join(tmp, "cache.db"),
                similarity_threshold=0.40,
            )
            fe.max_unknown_files = 0
            try:
                fe.load()
                if not fe.person_templates:
                    self.skipTest("No enrolled reference images found in known_faces.")

                # Verify enrolled photos match their own person cleanly (with padding for tight crops)
                for person_entry in fe.list_enrolled_people():
                    expected_name = person_entry["name"]
                    for fpath in person_entry["files"]:
                        bgr = cv2.imread(fpath)
                        if bgr is None:
                            continue
                        res = fe.process_frame(bgr)
                        if not res:
                            padded = cv2.copyMakeBorder(
                                bgr, 120, 120, 120, 120, cv2.BORDER_CONSTANT, value=(128, 128, 128)
                            )
                            res = fe.process_frame(padded)
                        fe.reset_tracking()
                        self.assertTrue(len(res) >= 1, f"Expected face detection in {fpath}")
                        primary = max(res, key=lambda r: (r.box[2] - r.box[0]) * (r.box[3] - r.box[1]))
                        self.assertEqual(primary.name, expected_name, f"Misidentified {fpath}")
                        self.assertGreater(primary.similarity, 0.70)

                # Verify synthetic unrelated embeddings do not false-match any enrolled person
                rng = np.random.default_rng(12345)
                for idx in range(5):
                    noise_vec = rng.standard_normal(512).astype(np.float32)
                    noise_vec /= np.linalg.norm(noise_vec)
                    match_name, _, _ = fe.match_embedding(noise_vec)
                    self.assertEqual(match_name, "Unknown", f"False match on random vector {idx}")
            finally:
                fe.close()

    def test_sanitize_person_name_validation(self):
        self.assertEqual(sanitize_person_name("  Alice   Smith "), "Alice Smith")
        for bad in ("", "   ", ".", "..", "Unknown", "unknown", "a/b", "a\\b", "foo:bar"):
            with self.assertRaises(ValueError):
                sanitize_person_name(bad)

    def test_roi_fallback_runs_for_uncovered_second_person_without_double_aging(self):
        calls = []

        class _MultiDet:
            def detect(self, frame, score_threshold=0.45, target_width=640):
                calls.append((frame.shape[1], frame.shape[0], target_width))
                if target_width == 640:
                    # Only close person detected on full frame
                    d = np.array([[50.0, 50.0, 150.0, 150.0, 0.9]], dtype=np.float32)
                    k = np.array([[[80.0, 80.0], [120.0, 80.0], [100.0, 100.0], [85.0, 125.0], [115.0, 125.0]]], dtype=np.float32)
                    return d, k
                # ROI fallback finds distant second person inside cropped ROI
                d = np.array([[20.0, 20.0, 80.0, 80.0, 0.85]], dtype=np.float32)
                k = np.array([[[35.0, 40.0], [65.0, 40.0], [50.0, 55.0], [38.0, 68.0], [62.0, 68.0]]], dtype=np.float32)
                return d, k

            def _nms_merge(self, scores, bboxes, kpss, score_threshold):
                return np.hstack([bboxes, scores[:, None]]), kpss

        with tempfile.TemporaryDirectory() as tmp:
            fe = FaceEngine(tmp, tmp, tmp, os.path.join(tmp, "v.db"), enable_fiqa=False, enable_headpose=False)
            fe.detector = _MultiDet()
            try:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                pre = fe.detect_full_frame(frame)
                dets, _ = fe.detect_faces_with_roi(
                    frame,
                    person_boxes=[(40, 40, 200, 360), (420, 60, 580, 380)],
                    existing_dets=pre[0],
                    existing_kpss=pre[1],
                )
                self.assertEqual(len(dets), 2)
                # Full-frame 640 pass happened strictly ONCE, plus 1 ROI pass for uncovered person
                self.assertEqual(len(calls), 2)
            finally:
                fe.close()

    def test_unknown_clustering_and_dynamic_diversity_eviction(self):
        from vision_microservice.face_engine import _cluster_embeddings

        a1 = _unit_vec(1)
        a2 = a1 + 0.05 * _unit_vec(2)
        a2 /= np.linalg.norm(a2)
        b1 = _unit_vec(99)
        clusters = _cluster_embeddings(
            [("a1.jpg", a1, 50.0), ("a2.jpg", a2, 120.0), ("b1.jpg", b1, 80.0)],
            sim_threshold=0.52,
        )
        self.assertEqual(len(clusters), 2)
        sizes = sorted(len(c) for c in clusters)
        self.assertEqual(sizes, [1, 2])

        with tempfile.TemporaryDirectory() as tmp:
            fe = FaceEngine(tmp, tmp, tmp, os.path.join(tmp, "v.db"), max_dynamic_per_person=2)
            try:
                base_v = _unit_vec(10)
                fe.person_templates = {"Alice": [base_v]}
                # Add orthogonal/diverse dynamic shot plus two near-similar shots
                ortho = _unit_vec(20)
                dup1 = _unit_vec(10) * 0.8 + _unit_vec(30) * 0.6
                dup1 /= np.linalg.norm(dup1)
                dup2 = _unit_vec(10) * 0.85 + _unit_vec(31) * 0.52
                dup2 /= np.linalg.norm(dup2)
                fe.dynamic_templates["Alice"] = [(ortho, 0.9), (dup1, 0.3)]
                fe._maybe_cache_dynamic("Alice", dup2, 0.85, 0.25, 0.6, True)
                self.assertEqual(len(fe.dynamic_templates["Alice"]), 2)
                # The high-quality diverse vector stays retained
                retained_sims = [float(np.dot(e, ortho)) for e, _ in fe.dynamic_templates["Alice"]]
                self.assertTrue(any(s > 0.99 for s in retained_sims))
            finally:
                fe.close()

    def test_enrollment_promote_unknown_and_deletion_workflow(self):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        det_path = os.path.join(base, "models", "face", "det_10g.onnx")
        sample_img = os.path.join(base, "known_faces", "Hardik", "Hardik.jpg")
        if not (os.path.exists(det_path) and os.path.exists(sample_img)):
            self.skipTest("Face models or Hardik.jpg fixture not present.")

        with tempfile.TemporaryDirectory() as tmp:
            known_dir = os.path.join(tmp, "known_faces")
            unk_dir = os.path.join(tmp, "unknown_faces")
            db_path = os.path.join(tmp, "vision_memory.db")
            os.makedirs(known_dir, exist_ok=True)
            os.makedirs(unk_dir, exist_ok=True)

            fe = FaceEngine(
                models_dir=os.path.join(base, "models"),
                known_faces_dir=known_dir,
                unknown_faces_dir=unk_dir,
                db_path=db_path,
                similarity_threshold=0.40,
            )
            try:
                fe.load()

                # 1. Reject blank image
                blank = np.zeros((240, 320, 3), dtype=np.uint8)
                with self.assertRaises(ValueError):
                    fe.enroll_bgr("Alice", blank)

                # 2. Enroll from portrait BGR frame (and verify immediate recognition)
                bgr = cv2.imread(sample_img)
                insp = fe.inspect_bgr_for_enrollment(bgr, compute_embedding=False)
                self.assertEqual(insp.face_count, 1)
                self.assertTrue(insp.acceptable)

                saved_path, _ = fe.enroll_bgr("Alice Test", bgr, source_tag="cam")
                self.assertTrue(os.path.isfile(saved_path))
                people = fe.list_enrolled_people()
                self.assertEqual(len(people), 1)
                self.assertEqual(people[0]["name"], "Alice Test")
                self.assertEqual(people[0]["count"], 1)

                recog = fe.process_frame(bgr)
                fe.reset_tracking()
                self.assertEqual(recog[0].name, "Alice Test")

                # 3. Promote capture from unknown_faces/ + cleanup unknown_faces_cache
                unk_file = os.path.join(unk_dir, "unknown_test.jpg")
                shutil.copy2(sample_img, unk_file)
                fe.cache_db.put_unknown_embedding(unk_file, "arcface_w600k_r50", _unit_vec(7))
                promoted, failures = fe.promote_unknown_files("Alice Test", [unk_file])
                self.assertEqual(len(promoted), 1)
                self.assertEqual(failures, [])
                self.assertFalse(os.path.exists(unk_file))
                self.assertEqual(fe.list_enrolled_people()[0]["count"], 2)

                # 4. Delete single photo, then entire person cleanly
                fe.delete_enrolled_photo("Alice Test", saved_path)
                self.assertEqual(fe.list_enrolled_people()[0]["count"], 1)

                p_cnt, t_cnt = fe.delete_enrolled_person("Alice Test")
                self.assertEqual((p_cnt, t_cnt), (0, 0))
                self.assertEqual(fe.list_enrolled_people(), [])
            finally:
                fe.close()


if __name__ == "__main__":
    unittest.main()
