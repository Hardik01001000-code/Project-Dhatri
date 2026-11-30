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
            vec = _unit_vec(42)
            db.put_embedding("a.jpg", "Alice", "sha1", "arcface_w600k_r50", vec)
            loaded = db.get_embedding("a.jpg", "Alice", "sha1", "arcface_w600k_r50")
            self.assertIsNotNone(loaded)
            self.assertAlmostEqual(float(np.dot(vec, loaded)), 1.0, places=5)
            self.assertIsNone(db.get_embedding("a.jpg", "Alice", "sha_changed", "arcface_w600k_r50"))
            db.prune_missing(set(), "arcface_w600k_r50")
            self.assertIsNone(db.get_embedding("a.jpg", "Alice", "sha1", "arcface_w600k_r50"))

            # Persistent unknown-face embedding cache roundtrip & missing-file prune
            unk_path = os.path.join(tmp, "unk_1.jpg")
            with open(unk_path, "wb") as f:
                f.write(b"fake")
            unk_vec = _unit_vec(99)
            db.put_unknown_embedding(unk_path, "arcface_w600k_r50", unk_vec)
            loaded_unk = db.load_unknown_embeddings("arcface_w600k_r50")
            self.assertEqual(len(loaded_unk), 1)
            self.assertAlmostEqual(float(np.dot(unk_vec, loaded_unk[0])), 1.0, places=5)
            os.remove(unk_path)
            self.assertEqual(db.load_unknown_embeddings("arcface_w600k_r50"), [])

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

    def test_sanitize_person_name_validation(self):
        self.assertEqual(sanitize_person_name("  Alice   Smith "), "Alice Smith")
        for bad in ("", "   ", ".", "..", "Unknown", "unknown", "a/b", "a\\b", "foo:bar"):
            with self.assertRaises(ValueError):
                sanitize_person_name(bad)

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


if __name__ == "__main__":
    unittest.main()
