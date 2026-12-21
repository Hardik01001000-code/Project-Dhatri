import os
import shutil
import tempfile
import unittest
import cv2
import numpy as np

from vision_microservice.object_engine import (
    DEFAULT_OPEN_VOCAB_CLASSES,
    ObjectDetection,
    ObjectDetector,
    ObjectTracker,
    _pe_cache_path,
    class_confidence_threshold,
    is_yoloe_model,
    preprocess_for_inference,
    sanitize_open_vocab_classes,
)


class TestObjectEngine(unittest.TestCase):
    def test_preprocess_direction_aware_lighting(self):
        dark = np.full((64, 64, 3), 45, dtype=np.uint8)
        dark[16:48, 16:48] = 65
        dark_out = preprocess_for_inference(dark)
        self.assertGreater(float(np.mean(dark_out)), float(np.mean(dark)))

        bright = np.full((64, 64, 3), 225, dtype=np.uint8)
        bright_out = preprocess_for_inference(bright)
        self.assertLess(float(np.mean(bright_out)), float(np.mean(bright)))

        normal = np.full((64, 64, 3), 128, dtype=np.uint8)
        normal_out = preprocess_for_inference(normal)
        self.assertIs(normal_out, normal)

    def test_class_confidence_calibration(self):
        self.assertGreaterEqual(class_confidence_threshold("bench", 0.45), 0.60)
        self.assertGreaterEqual(class_confidence_threshold("toilet", 0.45), 0.60)
        self.assertLessEqual(class_confidence_threshold("cup", 0.45), 0.45)

    def test_tracker_confirmation_and_hysteresis(self):
        trk = ObjectTracker(min_hits=2, window_size=3, max_misses=1, instant_conf=0.75)

        # Moderate confidence detection (0.50) must persist 2 frames before confirming
        out1 = trk.update([ObjectDetection("cup", 0.50, (100, 100, 180, 180))])
        self.assertEqual(out1, [])

        out2 = trk.update([ObjectDetection("cup", 0.52, (104, 102, 184, 182))])
        self.assertEqual(len(out2), 1)
        self.assertEqual(out2[0].class_name, "cup")

        # 1 dropped frame is tolerated via hysteresis
        out3 = trk.update([])
        self.assertEqual(len(out3), 1)

        # 2nd consecutive dropped frame expires the track
        out4 = trk.update([])
        self.assertEqual(out4, [])

        # Very high confidence detection (0.85) confirms immediately
        out5 = trk.update([ObjectDetection("laptop", 0.85, (10, 10, 300, 250))])
        self.assertEqual(len(out5), 1)
        self.assertEqual(out5[0].class_name, "laptop")

        # ByteTrack stage-2 rescues confirmed track across brief low-confidence dip
        out6 = trk.update([ObjectDetection("laptop", 0.35, (16, 12, 306, 252))])
        self.assertEqual(len(out6), 1)
        self.assertEqual(out6[0].class_name, "laptop")
        self.assertEqual(out6[0].track_id, out5[0].track_id)

    def test_sanitize_open_vocab_classes_and_model_detection(self):
        self.assertTrue(is_yoloe_model("yoloe-26m-seg.pt"))
        self.assertTrue(is_yoloe_model("path/to/YOLOE-26s-seg.pt"))
        self.assertFalse(is_yoloe_model("yolo26m.pt"))

        self.assertEqual(
            sanitize_open_vocab_classes("  glasses , Coffee  Mug, glasses , , laptop "),
            ["glasses", "Coffee Mug", "laptop"],
        )
        self.assertEqual(sanitize_open_vocab_classes([]), list(DEFAULT_OPEN_VOCAB_CLASSES))
        self.assertEqual(sanitize_open_vocab_classes(" ,  "), list(DEFAULT_OPEN_VOCAB_CLASSES))

    def test_yoloe_open_vocab_cached_pe_and_hot_class_switch(self):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        models_dir = os.path.join(base, "models")
        yoloe_s = os.path.join(models_dir, "yoloe-26s-seg.pt")
        text_enc = os.path.join(models_dir, "mobileclip2_b.ts")
        ref_img = os.path.join(
            base, "known_faces", "Hardik", "WhatsApp Image 2026-08-07 at 12.02.48 AM.jpeg"
        )
        if not (os.path.exists(yoloe_s) and os.path.exists(text_enc) and os.path.exists(ref_img)):
            self.skipTest("YOLOE assets or reference image not present.")

        import torch

        device = 0 if torch.cuda.is_available() else "cpu"
        img = cv2.imread(ref_img)
        classes_a = ["person", "eyeglasses", "coffee mug"]
        classes_b = ["coffee mug", "person", "headphones"]  # Reordered person to idx 1

        det = ObjectDetector(
            models_dir=models_dir,
            preferred_model="yoloe-26s-seg.pt",
            device=device,
            conf_threshold=0.45,
            imgsz=640,
            use_tracker=False,
            open_vocab_classes=classes_a,
        )
        det.load()
        self.assertTrue(det.is_yoloe)
        cache_a = _pe_cache_path(models_dir, yoloe_s, classes_a)
        self.assertTrue(os.path.exists(cache_a))

        res_a = det.detect(img)
        self.assertIn("person", [d.class_name for d in res_a])

        # Hot-switch reordered class list in FP16 and confirm mapping remains exact
        det.set_open_vocab_classes(classes_b)
        res_b = det.detect(img)
        self.assertIn("person", [d.class_name for d in res_b])

        if device != "cpu":
            alloc_mb = torch.cuda.memory_allocated(0) / (1024 * 1024)
            self.assertLess(alloc_mb, 220.0)

        # Verify cached PE works cleanly in an isolated dir WITHOUT mobileclip2_b.ts present
        with tempfile.TemporaryDirectory() as tmp_models:
            shutil.copy2(yoloe_s, os.path.join(tmp_models, "yoloe-26s-seg.pt"))
            shutil.copy2(cache_a, os.path.join(tmp_models, os.path.basename(cache_a)))
            det_cached = ObjectDetector(
                models_dir=tmp_models,
                preferred_model="yoloe-26s-seg.pt",
                device=device,
                conf_threshold=0.45,
                imgsz=640,
                use_tracker=False,
                open_vocab_classes=classes_a,
            )
            det_cached.load()
            res_cached = det_cached.detect(img)
            self.assertIn("person", [d.class_name for d in res_cached])


if __name__ == "__main__":
    unittest.main()
