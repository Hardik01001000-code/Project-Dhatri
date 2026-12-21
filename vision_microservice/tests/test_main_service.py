import asyncio
import json
import os
import threading
import time
import unittest

import cv2
import numpy as np

from brain.vision_bridge import get_visual_context
from vision_microservice import main_vision_service as vms


class TestMainVisionServiceIntegration(unittest.TestCase):
    def test_gpu_diagnostics_has_valid_vram_when_cuda_available(self):
        info = vms.detect_gpu_capabilities()
        if info["torch_cuda"]:
            self.assertIsInstance(info["gpu_vram_mb"], int)
            self.assertGreater(info["gpu_vram_mb"], 0)

    def test_vision_bridge_ignores_stopped_state_and_formats_counts(self):
        vms._reset_runtime_outputs(status="stopped")
        self.assertIsNone(get_visual_context())

        with vms._state_lock:
            vms.latest_broadcast_data.update(
                {
                    "timestamp": time.time(),
                    "status": "running",
                    "detected_objects": ["cup", "laptop"],
                    "object_counts": {"cup": 2, "laptop": 1},
                    "object_details": [
                        {
                            "name": "cup",
                            "confidence": 0.9,
                            "zone": "right",
                            "proximity": "mid",
                            "near_person": "Hardik",
                        },
                        {
                            "name": "laptop",
                            "confidence": 0.95,
                            "zone": "center",
                            "proximity": "close",
                            "near_person": None,
                        },
                    ],
                    "recognized_faces": ["Hardik"],
                    "face_details": [
                        {
                            "name": "Hardik",
                            "confidence": 96,
                            "similarity": 0.85,
                            "is_known": True,
                            "zone": "center",
                            "proximity": "close",
                        }
                    ],
                    "unknown_faces_count": 0,
                    "scene_events": ["Hardik arrived"],
                }
            )
        ctx = get_visual_context()
        self.assertIsNotNone(ctx)
        self.assertIn("Recognized faces: Hardik (center, close)", ctx)
        self.assertIn("2 cup (right; near Hardik)", ctx)
        self.assertIn("laptop (center)", ctx)
        self.assertIn("Recent changes: Hardik arrived", ctx)

        vms.stop_workers()
        self.assertIsNone(get_visual_context())

    def test_box_display_smoother_tracks_translation_and_blends_new_seq(self):
        smoother = vms.BoxDisplaySmoother()
        # Textured frame so LK optical flow has strong corners inside the box
        rng = np.random.default_rng(7)
        base = np.zeros((360, 640, 3), dtype=np.uint8)
        patch = rng.integers(30, 240, size=(120, 120, 3), dtype=np.uint8)
        cv2.rectangle(patch, (20, 20), (100, 100), (255, 255, 255), 3)
        base[100:220, 200:320] = patch

        raw_boxes = [{"box": [200, 100, 320, 220], "label": "Hardik (95%)", "color": (0, 220, 100)}]
        out1 = smoother.update(base, raw_boxes, annotation_seq=1)
        self.assertEqual(out1[0]["box"], [200, 100, 320, 220])

        # Shift scene right by +12px without updating annotation_seq (simulating intermediate display frame)
        shifted = np.zeros_like(base)
        shifted[:, 12:] = base[:, :-12]
        out2 = smoother.update(shifted, raw_boxes, annotation_seq=1)
        self.assertGreater(out2[0]["box"][0], 204)

        # Fresh authoritative inference tick blends toward new position
        new_boxes = [{"box": [212, 100, 332, 220], "label": "Hardik (96%)", "color": (0, 220, 100)}]
        out3 = smoother.update(shifted, new_boxes, annotation_seq=2)
        self.assertGreaterEqual(out3[0]["box"][0], 208)

    def test_scene_event_tracker_debounces_arrivals_and_departures(self):
        tracker = vms.SceneEventTracker(absent_reset_sec=10.0, event_ttl_sec=15.0)
        ev1 = tracker.update(["Hardik"], 0, now=100.0)
        self.assertEqual(ev1, ["Hardik arrived"])
        # Brief 2s disappearance does not trigger departure
        ev2 = tracker.update([], 0, now=102.0)
        self.assertEqual(ev2, ["Hardik arrived"])
        # Absence >= 10s emits departure
        ev3 = tracker.update([], 0, now=113.0)
        self.assertIn("Hardik left", ev3)

    def test_update_vision_config_bounds(self):
        prev = dict(vms.ACTIVE_VISION_CONFIG)
        try:
            vms.update_vision_config(
                frame_skip=0,
                yolo_conf_threshold=0.05,
                face_similarity_threshold=0.95,
            )
            self.assertEqual(vms.ACTIVE_VISION_CONFIG["inference_frame_skip"], 1)
            self.assertEqual(vms.ACTIVE_VISION_CONFIG["yolo_conf_threshold"], 0.20)
            self.assertEqual(vms.ACTIVE_VISION_CONFIG["face_similarity_threshold"], 0.70)
        finally:
            vms.update_vision_config(
                camera_index=prev["camera_index"],
                frame_skip=prev["inference_frame_skip"],
                yolo_conf_threshold=prev["yolo_conf_threshold"],
                open_vocab_classes=prev.get("open_vocab_classes"),
                face_similarity_threshold=prev["face_similarity_threshold"],
            )
            vms.ACTIVE_VISION_CONFIG["face_similarity_threshold"] = prev["face_similarity_threshold"]

    def test_set_open_vocab_classes_and_diagnostics(self):
        prev_vocab = list(vms.ACTIVE_VISION_CONFIG.get("open_vocab_classes", []))
        try:
            resp = vms.set_open_vocab_classes("eyeglasses, coffee mug, laptop")
            self.assertEqual(resp["status"], "ok")
            self.assertEqual(resp["classes"], ["eyeglasses", "coffee mug", "laptop"])
            self.assertEqual(
                vms.ACTIVE_VISION_CONFIG["open_vocab_classes"],
                ["eyeglasses", "coffee mug", "laptop"],
            )
        finally:
            vms.set_open_vocab_classes(prev_vocab)

    def test_sse_generator_delivers_independent_client_sequences(self):
        vms.shutdown_event.clear()
        with vms._state_lock:
            vms._broadcast_seq = 101
            vms.latest_broadcast_data.update(
                {
                    "timestamp": time.time(),
                    "status": "running",
                    "detected_objects": ["laptop"],
                    "object_counts": {"laptop": 1},
                    "recognized_faces": [],
                    "unknown_faces_count": 0,
                }
            )

        async def _read_two_clients():
            g1 = vms.event_generator()
            g2 = vms.event_generator()
            m1 = await g1.__anext__()
            m2 = await g2.__anext__()
            await g1.aclose()
            await g2.aclose()
            return m1, m2

        m1, m2 = asyncio.run(_read_two_clients())
        self.assertTrue(m1.startswith("data: "))
        self.assertTrue(m2.startswith("data: "))
        self.assertEqual(
            json.loads(m1[6:].strip())["detected_objects"],
            json.loads(m2[6:].strip())["detected_objects"],
        )

    def test_end_to_end_inference_worker_on_reference_image(self):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ref_img = os.path.join(base, "known_faces", "Hardik", "WhatsApp Image 2026-08-07 at 12.02.48 AM.jpeg")
        yolo_m = os.path.join(
            base, "models", vms.ACTIVE_VISION_CONFIG.get("yolo_model", "yoloe-26m-seg.pt")
        )
        det_onnx = os.path.join(base, "models", "face", "det_10g.onnx")
        if not (os.path.exists(ref_img) and os.path.exists(yolo_m) and os.path.exists(det_onnx)):
            self.skipTest("Vision assets or reference image not present.")

        frame = cv2.imread(ref_img)
        vms._clear_queue(vms.inference_queue)
        vms.shutdown_event.clear()

        t = threading.Thread(target=vms.inference_worker, daemon=True)
        t.start()
        try:
            # Push 2 identical frames so tracker persistence confirms immediately
            # Allow extra headroom on first-time cold embedding cache build for dual models
            for idx in range(2):
                vms._put_latest(vms.inference_queue, frame.copy())
                deadline = time.time() + (60.0 if idx == 0 else 15.0)
                while time.time() < deadline:
                    snap = vms.get_latest_broadcast_data()
                    if snap.get("status") == "running" and snap.get("recognized_faces"):
                        break
                    time.sleep(0.1)

            snap = vms.get_latest_broadcast_data()
            self.assertEqual(snap["status"], "running")
            self.assertIn("person", snap["detected_objects"])
            self.assertNotIn("bench", snap["detected_objects"])
            self.assertIn("Hardik", snap["recognized_faces"])
            self.assertEqual(snap["unknown_faces_count"], 0)
            self.assertTrue(len(snap["face_details"]) >= 1)
            self.assertIn(snap["face_details"][0]["zone"], ("left", "center", "right"))
            self.assertIn("Hardik arrived", snap["scene_events"])
        finally:
            vms.shutdown_event.set()
            t.join(timeout=5.0)
            vms.stop_workers()

    def test_api_defaults_localhost_and_face_models_registry(self):
        self.assertEqual(vms.ACTIVE_VISION_CONFIG.get("api_host"), "127.0.0.1")
        models = vms.list_face_models()
        ids = {m["model_id"] for m in models}
        self.assertIn("arcface_w600k_r50", ids)
        self.assertIn("lvface_b", ids)
        self.assertIn("adaface_ir_101", ids)

    def test_display_packet_zero_draw_and_display_enhancement(self):
        frame = np.full((120, 160, 3), 50, dtype=np.uint8)
        frame[30:90, 50:110] = 180
        vms._clear_queue(vms.display_queue)
        vms._put_latest(
            vms.display_queue,
            {"frame": frame, "seq": 42, "capture_fps": 30.2, "resolution": (160, 120)},
        )
        with vms.shared_annotations["lock"]:
            vms.shared_annotations["boxes"] = [
                {"box": [10, 10, 50, 50], "label": "Hardik (95%)", "color": (0, 220, 100), "kind": "known"}
            ]
            vms.shared_annotations["seq"] += 1

        pkt = vms.get_display_packet(timeout=0.5)
        self.assertIsNotNone(pkt)
        self.assertEqual(pkt["seq"], 42)
        self.assertAlmostEqual(pkt["capture_fps"], 30.2, places=1)
        # Returned frame must be clean unannotated (same object/values as pushed)
        self.assertIs(pkt["frame"], frame)
        self.assertEqual(pkt["annotations"][0]["kind"], "known")

        none_out = vms.apply_display_enhancement(frame, "none")
        self.assertIs(none_out, frame)
        crisp_out = vms.apply_display_enhancement(frame, "crisp")
        self.assertEqual(crisp_out.shape, frame.shape)
        self.assertIsNot(crisp_out, frame)
        low_out = vms.apply_display_enhancement(np.full((64, 64, 3), 40, dtype=np.uint8), "low_light")
        self.assertGreater(float(np.mean(low_out)), 40.0)


if __name__ == "__main__":
    unittest.main()
