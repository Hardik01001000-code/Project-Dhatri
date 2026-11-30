import os
import tempfile
import unittest

import numpy as np
import onnxruntime as ort

from listen_microservice.train_local import (
    DhatriClassifier,
    find_active_word_end_chunk,
    load_clean_wav,
    load_weights_from_onnx,
    save_weights_to_onnx,
)


class TestTrainLocalUtils(unittest.TestCase):
    def test_onnx_weight_roundtrip_without_onnx_package(self):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        bak = os.path.join(base, "models", "dhatri_backup.onnx")
        if not os.path.exists(bak):
            self.skipTest("dhatri_backup.onnx not present")

        model = DhatriClassifier(dropout=0.0)
        load_weights_from_onnx(model, bak)
        model.eval()

        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "test_out.onnx")
            save_weights_to_onnx(model, bak, out_path)
            sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
            x = np.random.randn(2, 16, 96).astype(np.float32)
            ort_out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
            import torch
            with torch.no_grad():
                pt_out = model(torch.from_numpy(x)).numpy()
            self.assertLess(float(np.max(np.abs(ort_out - pt_out))), 1e-5)

    def test_find_active_word_end_chunk_and_load_clean_wav(self):
        silent = np.zeros(16000, dtype=np.int16)
        self.assertIsNone(find_active_word_end_chunk(silent))

        speech = np.zeros(25600, dtype=np.int16)
        speech[6400:12800] = 2000  # peak in chunks 5..9
        end_idx = find_active_word_end_chunk(speech)
        self.assertIsNotNone(end_idx)
        self.assertGreaterEqual(end_idx, 5)
        self.assertLessEqual(end_idx, 10)

        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sample = os.path.join(base, "user_samples", "dhatri_03.wav")
        if os.path.exists(sample):
            cleaned = load_clean_wav(sample)
            # Legacy -20k hardware startup pop should be stripped & DC-removed
            self.assertLess(abs(float(np.mean(cleaned))), 15.0)
            self.assertLess(int(np.max(np.abs(cleaned[:1280]))), 8000)


if __name__ == "__main__":
    unittest.main()
