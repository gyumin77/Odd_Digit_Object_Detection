"""Small synthetic smoke checks, not a reproduction of the project experiment."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from feature_extract import select_features
from train import Two_Layer_Neural_Network, MSE_Function, Mean_IoU_Function

ROOT = Path(__file__).resolve().parents[1]


class SmokeTest(unittest.TestCase):
    def test_features_and_pretrained_forward(self):
        # Synthetic foreground strokes. Real project images are not provided.
        img = np.zeros((64, 64), dtype=np.uint8)
        img[5:25, 12:15] = 255
        img[35:52, 38:52] = 255
        img[38:49, 41:49] = 0

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "images").mkdir()
            (root / "images" / "sample.png").touch()
            (root / "labels.json").write_text(
                json.dumps([{"filename": "sample.png",
                             "bbox": [12 / 64, 5 / 64, 15 / 64, 25 / 64]}]),
                encoding="utf-8",
            )
            with patch("feature_extract.cv2.imread", return_value=img):
                x, y = select_features(root)

        self.assertEqual(x.shape, (1, 1612))
        self.assertEqual(y.shape, (1, 4))
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue(np.all(x[:, 128 + 2 * 371:] == 0))

        v_saved = np.loadtxt(ROOT / "weights" / "w_hidden.csv", delimiter=",")
        w_saved = np.loadtxt(ROOT / "weights" / "w_output.csv", delimiter=",")
        self.assertEqual(v_saved.shape, (96, 1613))
        self.assertEqual(w_saved.shape, (4, 97))
        self.assertTrue(np.isfinite(v_saved).all())
        self.assertTrue(np.isfinite(w_saved).all())

        y_hat, _, _, _ = Two_Layer_Neural_Network(x, v_saved.T, w_saved.T)
        self.assertEqual(y_hat.shape, (1, 4))
        self.assertTrue(np.isfinite(y_hat).all())
        self.assertTrue(np.all((y_hat >= 0) & (y_hat <= 1)))
        self.assertGreaterEqual(MSE_Function(y_hat, y), 0)
        self.assertTrue(0 <= Mean_IoU_Function(y_hat, y) <= 1)

    def test_perfect_prediction(self):
        target = np.array([[0.1, 0.2, 0.7, 0.8]])
        self.assertAlmostEqual(Mean_IoU_Function(target, target), 1.0, places=5)
        self.assertEqual(MSE_Function(target, target), 0.0)


if __name__ == "__main__":
    unittest.main()
