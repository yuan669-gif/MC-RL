import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from woodvision.detector import WoodDetector
from woodvision.geometry import mask_to_xyxy, mirror_xyxy, project_point
from woodvision.loss import encode_target, match_targets, yolo_loss
from woodvision.model import TinyWoodYolo, decode_boxes
from woodvision.dataset import clamp_box, mirror_box, scale_image_and_boxes, shift_box, valid_box


class CoordinateTests(unittest.TestCase):
    def test_asymmetric_mask_box_and_mirror(self):
        mask = np.zeros((128, 128), dtype=bool)
        mask[31:97, 20:42] = True
        self.assertEqual(mask_to_xyxy(mask), [20, 31, 42, 97])
        self.assertEqual(mirror_xyxy(mask_to_xyxy(mask), 128), [86, 31, 108, 97])
        self.assertEqual(mirror_box([20, 31, 42, 97], 128), [86, 31, 108, 97])

    def test_projection_center(self):
        # A point straight down the +Z axis at eye height projects to image center.
        x, y = project_point((0.0, 1.62, 10.0), 0.0, 0.0)
        self.assertAlmostEqual(x, 64.0, places=5)
        self.assertAlmostEqual(y, 64.0, places=5)

    def test_mask_empty(self):
        self.assertIsNone(mask_to_xyxy(np.zeros((128, 128), dtype=bool)))

    def test_translation_and_clamp(self):
        self.assertEqual(shift_box([10, 20, 30, 40], 9, -5), [19, 15, 39, 35])
        self.assertEqual(clamp_box([-4, -3, 140, 150]), [0, 0, 128, 128])
        self.assertTrue(valid_box([0, 0, 1, 1]))
        self.assertFalse(valid_box([5, 5, 5, 9]))

    def test_scale_keeps_labels_aligned(self):
        image = Image.new('RGB', (128, 128), (10, 20, 30))
        boxes = np.asarray([[20.0, 31.0, 42.0, 97.0]], dtype=np.float32)
        same_image, same_boxes = scale_image_and_boxes(image, boxes, 1.0)
        self.assertEqual(same_image.size, (128, 128))
        self.assertTrue(np.allclose(same_boxes, boxes))
        scaled_image, scaled_boxes = scale_image_and_boxes(image, boxes, 0.5)
        self.assertEqual(scaled_image.size, (128, 128))
        self.assertEqual(scaled_boxes.shape, (1, 4))
        self.assertTrue((scaled_boxes[:, 2] > scaled_boxes[:, 0]).all())

    def test_projection_extremes_are_finite(self):
        for yaw in (0, 45, 90, 180, 270):
            for pitch in (-60, 0, 60):
                q = project_point((3.0, 2.0, 8.0), yaw, pitch)
                if q is not None:
                    self.assertTrue(np.isfinite(q).all())


class YoloTests(unittest.TestCase):
    def test_long_thin_box_encode_decode(self):
        labels = [dict(boxes=torch.tensor([[61.0, 19.0, 67.0, 109.0]]),
                       labels=torch.tensor([0]))]
        matches, stats = match_targets(labels)
        self.assertEqual(stats['unmatched'], 0)
        self.assertEqual(len(matches[0]), 1)
        key, target = next(iter(matches[0].items()))
        raw = torch.zeros(1, 32, 32, 6)
        b, gy, gx = key
        raw[b, gy, gx, 0] = target['tx']
        raw[b, gy, gx, 1] = target['ty']
        raw[b, gy, gx, 2] = target['tw']
        raw[b, gy, gx, 3] = target['th']
        box = decode_boxes(raw[b, gy, gx], 4, torch.tensor([gx, gy]))[:4]
        got = box.detach().numpy()
        self.assertLess(float(abs(got[0] - 61.0)), 0.05)
        self.assertLess(float(abs(got[1] - 19.0)), 0.05)
        self.assertLess(float(abs(got[2] - 67.0)), 0.05)
        self.assertLess(float(abs(got[3] - 109.0)), 0.05)

    def test_wide_box_uses_stride8(self):
        labels = [dict(boxes=torch.tensor([[40.0, 50.0, 80.0, 90.0]]),
                       labels=torch.tensor([0]))]
        matches, _ = match_targets(labels)
        self.assertEqual(len(matches[1]), 1)

    def test_cell_collision_is_resolved_or_recorded(self):
        # Two boxes in the same cell; the fallback must not silently make two
        # detections in one cell.
        labels = [dict(boxes=torch.tensor([[60.0, 60.0, 64.0, 100.0],
                                           [60.1, 60.2, 64.1, 100.2]]),
                       labels=torch.tensor([0, 0]))]
        matches, stats = match_targets(labels)
        keys = [set(m.keys()) for m in matches]
        self.assertEqual(len(keys[0] & keys[1]), 0)
        self.assertEqual(len(matches[0]) + len(matches[1]), 2)
        self.assertEqual(stats['unmatched'], 0)

    def test_loss_is_finite_with_gradients(self):
        torch.manual_seed(0)
        net = TinyWoodYolo(1)
        images = torch.rand(2, 3, 128, 128)
        targets = [dict(boxes=torch.tensor([[20., 30., 26., 100.]]), labels=torch.tensor([0])),
                   dict(boxes=torch.empty((0, 4)), labels=torch.empty((0,), dtype=torch.long))]
        loss = yolo_loss(net(images), targets)
        self.assertTrue(torch.isfinite(loss['total']))
        loss['total'].backward()
        grads = [p.grad for p in net.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_empty_batch_finite(self):
        torch.manual_seed(1)
        net = TinyWoodYolo(1)
        targets = [dict(boxes=torch.empty((0, 4)), labels=torch.empty((0,), dtype=torch.long))]
        loss = yolo_loss(net(torch.rand(1, 3, 128, 128)), targets)
        self.assertTrue(torch.isfinite(loss['total']))
        self.assertEqual(loss['positive'], 0)


class DetectorTests(unittest.TestCase):
    def _save(self, path):
        torch.manual_seed(3)
        net = TinyWoodYolo(1)
        torch.save(dict(state_dict=net.state_dict(), classes=['trunk'], threshold=0.0), path)

    def test_save_reload_and_repeatability(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'w.pt'
            self._save(path)
            detector = WoodDetector(path, device='cpu')
            rgb = np.zeros((128, 128, 3), dtype=np.uint8)
            a = detector.detect(rgb)
            b = detector.detect(rgb)
            self.assertEqual(a, b)
            for item in a:
                self.assertIn('kind', item)
                self.assertIn('score', item)
                self.assertEqual(len(item['xyxy']), 4)

    def test_rejects_wrong_input(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'w.pt'
            self._save(path)
            detector = WoodDetector(path, device='cpu')
            with self.assertRaises(ValueError):
                detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))


if __name__ == '__main__':
    unittest.main()
