import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from src.retinal_metric_data import GRADES, load_config, make_schedule, photometric, preprocessing, read_roster, split_patients
from src.retinal_metric_evaluation import centroid_predictions, classification_values, fit_heads, reference_pairs
from src.retinal_metric_losses import semi_hard_triplet, supervised_contrastive
from src.retinal_metric_model import (
    ENCODER_PARAMETERS, HEAD_PARAMETERS, RetinalMetricModel, V3Encoder, load_v3_encoder, masked_scale_pool,
)


class MetricEncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cfg = load_config()

    def test_strict_checkpoint_and_projection_widths(self):
        model = RetinalMetricModel(load_v3_encoder(self.cfg["checkpoint"], self.cfg["checkpoint_sha256"]), self.cfg, True)
        self.assertEqual(tuple(sum(p.numel() for p in b.parameters()) for b in model.encoder.blocks), ENCODER_PARAMETERS)
        self.assertEqual(sum(p.numel() for p in model.projection.parameters()), HEAD_PARAMETERS)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 2881253)
        with torch.no_grad():
            descriptor = model.descriptor(torch.zeros(2, 3, 32, 32), torch.ones(2, 32, 32, dtype=torch.bool))
            z, _ = model.embed(descriptor)
        self.assertEqual(descriptor.shape, (2, 768))
        self.assertEqual(z.shape, (2, 256))
        torch.testing.assert_close(z.norm(dim=1), torch.ones(2))

    def test_masked_top_one_percent_uses_per_eye_count(self):
        first = torch.arange(200, dtype=torch.float32).reshape(1, 1, 20, 10)
        features = first.expand(3, -1, -1, -1)
        mask = torch.zeros((3, 20, 10), dtype=torch.bool)
        mask[0, :3] = True
        mask[1, :11] = True
        torch.testing.assert_close(masked_scale_pool(features, mask), torch.tensor(
            [[14.5, 29], [54.5, 108.5], [99.5, 198.5]]))

    def test_coverage_threshold_excludes_hot_outside_cell(self):
        features = torch.tensor([[[[4., 10.], [8., 1000.]]]])
        field = torch.tensor([[[True, False, True, True], [True, False, True, True], [False, True, False, False],
                               [True, False, False, True]]])
        torch.testing.assert_close(masked_scale_pool(features, field), torch.tensor([[22 / 3, 10.0]]))

    def test_frozen_prefix_unchanged_after_supcon_update(self):
        torch.manual_seed(7)
        model = RetinalMetricModel(V3Encoder(), self.cfg)
        model.encoder.freeze(2)
        before = [p.detach().clone() for p in model.encoder.parameters()]
        rgb = torch.rand(4, 3, 32, 32)
        field = torch.ones(4, 32, 32, dtype=torch.bool)
        z, _ = model.embed(model.descriptor(rgb, field))
        loss = supervised_contrastive(z, torch.tensor([0, 0, 1, 1]), .1)
        loss.backward()
        self.assertTrue(all(p.grad is None for block in model.encoder.blocks[:2] for p in block.parameters()))
        self.assertTrue(all(any(p.grad is not None and p.grad.abs().max().item() > 0 for p in block.parameters())
                            for block in model.encoder.blocks[2:]))
        self.assertTrue(any(p.grad is not None and p.grad.abs().max().item() > 0 for p in model.projection.parameters()))
        torch.optim.SGD(model.parameters(), lr=.01).step()
        after = list(model.encoder.parameters())
        frozen = sum(len(list(block.parameters())) for block in model.encoder.blocks[:2])
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before[:frozen], after[:frozen], strict=True)))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before[frozen:], after[frozen:], strict=True)))


class MetricLossTests(unittest.TestCase):
    def test_supcon_matches_direct_probability_and_backpropagates(self):
        vectors = torch.tensor([[1., 0.], [.7, .7], [.8, -.2], [-.6, .7], [-.9, -.3]], requires_grad=True)
        z = F.normalize(vectors, dim=1)
        labels = torch.tensor([0, 0, 0, 1, 1])
        temperature = .23
        dots = z.detach().numpy() @ z.detach().numpy().T
        means = []
        for i in range(len(labels)):
            denominator = sum(math.exp(dots[i, j] / temperature) for j in range(len(labels)) if i != j)
            means.append(np.mean([-math.log(math.exp(dots[i, j] / temperature) / denominator)
                                  for j in range(len(labels)) if i != j and labels[i] == labels[j]]))
        loss = supervised_contrastive(z, labels, temperature)
        self.assertAlmostEqual(loss.item(), float(np.mean(means)), places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(vectors.grad).all())
        self.assertGreater(vectors.grad.norm().item(), 0)

    def test_semi_hard_eligibility_and_zero_for_missing_negatives(self):
        angle = torch.deg2rad(torch.tensor([0., 60., 65., 126., 0.])).requires_grad_()
        z = torch.stack((angle.cos(), angle.sin()), dim=1)
        labels, patients = torch.tensor([0, 0, 1, 1, 0]), torch.tensor([4, 2, 3, 5, 4])
        margin = .2
        expected = []
        distance = torch.cdist(z.detach(), z.detach()).square()
        for a in range(len(z)):
            for p in range(len(z)):
                if labels[a] == labels[p] and patients[a] != patients[p]:
                    candidates = [distance[a, n].item() for n in range(len(z))
                                  if labels[n] != labels[a] and patients[n] != patients[a]
                                  and distance[a, p] < distance[a, n] < distance[a, p] + margin]
                    expected.append(float(distance[a, p]) + margin - min(candidates) if candidates else 0)
        loss, active = semi_hard_triplet(z, labels, patients, margin)
        self.assertAlmostEqual(loss.item(), np.mean(expected), places=6)
        self.assertAlmostEqual(active.item(), np.mean(np.asarray(expected) > 0), places=6)
        loss.backward()
        self.assertGreater(angle.grad.norm().item(), 0)


class MetricDataTests(unittest.TestCase):
    def test_disjoint_development_and_shared_balanced_schedule(self):
        frame = pd.DataFrame([
            (f"{p}_{side}", str(p), p % 5 if side == "left" else (p + 1) % 5)
            for p in range(100) for side in ("left", "right")
        ], columns=["image", "patient_id", "level"])
        train, dev = split_patients(frame, .20, 3)
        self.assertFalse(set(train.patient_id) & set(dev.patient_id))
        self.assertEqual(len(train) + len(dev), len(frame))
        cfg = load_config()
        schedule = make_schedule(train, cfg, 30)
        pd.testing.assert_frame_equal(schedule, make_schedule(train, cfg, 30))
        self.assertFalse(set(schedule.image) & set(dev.image))
        for _, batch in schedule.groupby("update"):
            self.assertTrue(batch.patient_id.is_unique)
            self.assertEqual(batch.level.value_counts().to_dict(), dict.fromkeys(GRADES, 2))
        levels = frame.set_index("image")["level"]
        self.assertEqual(schedule.level.tolist(), schedule.image.map(levels).tolist())

    def test_test_membership_is_never_an_image_roster(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.csv"
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerows([("image", "patient_id", "level", "split"),
                                  ("1_left", "1", 0, "train"), ("1_right", "1", 1, "train"),
                                  ("forbidden", "99", "unused", "test"), ("outside", "99", "unused", "val")])
            self.assertEqual(read_roster(path, "train").image.tolist(), ["1_left", "1_right"])
            with self.assertRaises(ValueError):
                read_roster(path, "test")

    def test_views_keep_rgb_geometry_and_pixels_outside_field(self):
        rng = np.random.default_rng(42)
        rgb = rng.integers(30, 180, size=(64, 64, 3), dtype=np.uint8)
        field = np.zeros((64, 64), dtype=bool)
        field[8:56, 8:56] = True
        cfg = load_config()
        for family in ("brightness", "contrast", "gamma", "color_gain"):
            transformed = photometric(rgb, field, family, (1.1, 1.02, .99))
            enhanced = preprocessing(transformed, field, "clahe", cfg)
            for variant in (transformed, enhanced):
                self.assertEqual(variant.shape, rgb.shape)
                self.assertEqual(variant.dtype, np.uint8)
                np.testing.assert_array_equal(variant[~field], rgb[~field])
                self.assertTrue((variant[field] != rgb[field]).any())


class MetricEvaluationTests(unittest.TestCase):
    def test_confusion_metrics_match_sklearn(self):
        labels = [0, 0, 0, 1, 1, 2, 2, 3, 4]
        decisions = [0, 0, 1, 2, 1, 2, 3, 3, 1]
        actual = classification_values(confusion_matrix(labels, decisions, labels=GRADES))
        target = [f1_score(labels, decisions, labels=GRADES, average="macro"),
                  balanced_accuracy_score(labels, decisions),
                  cohen_kappa_score(labels, decisions, labels=GRADES, weights="quadratic")]
        np.testing.assert_allclose(actual, target)

    def test_centroids_weight_patients_and_margin_has_expected_orientation(self):
        labels = np.array([0, 0, 0, 1, 2, 3, 4])
        x = np.eye(5, dtype=np.float32)[[0, 0, 1, 1, 2, 3, 4]]
        roster = pd.DataFrame({"level": labels, "patient_id": ["0", "0", "1", "3", "4", "5", "6"]})
        centers, _ = fit_heads(x, roster, 42)
        np.testing.assert_allclose(centers[0], np.array([1., 1., 0, 0, 0]) / np.sqrt(2))
        predicted, margin = centroid_predictions(x[:3], centers)
        self.assertEqual(predicted.tolist(), [0, 0, 1])
        self.assertLess(margin[0], 0)
        self.assertGreater(margin[2], 0)

    def test_photometric_reference_pairs_are_disjoint_and_reproducible(self):
        frame = pd.DataFrame([(f"{i}_left", str(i), i % 5, "train", "Good")
                              for i in range(20)], columns=["image", "patient_id", "level", "split", "quality"])
        pairs = reference_pairs(frame, 42)
        pd.testing.assert_frame_equal(pairs, reference_pairs(frame, 42))
        for relation in ("same", "adjacent", "far"):
            chosen = pairs[f"{relation}_reference_row"].to_numpy()
            self.assertTrue((frame.patient_id.to_numpy() != frame.patient_id.to_numpy()[chosen]).all())
        np.testing.assert_array_equal(np.abs(frame.level - pairs.adjacent_reference_grade), 1)


if __name__ == "__main__":
    unittest.main()
