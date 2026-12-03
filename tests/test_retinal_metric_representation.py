import unittest

import numpy as np
import pandas as pd
import torch

from scripts.train_retinal_metric_final_locked import TARGETS, final_inputs
from src.retinal_metric_data import GRADES
from src.retinal_metric_geometry import geometric_schedule, rigid_transform, transform_augmented_view
from src.retinal_metric_long_training import learning_rate_factor
from src.retinal_metric_representation import spatial_blocks
from src.retinal_metric_representation_eval import (
    centered_descriptors, covariance, knn_readout, nearest, spherical_centers, unsupervised_readout,
)


class FrozenRepresentationTests(unittest.TestCase):
    def test_spatial_blocks_do_not_leak_pixels_outside_field(self):
        value = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
        field = torch.ones((1, 4, 4), dtype=torch.bool)
        field[:, :2, 2:] = False
        stats = spatial_blocks(value, value, value, field, {"mask_coverage": .5})
        torch.testing.assert_close(stats["b3_quadrants"], torch.tensor([[2.5, 0, 10.5, 12.5]]))
        torch.testing.assert_close(stats["b4_mean"], value[0, 0, field[0]].mean().reshape(1, 1))
        torch.testing.assert_close(stats["b5_radial"][0, :1], torch.tensor([(5 + 9 + 10) / 3]))
        altered = value.masked_fill(~field[:, None], 10000)
        for key, actual in spatial_blocks(altered, altered, altered, field, {"mask_coverage": .5}).items():
            torch.testing.assert_close(actual, stats[key])

    def test_centering_uses_only_training_mean_before_normalizing(self):
        fit = {"pooled768": np.array([[10., 4.], [14., 4.]], dtype=np.float32)}
        dev = {"pooled768": np.array([[12., 104.], [11., 4.]], dtype=np.float32)}
        train_z, dev_z = centered_descriptors(fit, dev, "pooled768", 42)
        np.testing.assert_array_equal(train_z, [[-1., 0.], [1., 0.]])
        np.testing.assert_array_equal(dev_z, [[0., 1.], [-1., 0.]])

    def test_knn_returns_continuous_margin_with_one_neighbor(self):
        fit = np.array([[1., 0.], [0., 1.]])
        dev = np.array([[1., 0.], [.8, .6], [0., 1.]])
        indices, affinity = nearest(fit, dev, 1)
        labels, scores = knn_readout(np.array([0, 1])[indices], affinity)
        np.testing.assert_array_equal(labels, [0, 0, 1])
        self.assertTrue(np.all(np.diff(scores) > 0))

    def test_spherical_centers_return_unit_vectors(self):
        fit = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
        centers = spherical_centers(fit, np.ones(4), 2, 43)
        np.testing.assert_allclose(np.linalg.norm(centers, axis=1), 1.)
        np.testing.assert_array_equal(centers, spherical_centers(fit, np.ones(4), 2, 43))

    def test_unsupervised_mapping_changes_only_with_training_labels(self):
        train = np.repeat(np.eye(5), 3, axis=0)
        train_labels = np.repeat(np.array(GRADES), 3)
        pred, score, first = unsupervised_readout(train, np.eye(5), train_labels, np.array(GRADES), 42)
        other, other_score, second = unsupervised_readout(train, np.eye(5), train_labels, np.zeros(5), 42)
        np.testing.assert_array_equal(pred, GRADES)
        np.testing.assert_array_equal(pred, other)
        np.testing.assert_array_equal(score, other_score)
        self.assertEqual(first["mapping_training_only"], second["mapping_training_only"])
        self.assertEqual(first["ari_dev"], 1.)
        self.assertEqual(first["nmi_dev"], 1.)

    def test_effective_rank_distinguishes_variance_from_dimension(self):
        values = np.array([[1., 0., 0.], [-1., 0., 0.], [1., 0., 0.], [-1., 0., 0.]])
        spectrum, info = covariance(values)
        self.assertEqual(info["effective_rank"], 1.)
        self.assertEqual(info["dimensions"], 3)
        self.assertGreater(info["covariance_trace"], 0.)
        self.assertEqual(spectrum[1], 0.)


class GeometryAndLockedProtocolTests(unittest.TestCase):
    def test_all_rigid_transforms_are_invertible_for_rgb_and_field(self):
        rgb = torch.arange(3 * 7 * 7).reshape(3, 7, 7)
        field = (rgb[0] % 3 == 0)
        for quarters in range(4):
            for flip in (False, True):
                for item in (rgb, field):
                    changed = rigid_transform(item, quarters, flip)
                    inverted = rigid_transform(torch.flip(changed, (-1,)) if flip else changed, (-quarters) % 4, False)
                    torch.testing.assert_close(inverted, item, rtol=0, atol=0)

    def test_only_augmented_view_is_transformed_with_aligned_mask(self):
        original = torch.arange(25).reshape(1, 1, 5, 5).repeat(4, 3, 1, 1)
        field = original[:, 0].eq(1)
        labels, patients = torch.tensor([2, 2, 4, 4]), torch.tensor([0, 0, 1, 1])
        changed, masks, actual_labels, actual_patients = transform_augmented_view(
            (original.clone(), field.clone(), labels, patients), [(1, 1), (3, 0)])
        torch.testing.assert_close(changed[::2], original[::2])
        torch.testing.assert_close(changed[:, 0].eq(1), masks)
        torch.testing.assert_close(actual_labels, labels)
        torch.testing.assert_close(actual_patients, patients)
        self.assertFalse(torch.equal(changed[1], original[1]))

    def test_geometry_plan_keeps_original_schedule_exactly(self):
        rows = pd.DataFrame({"update": [1, 1, 2], "slot": [0, 1, 0], "level": [1, 0, 4],
                             "augmentation": ["brightness", "identity", "gamma"], "value_0": [1.01, 1., .94]})
        geometry = geometric_schedule(rows, 42)
        pd.testing.assert_frame_equal(rows, geometry[rows.columns])
        pd.testing.assert_frame_equal(geometry, geometric_schedule(rows, 42))

    def test_final_schedule_retains_horizon_on_full_training_roster(self):
        settings, cfg, roster = final_inputs()
        self.assertEqual((len(roster), roster.patient_id.nunique()), (24588, 12294))
        self.assertTrue(roster.split.eq("train").all())
        self.assertEqual((settings["updates"], settings["views_per_batch"], settings["head_only_updates"]), (10000, 40, 20))
        self.assertEqual(settings["evaluate_at"], [])
        self.assertEqual(TARGETS, (("C", 1200), ("D", 1200), ("D", 6000)))
        self.assertEqual(cfg["temperature"], .1)
        self.assertAlmostEqual(learning_rate_factor(6000, settings["updates"], settings["schedule"]), .6501344202803414)


if __name__ == "__main__":
    unittest.main()
