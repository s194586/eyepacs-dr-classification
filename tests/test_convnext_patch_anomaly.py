"""Focused tests for the frozen ConvNeXt EyePACS experiment."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
from torchvision.models import convnext_large

from scripts.evaluate_convnext_patch_anomaly import load_inputs
from src.convnext_patch_anomaly import (
    CHECKPOINT_SHA256, GEOMETRY, Budget, FrozenConvNeXt, align_maps, eligible_cells, fit_nested_bank,
    load_encoder, make_embeddings, nested_bank_indices, nested_positions, nested_reference_order,
    verify_checkpoint,
)
from src.dino_patch_anomaly import render_patch_heatmap
from src.feature_anomaly import FeatureStandardizer, LocalMemoryReference
from src.pretrained_patch_anomaly import score_patches


class CheckpointAndGeometry(unittest.TestCase):
    def test_checksum_gate_rejects_both_wrong_expected_hash_and_wrong_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.pth"
            path.write_bytes(b"not a checkpoint")
            with self.assertRaisesRegex(ValueError, "full official"):
                verify_checkpoint(path, "ea097f82" + "0" * 56)
            with self.assertRaisesRegex(ValueError, "does not match"):
                verify_checkpoint(path, CHECKPOINT_SHA256)

    def test_native_geometry_and_parameter_counts_on_torchvision_architecture(self):
        with torch.device("meta"):
            encoder = FrozenConvNeXt(convnext_large(weights=None), (1, 2, 3))
            images = torch.zeros(1, 3, 512, 512)
        features = encoder(images)
        self.assertEqual({key: tuple(value.shape) for key, value in features.items()},
                         {1: (1, 192, 128, 128), 2: (1, 384, 64, 64), 3: (1, 768, 32, 32)})
        self.assertEqual(encoder.parameter_counts["complete_architecture"], 197767336)
        counts = encoder.parameter_counts["native_stages"]
        self.assertLess(counts[1]["cumulative_parameters_from_input"], counts[2]["cumulative_parameters_from_input"])
        self.assertLess(counts[2]["cumulative_parameters_from_input"], counts[3]["cumulative_parameters_from_input"])
        self.assertFalse(encoder.training)
        self.assertTrue(all(not p.requires_grad for p in encoder.parameters()))

    def test_real_checkpoint_fits_exact_architecture_and_frozen_prefix(self):
        path = os.environ.get("CONVNEXT_PATCH_TEST_WEIGHTS")
        if not path:
            self.skipTest("Set CONVNEXT_PATCH_TEST_WEIGHTS to the verified local checkpoint")
        model = load_encoder(Path(path), CHECKPOINT_SHA256, (1,), torch.device("cpu"))
        with torch.inference_mode():
            result = model(torch.zeros(1, 3, 32, 32))[1]
        self.assertEqual(tuple(result.shape), (1, 192, 8, 8))
        self.assertTrue(torch.isfinite(result).all())
        self.assertFalse(model.training)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))

    def test_theoretical_receptive_fields_and_centers(self):
        self.assertEqual([(g.stride, g.first_center, g.receptive_field) for g in GEOMETRY.values()],
                         [(4, 1.5, 76), (8, 3.5, 224), (16, 7.5, 2824)])
        self.assertEqual([g.receptive_field + 2*g.stride for g in GEOMETRY.values()], [84, 240, 2856])

    def test_alignment_uses_source_center_and_target_center(self):
        source = GEOMETRY[2]
        target = GEOMETRY[1]
        axes = 3.5 + 8 * torch.arange(3)
        values = (axes[:, None] + 2 * axes[None, :])[None, None]
        target_axis = (1.5 + 4 * torch.arange(6)).clamp(3.5, 19.5)
        expected = (target_axis[:, None] + 2*target_axis[None, :])[None, None]
        actual = align_maps(values, source, target, (6, 6))
        torch.testing.assert_close(actual, expected)

    def test_descriptor_widths_and_finer_grid(self):
        direct, neighborhood = ((1, 2), "direct"), ((1, 2), "neighborhood")
        features = {1: torch.ones(1, 192, 8, 8), 2: torch.full((1, 384, 4, 4), 2.)}
        maps = make_embeddings(features, (direct, neighborhood))
        self.assertEqual(maps[direct].shape, (1, 576, 8, 8))
        self.assertEqual(maps[neighborhood].shape, (1, 1024, 8, 8))
        torch.testing.assert_close(maps[direct][:, :192], features[1])
        self.assertTrue(maps[direct][:, 192:].eq(2).all())


class SamplingAndScoring(unittest.TestCase):
    def test_fov_marks_stride_footprints_and_masks_heatmap_boundary(self):
        fov = torch.ones(1, 1, 8, 8, dtype=torch.bool)
        fov[0, 0, 0, 0] = False
        cells = eligible_cells(fov, 4)[0]
        torch.testing.assert_close(cells, torch.tensor([[False, True], [True, True]]))
        distances = torch.tensor([[torch.nan, 1.], [2., 3.]])
        heatmap = render_patch_heatmap(distances, fov[0, 0], 4)
        self.assertTrue(torch.isnan(heatmap[:4, :4]).all())
        self.assertTrue(torch.isfinite(heatmap[4:]).all())

    def test_nested_sampling_is_unique_and_reproducible_for_the_same_eye(self):
        cells = torch.ones(18, 18, dtype=torch.bool)
        cells[0] = False
        short = nested_positions(cells, "1_left", 42, 32)
        long = nested_positions(cells, "1_left", 42, 128)
        torch.testing.assert_close(short, long[:32])
        self.assertEqual(long.unique().numel(), 128)
        self.assertTrue(cells.flatten()[long].all())
        with self.assertRaisesRegex(ValueError, "eligible cells"):
            nested_positions(cells[:1], "1_left", 42, 32)

    def test_same_pool_random_banks_are_nested_and_seeded(self):
        small = nested_bank_indices(Budget(250, 128, 4096), 42)
        large = nested_bank_indices(Budget(250, 128, 16384), 42)
        np.testing.assert_array_equal(small, large[:4096])
        self.assertEqual(len(set(map(tuple, large))), 16384)
        self.assertTrue((large[:, 0] < 250).all() and (large[:, 1] < 128).all())

    def test_train_only_normalization_is_stable_for_constant_and_high_mean_features(self):
        eyes = [np.column_stack((1e6 + np.arange(32) + offset, np.ones(32))).astype(np.float32)
                for offset in (0, 32, 64)]
        bank, _ = fit_nested_bank(eyes, Budget(3, 32, 64), 42)
        all_rows = np.concatenate(eyes).astype(np.float64)
        np.testing.assert_allclose(bank.standardizer.mean, all_rows.mean(0))
        np.testing.assert_allclose(bank.standardizer.scale, [all_rows[:, 0].std(), 1])
        np.testing.assert_allclose(np.linalg.norm(bank.memory_bank, axis=1), 1)
        self.assertTrue(np.isfinite(bank.memory_bank).all())

    def test_chunked_exact_one_nn_ignores_ineligible_cells_and_aggregates(self):
        features = torch.arange(22.).reshape(1, 1, 1, 22)
        mask = torch.ones(1, 1, 22, dtype=torch.bool)
        mask[..., -1] = False
        vectors = torch.tensor([[-50.], [-30.], [0.], [50.]])
        bank = LocalMemoryReference(FeatureStandardizer(np.zeros(1), np.ones(1)), vectors.numpy(), False, 4)
        score, distances = score_patches(features, mask, bank, vectors, 5, 3)
        expected = torch.cdist(torch.arange(21.).view(-1, 1), vectors).amin(1)
        torch.testing.assert_close(distances[mask], expected)
        self.assertTrue(torch.isnan(distances[..., -1]).all())
        self.assertEqual(score["local_knn_max"].item(), 20)
        self.assertEqual(score["local_knn_mean"].item(), 10)
        self.assertEqual(score["local_knn_top5pct_mean"].item(), 19.5)


class CohortTests(unittest.TestCase):
    def test_reference_order_nests_around_archived_250_and_holdout_extension(self):
        anchor, pilot, _, _, _ = load_inputs("pilot", 250)
        larger, extension, _, _, _ = load_inputs("extension", 1000)
        pd.testing.assert_frame_equal(anchor, larger.iloc[:250])
        self.assertEqual((len(pilot), len(extension)), (128, 512))
        self.assertTrue(set(pilot.patient_id).isdisjoint(extension.patient_id))
        self.assertTrue(set(larger.patient_id).isdisjoint(extension.patient_id))
        self.assertTrue(larger.split.eq("train").all() and larger.level.eq(0).all())

    def test_leaked_patient_and_test_eye_are_rejected(self):
        table = pd.DataFrame({"image": ["1_left", "1_right", "2_left"], "patient_id": ["1", "1", "2"],
                              "split": ["train", "val", "test"], "level": [0, 0, 0], "binary_label": [0, 0, 0]})
        with self.assertRaisesRegex(ValueError, "patients overlap"):
            nested_reference_order(table, table.iloc[:1], table.iloc[1:2], 1, 42)
        with self.assertRaises(ValueError):
            nested_reference_order(table, table.iloc[:1], table.iloc[2:], 1, 42)


if __name__ == "__main__":
    unittest.main()
