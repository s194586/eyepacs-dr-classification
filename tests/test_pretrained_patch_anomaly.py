"""Small synthetic regressions for the frozen EyePACS patch pipeline."""

import unittest

import numpy as np
import pandas as pd
import torch
from torchvision.models import wide_resnet50_2

from src.feature_anomaly import FeatureStandardizer, LocalMemoryReference, sample_masked_local_embeddings
from src.pretrained_patch_anomaly import (
    FrozenWideResNet, RetinalPatchDataset, align_centers, coreset_indices, eligible_patch_cells,
    fit_bank, local_embeddings, patch_descriptors, pixel_heatmap, score_patches, verify_manifest,
)


class PretrainedPatchTests(unittest.TestCase):
    def test_512_backbone_and_embedding_shapes_and_frozen_parameters(self):
        model = FrozenWideResNet(wide_resnet50_2(weights=None))
        self.assertFalse(model.training)
        self.assertFalse(model.layer2.training)
        self.assertFalse(any(param.requires_grad for param in model.parameters()))
        with torch.inference_mode():
            fine, coarse = model(torch.zeros(1, 3, 512, 512))
            self.assertEqual(fine.shape, (1, 512, 64, 64))
            self.assertEqual(coarse.shape, (1, 1024, 32, 32))
            self.assertEqual(local_embeddings(fine, coarse, "matched").shape, (1, 1536, 64, 64))
            self.assertEqual(local_embeddings(fine, coarse, "patchcore").shape, (1, 1024, 64, 64))

    def test_alignment_preserves_shared_centers_and_native_patches_are_explicit(self):
        coarse = torch.tensor([[[[0., 10.], [20., 30.]]]])
        aligned = align_centers(coarse, (4, 4), 16, 8)
        torch.testing.assert_close(aligned[0, 0, ::2, ::2], coarse[0, 0])
        self.assertEqual(aligned[0, 0, 1, 1].item(), 15)
        self.assertEqual(aligned[0, 0, 3, 3].item(), 30)
        patches = patch_descriptors(coarse, dimension=9)
        expected = torch.tensor([0, 0, 0, 0, 0, 10, 0, 20, 30], dtype=torch.float32)
        torch.testing.assert_close(patches[0, :, 0, 0], expected)

    def test_eligible_patch_support_and_pixel_heatmap_exclude_invalid_regions(self):
        fov = torch.ones(1, 1, 128, 128, dtype=torch.bool)
        before = eligible_patch_cells(fov)
        self.assertTrue(before[0, 8, 8])
        self.assertFalse(before[0, 0, 0])
        fov[0, 0, 64, 93] = False
        cells = eligible_patch_cells(fov)
        self.assertFalse(cells[0, 8, 8])  # One invalid input pixel in its 59-pixel support.
        a_map = torch.full(cells.shape[-2:], 0.5).masked_fill(~cells[0], torch.nan)
        heat = pixel_heatmap(a_map, fov[0, 0])
        self.assertEqual(heat.shape, (128, 128))
        self.assertTrue(heat[64, 93].isnan())
        self.assertTrue(heat[0, 0].isnan())
        torch.testing.assert_close(heat[heat.isfinite()], torch.full_like(heat[heat.isfinite()], 0.5))

    def test_chunked_knn_map_and_all_image_aggregations(self):
        features = torch.tensor([[[[0., 2., 9.]], [[0., 0., 9.]]]])
        valid = torch.tensor([[[True, True, False]]])
        bank = np.array([[0., 0.], [1., 0.]], dtype=np.float32)
        reference = LocalMemoryReference(FeatureStandardizer(np.zeros(2), np.ones(2)), bank, False, 2)
        scores, distance = score_patches(features, valid, reference, torch.from_numpy(bank), 1, 1)
        torch.testing.assert_close(distance[valid], torch.tensor([0., 1.]))
        self.assertTrue(distance[~valid].isnan().all())
        self.assertEqual(scores["local_knn_max"].item(), 1)
        self.assertEqual(scores["local_knn_top5pct_mean"].item(), 1)
        self.assertEqual(scores["local_knn_mean"].item(), .5)

    def test_deterministic_candidate_sampling_and_memory_reduction(self):
        features = torch.arange(40, dtype=torch.float32).reshape(2, 2, 2, 5)
        valid = torch.ones(2, 2, 5, dtype=torch.bool)
        first = sample_masked_local_embeddings(features, valid, patches_per_image=3,
                                                random_generator=np.random.default_rng(42))
        repeat = sample_masked_local_embeddings(features, valid, patches_per_image=3,
                                                 random_generator=np.random.default_rng(42))
        np.testing.assert_array_equal(first, repeat)
        for mode in ("random", "coreset"):
            a = fit_bank(first, 4, 42, mode, "cpu")
            b = fit_bank(first, 4, 42, mode, "cpu")
            self.assertEqual(a.memory_bank.shape, (4, 2))
            np.testing.assert_array_equal(a.memory_bank, b.memory_bank)
        indices = coreset_indices(np.ones((10, 4), dtype=np.float32), 5, 42, "cpu", projection_dim=2)
        self.assertEqual(len(set(indices)), 5)

    def test_fit_and_validation_manifest_roles_are_checked_before_image_io(self):
        columns = ["image", "patient_id", "split", "level", "binary_label"]
        labels = pd.DataFrame([
            ("a_left", "a", "train", 0, 0), ("b_left", "b", "val", 0, 0),
            ("c_left", "c", "test", 0, 0), ("d_left", "d", "train", 2, 1),
        ], columns=columns)
        self.assertEqual(len(verify_manifest(labels.iloc[:1], labels, "train")), 1)
        for row, role in ((1, "train"), (2, "val"), (3, "train")):
            with self.subTest(row=row, role=role), self.assertRaises(ValueError):
                RetinalPatchDataset(labels.iloc[[row]], "absent-image-folder", role, .02)
        with self.assertRaisesRegex(ValueError, "canonical"):
            verify_manifest(labels.iloc[[2]].assign(split="val"), labels, "val")
        with self.assertRaisesRegex(ValueError, "canonical"):
            verify_manifest(labels.iloc[[0]].assign(patient_id="fake"), labels, "train")


if __name__ == "__main__":
    unittest.main()
