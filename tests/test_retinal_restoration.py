import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.retinal_restoration_corruption import FAMILIES, GENERALIZATION, MATCHED, corrupt_fundus
from src.retinal_restoration_data import (
    DEFAULT_MANIFEST, HealthyTextureDonors, RestorationDataset, hog_visualization, load_protocol,
)
from src.retinal_restoration_evaluation import PRIMARY_SCORE, evaluate_real, evaluate_synthetic, real_endpoints
from src.retinal_restoration_model import (
    ModelSpec, RetinalRestorationAutoencoder, balanced_region_mean, restoration_loss,
    ssim_discrepancy, wdmt_alpha, wdmt_blend,
)


def fundus(size=128):
    y, x = np.ogrid[:size, :size]
    field = (y - size / 2)**2 + (x - size / 2)**2 < (size * 0.43)**2
    rgb = np.stack(np.broadcast_arrays(100 + 80 * x / size, 63 + 45 * y / size, 42 + 20 * x / size), axis=2)
    return (rgb * field[..., None]).astype(np.uint8), field


def eye_frame(split, level):
    return pd.DataFrame([{"image": "1_left", "patient_id": "1", "split": split, "level": level}])


class RestorationModelsTest(unittest.TestCase):
    def test_models_reconstruct_odd_size_rgb_and_skip_ablation(self):
        torch.manual_seed(42)
        rgb = torch.rand(2, 3, 33, 47)
        no_skip = RetinalRestorationAutoencoder(ModelSpec("restoration", 4))
        controlled = RetinalRestorationAutoencoder(ModelSpec("restoration", 4, skip_strength=0.25))
        controlled.load_state_dict(no_skip.state_dict())
        wdmt = RetinalRestorationAutoencoder(ModelSpec("wdmt", 4, hog=True))
        restored = no_skip(rgb)
        self.assertEqual(restored.shape, rgb.shape)
        self.assertTrue(((0 <= restored) & (restored <= 1)).all())
        self.assertFalse(torch.allclose(restored, controlled(rgb)))
        reconstruction, hog_prediction = wdmt.forward_with_hog(rgb, alpha=0.4)
        self.assertEqual(reconstruction.shape, rgb.shape)
        self.assertEqual(hog_prediction.shape, (2, 1, 33, 47))
        self.assertTrue(torch.equal(wdmt(rgb), wdmt(rgb, alpha=0)))
        with self.assertRaisesRegex(ValueError, "RGB"):
            no_skip(torch.rand(2, 4, 33, 47))

    def test_weight_decay_blend_and_detached_gradient(self):
        self.assertEqual([wdmt_alpha(i) for i in (0, 1, 10, 19, 20, 40)], [1, .95, .5, .05, 0, 0])
        decoded = torch.full((1, 1, 2, 2), 3.0, requires_grad=True)
        encoded = torch.full_like(decoded, 1.0, requires_grad=True)
        joined = wdmt_blend(decoded, encoded, 0.25)
        torch.testing.assert_close(joined[:, 0], torch.full((1, 2, 2), 2.5))
        torch.testing.assert_close(joined[:, 1:], decoded)
        joined.sum().backward()
        torch.testing.assert_close(decoded.grad, torch.full_like(decoded, 0.75))
        torch.testing.assert_close(encoded.grad, torch.full_like(encoded, 0.25))
        self.assertTrue(torch.equal(wdmt_blend(decoded, None, 0), decoded.repeat(1, 2, 1, 1)))

    def test_ssim_and_balanced_loss(self):
        target = torch.full((1, 3, 21, 21), 0.5)
        prediction = target.clone()
        prediction[:, :, 9:12, 9:12] *= 0.5
        prediction.requires_grad_()
        mask = torch.zeros((1, 21, 21), dtype=torch.bool)
        mask[:, 9:12, 9:12] = True
        field = torch.ones_like(mask)
        similarity = ssim_discrepancy(target, target)
        torch.testing.assert_close(similarity, torch.zeros_like(similarity), atol=1e-6, rtol=0)
        discrepancy = ssim_discrepancy(target, prediction)
        self.assertGreater(discrepancy[0, 10, 10].item(), discrepancy[0, 0, 0].item())
        balanced = restoration_loss(prediction, target, mask, field, region_balanced=True)
        ordinary = restoration_loss(prediction, target, mask, field, region_balanced=False)
        self.assertGreater(balanced.item(), ordinary.item())
        balanced.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        error = torch.tensor([[[9., 1., 1., 100.]], [[3., 3., 3., 100.]]])
        regions = torch.tensor([[[True, False, False, False]], [[False, False, False, False]]])
        valid = torch.tensor([[[True, True, True, False]]]).expand_as(regions)
        torch.testing.assert_close(balanced_region_mean(error, regions, valid), torch.tensor([5., 3.]))


class RestorationDataTest(unittest.TestCase):
    def test_correct_mask_and_deterministic_profiles_for_all_families(self):
        rgb, field = fundus()
        original = rgb.copy()
        donor = (np.fliplr(rgb).copy(), np.fliplr(field).copy())
        for family in FAMILIES:
            with self.subTest(family=family):
                args = rgb, field, family
                matched = corrupt_fundus(*args, np.random.default_rng(19), MATCHED, donor)
                repeated = corrupt_fundus(*args, np.random.default_rng(19), MATCHED, donor)
                shifted = corrupt_fundus(*args, np.random.default_rng(19), GENERALIZATION, donor)
                for result in (matched, shifted):
                    self.assertTrue(result.mask.any())
                    np.testing.assert_array_equal(result.original, original)
                    np.testing.assert_array_equal(result.mask, (result.corrupted != original).any(axis=2))
                    np.testing.assert_array_equal(result.corrupted[~result.mask], original[~result.mask])
                    self.assertFalse((result.mask & ~field).any())
                np.testing.assert_array_equal(matched.corrupted, repeated.corrupted)
                self.assertFalse(np.array_equal(matched.corrupted, shifted.corrupted))
        clean = corrupt_fundus(rgb, field, "clean", np.random.default_rng(19))
        self.assertFalse(clean.mask.any())
        np.testing.assert_array_equal(clean.corrupted, original)
        empty = corrupt_fundus(rgb, np.zeros_like(field), "perlin", np.random.default_rng(19))
        self.assertFalse(empty.mask.any())

    def test_healthy_boundary_and_archived_split(self):
        train, validation = load_protocol(DEFAULT_MANIFEST)
        self.assertEqual((len(train), validation.level.eq(0).sum(), len(validation)), (18070, 3865, 5268))
        self.assertEqual(set(train.level), {0})
        self.assertTrue(set(train.patient_id).isdisjoint(validation.patient_id))
        for split, grade in (("train", 1), ("val", 0), ("test", 0)):
            with self.subTest(split=split, grade=grade), self.assertRaisesRegex(ValueError, "DR0 training"):
                HealthyTextureDonors(eye_frame(split, grade), Path("unused"))
        with self.assertRaisesRegex(ValueError, "DR0 validation"):
            RestorationDataset(eye_frame("val", 2), Path("unused"), role="healthy_validation", seed=42)
        with self.assertRaisesRegex(ValueError, "only archived validation"):
            RestorationDataset(eye_frame("test", 0), Path("unused"), role="real_validation", seed=42)

    def test_validation_epoch_invariance_and_hog_target(self):
        rgb, field = fundus()
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
        with patch("src.retinal_restoration_data._read_eye", return_value=(rgb, tensor, torch.from_numpy(field))):
            validation = RestorationDataset(eye_frame("val", 0), Path("unused"), role="healthy_validation",
                                            seed=42001, family="perlin")
            first = validation[0]
            validation.set_epoch(3)
            self.assertTrue(torch.equal(first["observed"], validation[0]["observed"]))
            training = RestorationDataset(eye_frame("train", 0), Path("unused"), role="train", seed=42,
                                          family="perlin", clean_probability=1)
            self.assertFalse(training[0]["mask"].any())
            self.assertTrue(torch.equal(training[0]["original"], training[0]["observed"]))
        hog = hog_visualization(rgb, 8)
        self.assertEqual(hog.shape, (1, *rgb.shape[:2]))
        self.assertGreater(hog.max().item(), 0)
        self.assertFalse(hog_visualization(np.zeros_like(rgb), 4).any())


class RestorationEvaluationTest(unittest.TestCase):
    def test_oracle_restoration_and_native_artifacts(self):
        size = 64
        original = torch.full((1, 3, size, size), 0.4)
        observed = original.clone()
        mask = torch.zeros((1, size, size), dtype=torch.bool)
        mask[:, 20:30, 30:40] = True
        observed[:, :, 20:30, 30:40] = 0.6
        batch = {"original": original, "observed": observed, "mask": mask, "field": torch.ones_like(mask),
                 "image": ["fixture_left"], "level": [0], "split": ["val"], "patient_id": ["fixture"],
                 "family": ["perlin"], "requested_family": ["perlin"]}
        device = torch.device("cpu")

        class Oracle(torch.nn.Module):
            def forward(self, rgb):
                return rgb.new_full(rgb.shape, 0.4)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            frame = evaluate_synthetic(Oracle(), [batch], device, False, "matched", root / "synthetic", 1)
            eye = frame.iloc[0]
            self.assertEqual(eye.pixel_l1_roc_auc, 1)
            self.assertEqual(eye.pixel_l1_ap, 1)
            self.assertEqual(eye.affected_mae_fraction_removed, 1)
            self.assertEqual(eye.unaffected_mae, 0)
            folder = root / "synthetic" / "fixture_left"
            with Image.open(folder / "synthetic_mask.png") as image:
                np.testing.assert_array_equal(np.array(image) == 255, mask[0].numpy())
            with np.load(folder / "maps.npz") as maps:
                self.assertEqual(maps["absolute_residual"].shape, (size, size))
                self.assertEqual(maps["ssim_discrepancy"].dtype, np.float32)
            real, score_names = evaluate_real(Oracle(), [batch], device, False, root / "real", 1)
            self.assertIn(PRIMARY_SCORE, score_names)
            self.assertAlmostEqual(real.iloc[0][PRIMARY_SCORE], 0.2)
            self.assertFalse((root / "real" / "fixture_left" / "synthetic_mask.png").exists())

    def test_primary_exploratory_and_paired_patient_reports(self):
        frame = pd.DataFrame({"level": [0, 0, 1, 2, 3, 4], "binary_label": [0, 0, 1, 1, 1, 1],
                              "patient_id": ["a", "b", "a", "c", "d", "e"], "field_pixels": [100] * 6,
                              PRIMARY_SCORE: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                              "reference": [0.5, 0.6, 0.3, 0.4, 0.2, 0.1]})
        endpoints = real_endpoints(frame, [PRIMARY_SCORE], 30, 42, history=("reference",))
        primary = endpoints["dr0_vs_dr1_to_4"]
        self.assertEqual(primary["eyes"], 6)
        self.assertEqual(primary["patients"], 5)
        self.assertEqual(endpoints["dr0_vs_dr2_to_4"]["eyes"], 5)
        pair = primary["paired_patient_bootstrap"]["reference"]
        self.assertGreater(pair["bootstrap_valid_draws"], 0)
        self.assertEqual(pair["delta_variant_minus_reference"]["roc_auc"]["value"], 1)
        self.assertEqual(primary["scores"][PRIMARY_SCORE]["auc_level_0_vs_level"], {1: 1, 2: 1, 3: 1, 4: 1})


if __name__ == "__main__":
    unittest.main()
