"""Focused frozen V2 regression tests. No EyePACS reads or optimization steps."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from scripts.evaluate_frozen_v2 import parse_args, score_groups
from scripts.evaluate_inpainting_autoencoder import parse_args as parse_single_evaluation
from src.frozen_v2_evaluation import create_output, paired_summary, read_reference_scores, score_summary
from src.frozen_v2_features import _fit_references, encoder_view, visible_feature_cells
from src.frozen_v2_residuals import border_scores, distance_inside_fov, paired_map_statistics
from src.inpainting_anomaly import STRIDE_ALIGNED_OFFSETS, aggregate_scores, inference_masks, masked_reconstruction
from src.inpainting_autoencoder_model import InpaintingAutoencoder
from src.inpainting_experiment import SCORE_NAMES


class BorderSensitivityTests(unittest.TestCase):
    def test_euclidean_distance_includes_image_edges_and_diagonal(self):
        valid = np.ones((8, 8), dtype=bool)
        valid[2, 2] = False
        distance = distance_inside_fov(valid)
        self.assertEqual(distance[0, 7], 1)
        self.assertEqual(distance[2, 2], 0)
        self.assertAlmostEqual(float(distance[3, 3]), np.sqrt(2))

    def test_border_changes_scores_and_neither_coverage_nor_residual(self):
        valid = torch.ones(1, 1, 8, 8, dtype=torch.bool)
        distance = torch.from_numpy(distance_inside_fov(valid[0, 0].numpy()))[None, None]
        coverage = valid.float()
        residual = torch.where(distance == 1, .5, .1)
        scores = aggregate_scores(residual, coverage, valid, patch_size=2)
        results, area, error = border_scores(
            {"anomaly_map": residual, "coverage": coverage, "scores": scores},
            valid, distance, (0, 1, 4), patch_size=2, top_k=5,
        )
        self.assertIs(results[0]["mean"], scores["mean"])
        self.assertEqual(area.item(), 64)
        self.assertAlmostEqual(error.item(), 17.6, places=5)
        self.assertAlmostEqual(results[1]["mean"].item(), .1)
        self.assertAlmostEqual(results[1]["area_excluded_fraction"].item(), 28/64)
        self.assertAlmostEqual(results[1]["residual_excluded_fraction"].item(), 14/17.6, places=6)
        self.assertTrue(torch.isnan(results[4]["mean"]))
        self.assertTrue(torch.all(coverage == 1))
        self.assertEqual((residual == .5).sum().item(), 28)

    def test_undersized_regions_keep_pixel_scores_and_preserve_legacy_error(self):
        residual = torch.ones(1, 1, 8, 8)
        valid = torch.zeros_like(residual, dtype=torch.bool)
        valid[..., 3, 3] = True
        with self.assertRaisesRegex(ValueError, "No adequately measured patches"):
            aggregate_scores(residual, residual, valid, patch_size=4)
        scores = aggregate_scores(residual, residual, valid, patch_size=4, allow_empty_region=True)
        self.assertEqual(scores["mean"].item(), 1)
        self.assertEqual(scores["top5pct"].item(), 1)
        self.assertTrue(torch.isnan(scores["patch_max"]))
        self.assertTrue(torch.isnan(scores["patch_topk"]))


class PatternComparisonTests(unittest.TestCase):
    def test_four_masks_are_the_first_cycle_of_sixteen(self):
        valid = torch.ones(1, 1, 64, 64, dtype=torch.bool)
        valid[..., :5, :7] = False
        four = list(inference_masks(valid, patch_size=16, patterns=4, seed=42))
        sixteen = list(inference_masks(valid, patch_size=16, patterns=16, seed=42))
        self.assertTrue(torch.equal(torch.stack(four), torch.stack(sixteen[:4])))
        self.assertTrue(torch.equal(torch.stack(four).sum(0), valid.int()))
        self.assertTrue(torch.equal(torch.stack(sixteen).sum(0), valid.int()*4))

    def test_map_stability_and_grid_seam_on_known_step(self):
        valid = torch.ones(1, 1, 16, 16, dtype=torch.bool)
        valid[..., 0, :] = False
        step = torch.zeros_like(valid, dtype=torch.float32)
        step[..., 8:] = 1
        reference = step.masked_fill(~valid, torch.nan)
        smoothed = (step*.5).masked_fill(~valid, torch.nan)
        result = paired_map_statistics(reference, smoothed, valid, patch_size=8)
        self.assertAlmostEqual(result["residual_map_mae"].item(), .25)
        self.assertAlmostEqual(result["residual_map_rmse"].item(), np.sqrt(.125))
        self.assertAlmostEqual(result["residual_map_pearson_r"].item(), 1, places=6)
        self.assertGreater(result["patterns_4_grid_seam_contrast"].item(), 0)
        self.assertAlmostEqual(result["patterns_16_grid_seam_contrast"].item(),
                               result["patterns_4_grid_seam_contrast"].item()/2)

    def test_aligned_geometry_and_legacy_group_assignments_match_at_seed_42(self):
        size = 512
        valid = torch.ones(1, 1, size, size, dtype=torch.bool)
        original = list(inference_masks(valid, patterns=16))
        aligned = list(inference_masks(valid, patterns=16, mask_schedule="stride-aligned"))
        legacy_offsets = ((0, 0), (2, 6), (23, 12), (19, 26))

        def read_tile_labels(masks, cycle, offset):
            layout = torch.cat(masks[cycle*4:(cycle+1)*4])[:, 0].int().argmax(dim=0)
            y, x = [(torch.arange(size)+shift)//32 for shift in offset]
            centers = [(torch.arange(int(indices[-1])+1)*32-shift+16).clamp(0, size-1)
                       for indices, shift in zip((y, x), offset)]
            tiles = layout[centers[0][:, None], centers[1][None, :]]
            self.assertTrue(torch.equal(layout, tiles[y[:, None], x[None, :]]))
            return tiles

        self.assertTrue(torch.equal(torch.stack(original[:4]), torch.stack(aligned[:4])))
        for cycle, (legacy_offset, aligned_offset) in enumerate(zip(legacy_offsets, STRIDE_ALIGNED_OFFSETS)):
            with self.subTest(cycle=cycle):
                legacy_tiles = read_tile_labels(original, cycle, legacy_offset)
                aligned_tiles = read_tile_labels(aligned, cycle, aligned_offset)
                self.assertTrue(torch.equal(legacy_tiles, aligned_tiles))

    def test_aligned_reconstruction_has_exact_group_coverage_and_hidden_only_average(self):
        class MaskFractionModel(torch.nn.Module):
            def forward(self, inputs):
                fraction = inputs[:, 3:].mean(dim=(2, 3), keepdim=True)
                return fraction.expand_as(inputs[:, :3])

        images = torch.zeros(2, 3, 64, 64)
        field = torch.ones(2, 1, 64, 64, dtype=torch.bool)
        field[0, :, :17, :25] = False
        field[1, :, 35:, 49:] = False
        masks = torch.stack(list(inference_masks(field, patterns=16, mask_schedule="stride-aligned")))
        self.assertTrue(torch.equal(masks.reshape(4, 4, *field.shape).sum(1), field.expand(4, *field.shape)))
        result = masked_reconstruction(
            MaskFractionModel(), images, field, patterns=16, mask_schedule="stride-aligned",
            score_patch_size=8,
        )
        expected = (masks*masks.float().mean(dim=(-2, -1), keepdim=True)).sum(0)/4
        self.assertTrue(torch.equal(result["coverage"], field.float()*4))
        torch.testing.assert_close(result["anomaly_map"][field], expected[field])
        self.assertTrue(result["anomaly_map"][~field].isnan().all())

    def test_aligned_schedule_rejects_incompatible_pattern_count_and_grid(self):
        field = torch.ones(1, 1, 64, 64, dtype=torch.bool)
        for options in ({"patterns": 4}, {"patterns": 16, "patch_size": 16}, {"patterns": 16, "groups": 8}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "Stride-aligned inference"):
                list(inference_masks(field, mask_schedule="stride-aligned", **options))

    def test_comparison_routes_all_three_pairs_and_keeps_aligned_opt_in(self):
        args = ["--checkpoint", "best_model.pt"]
        self.assertEqual(parse_single_evaluation(args).mask_schedule, "original")
        self.assertEqual(parse_single_evaluation([*args, "--mask-schedule", "stride-aligned"]).mask_schedule,
                         "stride-aligned")
        self.assertFalse(parse_args(["patterns", *args]).include_stride_aligned)
        self.assertTrue(parse_args(["patterns", *args, "--include-stride-aligned"]).include_stride_aligned)
        groups, pairs = score_groups(
            "patterns", {"measurements_per_retinal_pixel": {4: 1, 16: 4, "16_aligned": 4}}, {},
        )
        self.assertEqual(list(groups), ["patterns_4", "patterns_16", "patterns_16_aligned"])
        self.assertEqual(pairs, [
            ("patterns_4", "patterns_16", SCORE_NAMES),
            ("patterns_4", "patterns_16_aligned", SCORE_NAMES),
            ("patterns_16", "patterns_16_aligned", SCORE_NAMES),
        ])


class V2FeatureTests(unittest.TestCase):
    def test_mask_rejects_hidden_support_fov_and_pool_halo(self):
        valid = torch.ones(1, 1, 128, 128, dtype=torch.bool)
        hidden = torch.zeros_like(valid)
        hidden[..., 64, 93] = True  # 29 pixels from the center at (64, 64).
        self.assertFalse(visible_feature_cells(valid, hidden, 3)[0, 8, 8])
        self.assertTrue(visible_feature_cells(valid, hidden, 1)[0, 8, 8])
        self.assertFalse(visible_feature_cells(valid, hidden, 3)[0, 0, 8])
        hidden[..., 64, 93] = False
        hidden[..., 64, 94] = True
        self.assertTrue(visible_feature_cells(valid, hidden, 3)[0, 8, 8])
        valid[..., 64, 93] = False
        self.assertFalse(visible_feature_cells(valid, hidden, 3)[0, 8, 8])

    def test_hidden_rgb_cannot_change_masked_encoder_features(self):
        model = InpaintingAutoencoder(4).requires_grad_(False).eval()
        first = torch.zeros(1, 3, 64, 64)
        hidden = torch.zeros((1, 1, 64, 64), dtype=torch.bool)
        hidden[..., 16:32, 16:32] = True
        second = first.masked_fill(hidden, .5)
        with torch.inference_mode():
            maps, masked_a = encoder_view(model, first, hidden, 3, False)
            _, masked_b = encoder_view(model, second, hidden, 3, False)
            _, full_rgb = encoder_view(model, second, torch.zeros_like(hidden), 3, False)
        self.assertEqual(maps[1].shape, (1, 8, 8, 8))
        self.assertEqual(maps[2].shape, (1, 16, 8, 8))
        self.assertTrue(torch.equal(masked_a, masked_b))
        self.assertFalse(torch.equal(masked_a, full_rgb))

    def test_reference_split_is_checked_before_loader_creation(self):
        for split, level in (("train", 1), ("val", 0), ("test", 0)):
            with self.subTest(split=split, level=level), patch("src.frozen_v2_features.make_loader") as loader:
                rows = pd.DataFrame({"split": [split], "level": [level]})
                with self.assertRaisesRegex(ValueError, "healthy training"):
                    _fit_references(None, rows, None, None, None, "masked", None)
                loader.assert_not_called()


class ReportingTests(unittest.TestCase):
    def test_patient_bootstrap_uses_shared_draws_and_complete_pairs(self):
        frame = pd.DataFrame({"patient_id": ["p", "p", "q", "q", "r"], "level": [0, 0, 2, 2, 1],
                              "binary_label": [0, 0, 1, 1, 1],
                              "a": [.1, .2, .4, .6, .5], "b": [.1, .2, .4, .6, np.nan]})
        result = paired_summary(frame, "a", "b", draws=64, seed=42)
        self.assertEqual(result["count"], 4)
        self.assertEqual(result["patients"], 2)
        self.assertGreater(result["bootstrap_valid_draws"], 0)
        self.assertLess(result["bootstrap_valid_draws"], 64)
        self.assertEqual(result["delta_variant_minus_reference"]["roc_auc"]["ci95"], [0, 0])
        self.assertEqual(result["delta_variant_minus_reference"]["average_precision"]["ci95"], [0, 0])
        summary = score_summary(frame, "b", 0, 42)
        self.assertEqual(summary["missing"], 1)
        self.assertTrue(np.isnan(summary["auc_level_0_vs_level"][1]))
        self.assertEqual(summary["auc_level_0_vs_level"][2], 1)

    def test_archive_requires_matching_metadata_and_preserves_subset_order(self):
        rows = pd.DataFrame({"image": ["a_left", "b_right"], "patient_id": ["a", "b"],
                             "split": ["val", "val"], "level": [0, 2], "binary_label": [0, 1]})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"scores.csv"
            rows.assign(score=[.1, .2]).to_csv(path, index=False)
            result = read_reference_scores(path, rows, rows.iloc[::-1], ["score"])
            self.assertEqual(result.score.tolist(), [.2, .1])
            with self.assertRaisesRegex(ValueError, "metadata"):
                read_reference_scores(path, rows.assign(level=[0, 4]), rows, ["score"])

    def test_output_is_exclusive_and_cli_defaults_to_bounded_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"run"
            with patch("src.frozen_v2_evaluation.v2_output", return_value=path):
                self.assertEqual(create_output("patterns"), path)
                with self.assertRaises(FileExistsError):
                    create_output("patterns")
        args = parse_args(["patterns", "--checkpoint", "best_model.pt"])
        self.assertEqual(args.max_validation_samples, 128)


if __name__ == "__main__":
    unittest.main()
