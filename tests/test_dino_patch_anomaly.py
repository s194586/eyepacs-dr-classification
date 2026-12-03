"""Geometry, scoring, and split checks without downloading or training an encoder."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import torch
from torch import nn

from scripts.evaluate_dino_patch_anomaly import GLOBAL, TOP5, load_inputs, ranking_reports
from src.dino_patch_anomaly import (
    ENCODERS, INTERMEDIATE_BLOCK, MEAN, STD, FrozenDINOPatches, extract_positions, prepare_patch_grid,
    render_patch_heatmap, sample_positions, tokens_to_grid, validate_cohorts,
)
from src.feature_anomaly import FeatureStandardizer, LocalMemoryReference
from src.pretrained_patch_anomaly import SCORE_NAMES, score_patches


class FakeBackbone(nn.Module):
    """Supply known official-interface outputs without model weights or inference."""

    def __init__(self, norm_name):
        super().__init__()
        self.config = SimpleNamespace(num_register_tokens=4)
        setattr(self, norm_name, lambda tensor: tensor + 7)
        self.sequence = torch.arange(27, dtype=torch.float32).reshape(1, 9, 3)

    def forward(self, pixel_values, output_hidden_states, return_dict):
        self.pixels = pixel_values
        self.requested_hidden = output_hidden_states
        self.requested_dict = return_dict
        hidden = tuple(self.sequence + 10 * block for block in range(13)) if output_hidden_states else None
        return SimpleNamespace(last_hidden_state=self.sequence + 101, hidden_states=hidden)


class FeatureTests(unittest.TestCase):
    def test_prefix_excludes_cls_and_all_register_tokens_from_row_major_grid(self):
        seq = torch.tensor([[-99., -95, -94, -93, -92, 1, 2, 3, 4, 5, 6]])[..., None]
        actual = tokens_to_grid(seq, (2, 3), 4)
        torch.testing.assert_close(actual, torch.tensor([[[[1., 2, 3], [4, 5, 6]]]]))

    def test_unexpected_token_count_raises(self):
        with self.assertRaisesRegex(ValueError, "Unexpected token sequence"):
            tokens_to_grid(torch.zeros(1, 10, 3), (2, 2), 4)

    def test_both_official_interfaces_apply_norm_to_block_six_and_keep_final_cls(self):
        for name, norm_name in (("dinov3", "norm"), ("dinov2-registers", "layernorm")):
            with self.subTest(model=name):
                spec = ENCODERS[name]
                stub = FakeBackbone(norm_name)
                encoder = FrozenDINOPatches(stub, spec)
                rgb = torch.zeros(1, 3, 2 * spec.patch_size, 2 * spec.patch_size)
                outputs, cls = encoder(rgb, ("intermediate", "final", "combined"))
                inter = tokens_to_grid(stub.sequence + 10 * INTERMEDIATE_BLOCK + 7, (2, 2), 4)
                final = tokens_to_grid(stub.sequence + 101, (2, 2), 4)
                torch.testing.assert_close(outputs["intermediate"], inter)
                torch.testing.assert_close(outputs["final"], final)
                torch.testing.assert_close(outputs["combined"], torch.cat((inter, final), 1))
                torch.testing.assert_close(cls, stub.sequence[:, 0] + 101)
                torch.testing.assert_close(stub.pixels[0, :, 0, 0], -torch.tensor(MEAN) / torch.tensor(STD))
                self.assertTrue(stub.requested_dict and stub.requested_hidden)
                encoder(rgb, ("final",))
                self.assertFalse(stub.requested_hidden)

    def test_patch_alignment_is_required_before_forward(self):
        spec = ENCODERS["dinov3"]
        with self.assertRaisesRegex(ValueError, "patch-aligned"):
            FrozenDINOPatches(FakeBackbone("norm"), spec)(torch.zeros(1, 3, 17, 16), ("final",))


class SpatialTests(unittest.TestCase):
    def test_padding_and_fov_eligibility_preserve_rgb_and_exclude_partial_blocks(self):
        rgb = torch.arange(60.).view(1, 3, 4, 5)
        fov = torch.ones(1, 1, 4, 5, dtype=torch.bool)
        fov[0, 0, 0, 0] = False
        padded, cells = prepare_patch_grid(rgb, fov, 2)
        self.assertEqual(padded.shape, (1, 3, 4, 6))
        torch.testing.assert_close(padded[..., :5], rgb)
        self.assertEqual(int(torch.count_nonzero(padded[..., 5])), 0)
        torch.testing.assert_close(cells, torch.tensor([[[False, True, False], [True, True, False]]]))

    def test_requested_resolutions_follow_both_native_patch_sizes(self):
        for model, expected in (("dinov3", (32, 48, 64)), ("dinov2-registers", (37, 55, 74))):
            for size, width in zip((512, 768, 1024), expected):
                rgb = torch.zeros(1, 3, size, size)
                fov = torch.ones(1, 1, size, size, dtype=torch.bool)
                _, cells = prepare_patch_grid(rgb, fov, ENCODERS[model].patch_size)
                self.assertEqual(cells.shape[-2:], (width, width))
                self.assertEqual(cells.sum().item(), (size // ENCODERS[model].patch_size) ** 2)

    def test_heatmap_centers_and_invalid_support(self):
        values = torch.tensor([[1., 3., torch.nan], [5., 7., torch.nan]])
        fov = torch.ones(6, 8, dtype=torch.bool)
        fov[0, 0] = False
        heat = render_patch_heatmap(values, fov, 3)
        self.assertEqual(heat.shape, fov.shape)
        self.assertTrue(torch.isnan(heat[0, 0]))
        self.assertTrue(torch.isnan(heat[:, 6:]).all())
        torch.testing.assert_close(heat[1, [1, 4]], torch.tensor([1., 3.]))
        torch.testing.assert_close(heat[4, [1, 4]], torch.tensor([5., 7.]))

    def test_reference_sampling_is_exact_unique_deterministic_and_shared(self):
        mask = torch.ones((8, 8), dtype=torch.bool)
        mask[:2, :] = False
        first = sample_positions(mask, np.random.default_rng(42))
        second = sample_positions(mask, np.random.default_rng(42))
        torch.testing.assert_close(first, second)
        self.assertEqual(len(torch.unique(first)), 32)
        self.assertTrue(mask.flatten()[first].all())
        value = torch.arange(64.).view(1, 8, 8)
        combined = torch.cat([value, value + 64])
        selected = extract_positions(combined, first)
        np.testing.assert_array_equal(selected[:, 0], first.numpy())
        np.testing.assert_array_equal(selected[:, 1], first.numpy() + 64)
        with self.assertRaisesRegex(ValueError, "require 32"):
            sample_positions(mask[:1], np.random.default_rng(42))


class ProtocolTests(unittest.TestCase):
    def test_aggregation_uses_exact_distances_and_ceiling_for_top_five_percent(self):
        features = torch.arange(22.).reshape(1, 1, 1, 22)
        eligible = torch.ones(1, 1, 22, dtype=torch.bool)
        eligible[..., -1] = False
        bank = LocalMemoryReference(FeatureStandardizer(np.zeros(1), np.ones(1)), np.zeros((1, 1), np.float32),
                                    False, 1)
        scores, distances = score_patches(features, eligible, bank, torch.from_numpy(bank.memory_bank), 3, 1)
        self.assertEqual(scores["local_knn_max"].item(), 20)
        self.assertEqual(scores["local_knn_mean"].item(), 10)
        self.assertEqual(scores[TOP5].item(), 19.5)
        self.assertTrue(torch.isnan(distances[..., -1]).all())

    def test_validation_guard_rejects_held_out_role_and_patient_intersection(self):
        data = pd.DataFrame({
            "image": ["1_left", "1_right", "2_left"], "patient_id": ["1", "1", "2"],
            "split": ["train", "val", "test"], "level": [0, 0, 0], "binary_label": [0, 0, 0],
        })
        with self.assertRaisesRegex(ValueError, "patients overlap"):
            validate_cohorts(data, data.iloc[:1], data.iloc[1:2])
        with self.assertRaises(ValueError):
            validate_cohorts(data, data.iloc[:1], data.iloc[2:])

    def test_metadata_reuses_full_reference_and_exact_severity_stratified_pilot(self):
        reference, pilot, baseline, threshold, _ = load_inputs("pilot")
        self.assertEqual((len(reference), len(pilot), len(baseline)), (250, 128, 128))
        self.assertEqual(pilot.level.value_counts().sort_index().tolist(), [94, 9, 19, 3, 3])
        self.assertTrue(reference.level.eq(0).all())
        self.assertTrue(set(reference.patient_id).isdisjoint(pilot.patient_id))
        self.assertEqual(threshold, .02)

    def test_zero_draw_smoke_summary_and_nonzero_draw_paired_summary(self):
        base = pd.DataFrame({
            "patient_id": ["a", "a", "b", "c", "d", "e"],
            "level": [0, 1, 0, 2, 3, 4], "binary_label": [0, 1, 0, 1, 1, 1],
        })
        for score in SCORE_NAMES:
            base[f"wrn_{score}"] = [0, 1, 0, 1, 1, 1]
            base[f"final_{score}"] = base[f"wrn_{score}"]
        base[GLOBAL] = base[f"wrn_{TOP5}"]
        for draws in (0, 12):
            _, summary = ranking_reports(base, ["final"], draws)
            expected = summary.loc[summary.score.eq(f"final_{TOP5}")]
            self.assertTrue(expected.auc.eq(1).all())
            self.assertTrue(expected.delta_auc.eq(0).all())
            self.assertTrue(expected.auc_low.isna().all() if not draws else expected.auc_low.eq(1).all())


if __name__ == "__main__":
    unittest.main()
