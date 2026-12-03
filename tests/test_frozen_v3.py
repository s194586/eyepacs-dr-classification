import unittest

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.anomaly_scoring import masked_top_fraction_scores
from src.frozen_v3_analysis import localization, paired_rankings, patient_weights
from src.frozen_v3_scoring import (
    FEATURE_LAYERS, PRIMARY_SCORE, _batched_top_one_percent, feature_maps, fit_normalizer, pixel_maps,
)


class FrozenV3ScoreTests(unittest.TestCase):
    def test_constant_field_and_channel_specific_change(self):
        torch.set_num_threads(2)
        field = torch.zeros(1, 32, 32, dtype=torch.bool)
        field[:, 4:28, 4:28] = True
        original = field[:, None].expand(-1, 3, -1, -1).float() * 0.3
        restored = original.clone()
        restored[:, 0] *= 2
        values = pixel_maps(original, restored, field)
        torch.testing.assert_close(values[PRIMARY_SCORE][field], torch.full((576,), 0.1))
        for name, result in values.items():
            if name != PRIMARY_SCORE:
                torch.testing.assert_close(result[field], torch.zeros(576), atol=1e-6, rtol=0)

    def test_one_percent_and_empty_mask(self):
        field = torch.zeros(3, 10, 11, dtype=torch.bool)
        field[0] = True
        field[1, :2] = True
        values = torch.arange(330, dtype=torch.float32).reshape(3, 10, 11)
        expected = masked_top_fraction_scores(values, field, .01).nan_to_num(nan=0)
        torch.testing.assert_close(_batched_top_one_percent(values, field), expected, atol=0, rtol=0)

    def test_shared_channel_normalization_and_cosine_zeros(self):
        first = torch.tensor([[[[1.0, 3.0]], [[2.0, 2.0]]]])
        second = torch.tensor([[[[1.0, 1.0]], [[2.0, 4.0]]]])
        mean = torch.tensor([[[[1.0]], [[2.0]]]])
        std = torch.tensor([[[[2.0]], [[1.0]]]])
        maps = feature_maps(dict.fromkeys(FEATURE_LAYERS, first), dict.fromkeys(FEATURE_LAYERS, second),
                            dict.fromkeys(FEATURE_LAYERS, (mean, std)))
        for layer in FEATURE_LAYERS:
            torch.testing.assert_close(maps[f"{layer}_euclidean"], torch.tensor([[[0.0, (2.5)**.5]]]))
            torch.testing.assert_close(maps[f"{layer}_cosine"], torch.tensor([[[0.0, 1.0]]]))

    def test_normalization_rejects_nontraining_inputs(self):
        with self.assertRaisesRegex(ValueError, "DR0 training"):
            fit_normalizer(None, [{"split": ["val"], "level": torch.zeros(1)}], torch.device("cpu"), False)
        with self.assertRaisesRegex(ValueError, "DR0 training"):
            fit_normalizer(None, [{"split": ["train"], "level": torch.ones(1)}], torch.device("cpu"), False)


class FrozenV3AnalysisTests(unittest.TestCase):
    def test_native_cell_localization_counts_pixel_ties(self):
        values = np.array([[1., 0.], [1., 2.]])
        valid = np.array([[True, True], [False, True]])
        field = np.ones((4, 4), dtype=bool)
        field[0, 0] = False
        changed = np.eye(4, dtype=bool)
        mask = field & valid.repeat(2, 0).repeat(2, 1)
        expanded = values.repeat(2, 0).repeat(2, 1)
        auc, ap, *_ = localization(values, valid, field, changed)
        self.assertAlmostEqual(auc, roc_auc_score(changed[mask], expanded[mask]))
        self.assertAlmostEqual(ap, average_precision_score(changed[mask], expanded[mask]))

    def test_paired_patient_bootstrap_matches_repeated_eye_rows(self):
        frame = pd.DataFrame({
            "patient_id": ["1", "1", "2", "2", "3", "3", "4"],
            PRIMARY_SCORE: [0.2, 0.4, 0.6, 0.6, 0.5, 0.2, 0.8],
            "variant": [0.3, 0.4, 0.4, 0.1, 0.7, 0.3, 0.7],
        })
        label = np.array([0, 1, 0, 1, 1, 0, 1])
        scores = (PRIMARY_SCORE, "variant")
        _, variant = paired_rankings(frame, label, scores, draws=40, seed=5)
        patient, _ = pd.factorize(frame.patient_id, sort=True)
        deltas = []
        for draw in next(patient_weights(4, 40, 5)):
            eye = np.repeat(np.arange(len(frame)), draw[patient])
            if np.unique(label[eye]).size == 2:
                values = [[metric(label[eye], frame[name].to_numpy()[eye])
                           for metric in (roc_auc_score, average_precision_score)] for name in scores]
                deltas.append(np.subtract(values[1], values[0]))
        intervals = np.quantile(deltas, [.025, .975], axis=0)
        self.assertEqual(variant["bootstrap_valid"], len(deltas))
        np.testing.assert_allclose(intervals, [[variant["delta_auc_low"], variant["delta_ap_low"]],
                                                [variant["delta_auc_high"], variant["delta_ap_high"]]])


if __name__ == "__main__":
    unittest.main()
