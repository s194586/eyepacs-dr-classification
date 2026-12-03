import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.evaluate_anomaly_scores import (
    select_validation_only,
    validate_unused_output_directory,
)
from src.anomaly_detection import create_retinal_mask
from src.anomaly_scoring import (
    SCORE_COLUMNS,
    calculate_all_anomaly_scores,
    calculate_pixel_residuals,
    masked_global_mean_scores,
    masked_top_fraction_scores,
    patch_residual_scores,
    validate_per_image_score_table,
)


class LocalizedScoreTests(unittest.TestCase):
    def test_float32_pixel_residual_and_retinal_mask(self) -> None:
        target = torch.zeros(1, 3, 8, 8, dtype=torch.float16)
        target[:, :, 2:6, 2:6] = 0.5
        reconstruction = target.clone()
        reconstruction[:, :, 2:6, 2:6] += 0.25
        residual = calculate_pixel_residuals(target, reconstruction)
        mask = create_retinal_mask(target.float(), threshold=0.02)[:, 0]

        self.assertEqual(residual.dtype, torch.float32)
        self.assertEqual(int(mask.sum()), 16)
        score = masked_global_mean_scores(residual, mask)
        self.assertAlmostEqual(float(score), 0.25, places=6)

    def test_global_score_excludes_high_background_residual(self) -> None:
        residual = torch.full((1, 4, 4), 100.0)
        mask = torch.zeros_like(residual, dtype=torch.bool)
        mask[:, 1:3, 1:3] = True
        residual[:, 1:3, 1:3] = 2.0
        self.assertAlmostEqual(
            float(masked_global_mean_scores(residual, mask)), 2.0
        )

    def test_top_fraction_uses_only_valid_retinal_pixels(self) -> None:
        residual = torch.arange(1, 101, dtype=torch.float32).reshape(1, 10, 10)
        mask = torch.ones_like(residual, dtype=torch.bool)
        top_one = masked_top_fraction_scores(residual, mask, 0.01)
        top_five = masked_top_fraction_scores(residual, mask, 0.05)
        self.assertAlmostEqual(float(top_one), 100.0)
        self.assertAlmostEqual(float(top_five), 98.0)

    def test_patch_max_top_three_and_coverage_exclusion(self) -> None:
        residual = torch.tensor(
            [
                [
                    [1.0, 1.0, 2.0, 2.0],
                    [1.0, 1.0, 2.0, 2.0],
                    [3.0, 3.0, 4.0, 4.0],
                    [3.0, 3.0, 4.0, 4.0],
                ]
            ]
        )
        mask = torch.ones_like(residual, dtype=torch.bool)
        result = patch_residual_scores(
            residual,
            mask,
            patch_size=2,
            min_mask_coverage=0.5,
        )
        self.assertAlmostEqual(float(result["maximum"]), 4.0)
        self.assertAlmostEqual(float(result["top_k_mean"]), 3.0)
        np.testing.assert_allclose(
            result["patch_map"].numpy(),
            np.array([[[1.0, 2.0], [3.0, 4.0]]]),
        )

        mask[:, :2, :2] = False
        excluded = patch_residual_scores(
            residual,
            mask,
            patch_size=2,
            min_mask_coverage=0.5,
        )
        self.assertTrue(torch.isnan(excluded["patch_map"][0, 0, 0]))
        self.assertAlmostEqual(float(excluded["top_k_mean"]), 3.0)

    def test_all_methods_return_one_score_per_image(self) -> None:
        originals = torch.rand(2, 3, 64, 64)
        reconstructions = originals * 0.9
        residuals = calculate_pixel_residuals(originals, reconstructions)
        masks = torch.ones(2, 64, 64, dtype=torch.bool)
        scores, patch_maps = calculate_all_anomaly_scores(residuals, masks)

        self.assertEqual(tuple(scores), SCORE_COLUMNS)
        self.assertTrue(all(values.shape == (2,) for values in scores.values()))
        self.assertEqual(patch_maps[16].shape, (2, 4, 4))
        self.assertEqual(patch_maps[32].shape, (2, 2, 2))

        table = pd.DataFrame(
            {
                "image": ["a_left", "b_right"],
                **{name: values.numpy() for name, values in scores.items()},
            }
        )
        validate_per_image_score_table(table, ["a_left", "b_right"])


class EvaluationSafetyTests(unittest.TestCase):
    def test_validation_selection_cannot_include_test_rows(self) -> None:
        split_frame = pd.DataFrame(
            {
                "image": ["1_left", "2_left", "3_left", "4_left"],
                "patient_id": ["1", "2", "3", "4"],
                "level": [1, 0, 0, 2],
                "split": ["train", "val", "test", "val"],
            }
        )
        validation = select_validation_only(split_frame)
        self.assertEqual(validation["image"].tolist(), ["2_left", "4_left"])
        self.assertEqual(set(validation["split"]), {"val"})

    def test_nonempty_output_directory_is_never_modified(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "existing_result"
            output_dir.mkdir()
            protected_file = output_dir / "result.csv"
            protected_file.write_bytes(b"protected-result\n")
            original_bytes = protected_file.read_bytes()
            original_mtime = protected_file.stat().st_mtime_ns

            with self.assertRaises(FileExistsError):
                validate_unused_output_directory(output_dir)

            self.assertEqual(protected_file.read_bytes(), original_bytes)
            self.assertEqual(protected_file.stat().st_mtime_ns, original_mtime)


if __name__ == "__main__":
    unittest.main()
