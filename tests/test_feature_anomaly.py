import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.evaluate_feature_anomalies import (
    METHODS,
    prepare_data_frames,
    validate_score_table,
    validate_unused_output_directory,
)
from src.autoencoder_model import ConvolutionalAutoencoder
from src.feature_anomaly import (
    chunked_knn_distances,
    combine_local_feature_maps,
    extract_encoder_feature_maps,
    feature_grid_mask,
    fit_local_memory_reference,
    fit_regularized_mahalanobis,
    global_average_embeddings,
    parse_encoder_layers,
    sample_masked_local_embeddings,
    score_local_feature_maps,
)


class EncoderFeatureTests(unittest.TestCase):
    def test_actual_encoder_stage_selection_and_shapes(self) -> None:
        model = ConvolutionalAutoencoder(base_channels=4, latent_channels=16).eval()
        images = torch.rand(2, 3, 64, 64)
        with torch.inference_mode():
            maps = extract_encoder_feature_maps(model, images, (1, 2, 3))
        self.assertEqual(maps[1].shape, (2, 8, 16, 16))
        self.assertEqual(maps[2].shape, (2, 16, 8, 8))
        self.assertEqual(maps[3].shape, (2, 16, 4, 4))
        pooled = global_average_embeddings(maps[3])
        self.assertEqual(pooled.shape, (2, 16))

        combined = combine_local_feature_maps(maps, (2, 3), pool_kernel=3)
        self.assertEqual(combined.shape, (2, 32, 8, 8))

    def test_layer_parser_rejects_duplicates_and_out_of_range(self) -> None:
        self.assertEqual(parse_encoder_layers("2,3", 4), (2, 3))
        with self.assertRaises(ValueError):
            parse_encoder_layers("2,2", 4)
        with self.assertRaises(ValueError):
            parse_encoder_layers("4", 4)

    def test_feature_mask_excludes_black_background(self) -> None:
        images = torch.zeros(1, 3, 16, 16)
        images[:, :, 4:12, 4:12] = 0.5
        mask = feature_grid_mask(
            images,
            (4, 4),
            retinal_threshold=0.02,
            min_coverage=0.5,
        )
        expected = torch.zeros(1, 4, 4, dtype=torch.bool)
        expected[:, 1:3, 1:3] = True
        self.assertTrue(torch.equal(mask, expected))


class FeatureDistributionTests(unittest.TestCase):
    def test_ledoit_wolf_mahalanobis_is_finite_and_detects_outlier(self) -> None:
        training = np.array(
            [
                [-1.0, -1.0, 0.0],
                [-0.5, -0.4, 0.0],
                [0.4, 0.5, 0.0],
                [1.0, 0.9, 0.0],
            ]
        )
        reference = fit_regularized_mahalanobis(training)
        scores = reference.score(np.array([[0.0, 0.0, 0.0], [10.0, 10.0, 0.0]]))
        self.assertTrue(np.isfinite(scores).all())
        self.assertGreater(scores[1], scores[0])
        self.assertGreaterEqual(reference.shrinkage, 0.0)
        self.assertLessEqual(reference.shrinkage, 1.0)

    def test_masked_reference_patch_sampling(self) -> None:
        feature_map = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
        mask = torch.zeros(1, 4, 4, dtype=torch.bool)
        mask[:, 1:3, 1:3] = True
        sampled = sample_masked_local_embeddings(
            feature_map,
            mask,
            patches_per_image=10,
            random_generator=np.random.default_rng(7),
        )
        self.assertEqual(sampled.shape, (4, 1))
        self.assertEqual(set(sampled[:, 0]), {5.0, 6.0, 9.0, 10.0})

    def test_chunked_knn_matches_full_distance_matrix(self) -> None:
        torch.manual_seed(4)
        queries = torch.rand(7, 5)
        memory = torch.rand(11, 5)
        expected = torch.topk(
            torch.cdist(queries, memory), k=3, largest=False, dim=1
        ).values.mean(dim=1)
        actual = chunked_knn_distances(
            queries,
            memory,
            k=3,
            query_chunk_size=2,
            memory_chunk_size=4,
        )
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    def test_local_knn_scores_features_not_pixel_residuals(self) -> None:
        candidates = np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            dtype=np.float32,
        )
        reference = fit_local_memory_reference(
            candidates,
            maximum_size=4,
            seed=5,
            l2_normalize=False,
        )
        normal = torch.tensor(
            [[[0.0, 1.0], [0.0, 1.0]], [[0.0, 0.0], [1.0, 1.0]]]
        )
        anomalous = torch.full_like(normal, 10.0)
        feature_maps = torch.stack((normal, anomalous))
        valid = torch.ones(2, 2, 2, dtype=torch.bool)
        valid[0, 0, 0] = False
        scores, score_map = score_local_feature_maps(
            feature_maps,
            valid,
            reference,
            torch.from_numpy(reference.memory_bank),
            k=1,
            query_chunk_size=2,
            memory_chunk_size=2,
        )
        self.assertTrue(torch.isnan(score_map[0, 0, 0]))
        self.assertAlmostEqual(float(scores["local_knn_max"][0]), 0.0, places=6)
        self.assertGreater(
            float(scores["local_knn_max"][1]),
            float(scores["local_knn_max"][0]),
        )


class FeatureExperimentSafetyTests(unittest.TestCase):
    def test_references_are_healthy_train_and_validation_has_no_test_rows(self) -> None:
        records = []
        for level in range(5):
            for patient_index in range(20):
                patient = f"{level}_{patient_index}"
                records.extend(
                    [
                        {"image": f"{patient}_left", "level": level},
                        {"image": f"{patient}_right", "level": level},
                    ]
                )
        with tempfile.TemporaryDirectory() as temporary_directory:
            labels_path = Path(temporary_directory) / "labels.csv"
            pd.DataFrame(records).to_csv(labels_path, index=False)
            source_arguments = {
                "seed": 42,
                "train_size": 0.70,
                "val_size": 0.15,
                "test_size": 0.15,
            }
            global_frame, local_frame, validation, _ = prepare_data_frames(
                source_arguments,
                labels_path,
                global_reference_count=8,
                local_reference_count=6,
                maximum_validation_samples=8,
            )
        for reference_frame in (global_frame, local_frame):
            self.assertEqual(set(reference_frame["split"]), {"train"})
            self.assertEqual(set(reference_frame["level"]), {0})
            self.assertFalse(
                set(reference_frame["patient_id"]) & set(validation["patient_id"])
            )
        self.assertEqual(set(validation["split"]), {"val"})
        self.assertEqual(set(validation["binary_label"]), {0, 1})

    def test_score_table_requires_exact_validation_order(self) -> None:
        table = pd.DataFrame(
            {
                "image": ["1_left", "2_right"],
                "split": ["val", "val"],
                "level": [0, 1],
                "binary_label": [0, 1],
                **{method: [0.1, 0.2] for method in METHODS},
            }
        )
        validate_score_table(table, ["1_left", "2_right"])
        with self.assertRaises(RuntimeError):
            validate_score_table(table, ["2_right", "1_left"])
        table.loc[1, "split"] = "test"
        with self.assertRaises(RuntimeError):
            validate_score_table(table, ["1_left", "2_right"])

    def test_nonempty_feature_output_is_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "feature_result"
            output.mkdir()
            protected = output / "comparison.csv"
            protected.write_bytes(b"scientific evidence\n")
            before = protected.read_bytes()
            before_mtime = protected.stat().st_mtime_ns
            with self.assertRaises(FileExistsError):
                validate_unused_output_directory(output)
            self.assertEqual(protected.read_bytes(), before)
            self.assertEqual(protected.stat().st_mtime_ns, before_mtime)


if __name__ == "__main__":
    unittest.main()
