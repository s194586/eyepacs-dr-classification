import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import torch

from src.anomaly_detection import (
    calculate_anomaly_metrics,
    calculate_ranking_metrics,
    masked_l1_loss,
    masked_l1_per_sample,
    select_anomaly_threshold,
)
from src.autoencoder_checkpoint import (
    atomic_torch_save,
    build_training_checkpoint,
    load_training_checkpoint,
    restore_training_checkpoint,
    validate_experiment_config,
)
from src.autoencoder_dataset import AutoencoderEyePACSDataset
from src.autoencoder_model import ConvolutionalAutoencoder
from scripts.train_autoencoder import (
    parse_args,
    should_compute_validation_metrics,
    summarize_validation_scores,
)


class AutoencoderModelTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.model = ConvolutionalAutoencoder(
            base_channels=4,
            latent_channels=16,
        )

    def test_supported_resolution_shapes_and_output_range(self) -> None:
        self.model.eval()
        with torch.no_grad():
            for image_size in (256, 512):
                inputs = torch.rand(1, 3, image_size, image_size)
                latent = self.model.encode(inputs)
                outputs = self.model.decode(latent)
                self.assertEqual(outputs.shape, inputs.shape)
                self.assertEqual(
                    latent.shape[-2:],
                    (image_size // 16, image_size // 16),
                )
                self.assertGreaterEqual(float(outputs.min()), 0.0)
                self.assertLessEqual(float(outputs.max()), 1.0)

    def test_backward_pass(self) -> None:
        inputs = torch.rand(2, 3, 64, 64)
        outputs = self.model(inputs)
        loss = masked_l1_loss(outputs, inputs)
        loss.backward()
        self.assertTrue(
            any(parameter.grad is not None for parameter in self.model.parameters())
        )

    def test_rejects_non_divisible_resolution(self) -> None:
        with self.assertRaises(ValueError):
            self.model(torch.rand(1, 3, 250, 250))


class MaskedLossAndMetricTests(unittest.TestCase):
    def test_masked_l1_excludes_black_background(self) -> None:
        targets = torch.zeros(1, 3, 8, 8)
        targets[:, :, 2:6, 2:6] = 0.5
        reconstructions = torch.ones_like(targets)
        errors = masked_l1_per_sample(reconstructions, targets)
        self.assertAlmostEqual(float(errors.item()), 0.5, places=6)

    def test_validation_threshold_and_metrics(self) -> None:
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        threshold, objective = select_anomaly_threshold(labels, scores, metric="f1")
        metrics = calculate_anomaly_metrics(labels, scores, threshold)
        self.assertAlmostEqual(threshold, 0.8)
        self.assertAlmostEqual(objective, 1.0)
        self.assertAlmostEqual(metrics["roc_auc"], 1.0)
        self.assertAlmostEqual(metrics["pr_auc"], 1.0)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 1.0)
        self.assertEqual(metrics["tn"], 2)
        self.assertEqual(metrics["tp"], 2)

    def test_validation_ranking_and_class_losses(self) -> None:
        scores = pd.DataFrame(
            {
                "binary_label": [0, 0, 1, 1],
                "anomaly_score": [0.1, 0.2, 0.8, 0.9],
            }
        )
        summary = summarize_validation_scores(scores)
        ranking = calculate_ranking_metrics(
            scores["binary_label"].to_numpy(),
            scores["anomaly_score"].to_numpy(),
        )
        self.assertAlmostEqual(summary["healthy_masked_l1"], 0.15)
        self.assertAlmostEqual(summary["dr_positive_masked_l1"], 0.85)
        self.assertEqual(summary["roc_auc"], ranking["roc_auc"])
        self.assertEqual(summary["pr_auc"], ranking["pr_auc"])

    def test_validation_metric_schedule(self) -> None:
        evaluated = [
            epoch
            for epoch in range(1, 8)
            if should_compute_validation_metrics(epoch, eval_every=3, total_epochs=7)
        ]
        self.assertEqual(evaluated, [1, 3, 6, 7])


class CheckpointTests(unittest.TestCase):
    def test_checkpoint_round_trip_restores_training_and_random_state(self) -> None:
        random.seed(11)
        np.random.seed(11)
        torch.manual_seed(11)

        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        generator = torch.Generator().manual_seed(99)

        loss = model(torch.ones(2, 2)).sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        history = [{"epoch": 1, "val_roc_auc": 0.55}]
        experiment_config = {"image_size": 256, "latent_channels": 64}
        checkpoint = build_training_checkpoint(
            epoch=1,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            best_val_loss=0.2,
            best_epoch=1,
            epochs_without_improvement=0,
            history=history,
            experiment_config=experiment_config,
            train_loader_generator=generator,
        )
        expected_python_random = random.random()
        expected_numpy_random = float(np.random.rand())
        expected_torch_random = torch.rand(1)
        expected_generator_random = torch.rand(1, generator=generator)
        expected_parameters = {
            name: parameter.detach().clone()
            for name, parameter in model.state_dict().items()
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "last_checkpoint.pt"
            atomic_torch_save(checkpoint, checkpoint_path)
            loaded = load_training_checkpoint(checkpoint_path)
            validate_experiment_config(
                loaded["experiment_config"],
                experiment_config,
            )

            restored_model = torch.nn.Linear(2, 1)
            restored_optimizer = torch.optim.AdamW(
                restored_model.parameters(),
                lr=1e-3,
            )
            restored_scaler = torch.amp.GradScaler("cuda", enabled=False)
            restored_generator = torch.Generator().manual_seed(1234)
            metadata = restore_training_checkpoint(
                loaded,
                model=restored_model,
                optimizer=restored_optimizer,
                scaler=restored_scaler,
                train_loader_generator=restored_generator,
            )

            self.assertEqual(metadata["start_epoch"], 2)
            self.assertEqual(metadata["history"], history)
            for name, parameter in restored_model.state_dict().items():
                self.assertTrue(torch.equal(parameter, expected_parameters[name]))
            self.assertAlmostEqual(random.random(), expected_python_random)
            self.assertAlmostEqual(float(np.random.rand()), expected_numpy_random)
            self.assertTrue(torch.equal(torch.rand(1), expected_torch_random))
            self.assertTrue(
                torch.equal(
                    torch.rand(1, generator=restored_generator),
                    expected_generator_random,
                )
            )
            self.assertFalse(checkpoint_path.with_suffix(".pt.tmp").exists())

    def test_incompatible_resume_config_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "latent_channels"):
            validate_experiment_config(
                {"image_size": 256, "latent_channels": 64},
                {"image_size": 256, "latent_channels": 128},
            )

    def test_test_evaluation_is_opt_in(self) -> None:
        with patch.object(sys, "argv", ["train_autoencoder.py"]):
            args = parse_args()
        self.assertFalse(args.evaluate_test)


class AutoencoderDatasetTests(unittest.TestCase):
    def test_dataset_returns_unnormalized_rgb_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            images_dir = Path(temporary_directory)
            image_rgb = np.zeros((40, 50, 3), dtype=np.uint8)
            image_rgb[5:35, 8:42] = (255, 128, 32)
            image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(images_dir / "123_left.jpeg"), image_bgr)

            labels = pd.DataFrame(
                {
                    "image": ["123_left"],
                    "level": [0],
                    "binary_label": [0],
                    "patient_id": ["123"],
                    "split": ["train"],
                }
            )
            dataset = AutoencoderEyePACSDataset(
                labels,
                images_dir,
                preprocessing="crop_resize",
                image_size=32,
            )
            sample = dataset[0]

            self.assertEqual(sample["image"].shape, (3, 32, 32))
            self.assertEqual(sample["image"].dtype, torch.float32)
            self.assertGreaterEqual(float(sample["image"].min()), 0.0)
            self.assertLessEqual(float(sample["image"].max()), 1.0)
            self.assertEqual(sample["image_name"], "123_left")
            self.assertEqual(sample["patient_id"], "123")
            self.assertEqual(int(sample["level"]), 0)


if __name__ == "__main__":
    unittest.main()
