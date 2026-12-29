"""Offline checks with synthetic inputs. No optimizer steps or private fixtures."""
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from scripts.representation_learning.run import infer, parser
from src.representation_learning.data import cohorts, sample_schedule
from src.representation_learning.metrics import paired, ranked
from src.representation_learning.model import CHECKS, MODELS, Network, digest, load_model
from src.representation_learning.readouts import direct, linear, load_probe
from src.representation_learning.training import factor, objective, transform


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_recipes(self):
        for name, count in zip(MODELS, [4797057, 4797057, 4797057, 28345957, 4797057,
                                        4797057, 4796800, 4796029, 4796543], strict=True):
            net = Network(name)
            self.assertEqual(sum(p.numel() for p in net.parameters()), count)
        self.assertEqual(len(CHECKS), 6)
        self.assertEqual(factor(0), 1 / 120)
        self.assertEqual(factor(119), 1.)
        self.assertGreater(factor(3399), .15)
        self.assertEqual(parser().parse_args(["predict", "--model", "V19-B",
                                              "--weights", "w.pt", "x", "y"]).command, "predict")

    def test_readouts(self):
        logits = np.array([[-3, 0, 2, 1, -2]], np.float32)
        for name, n, start in [("V17-AUG", 5, 2), ("V18", 4, 1)]:
            prob, score = direct(name, logits[:, :n])
            np.testing.assert_allclose(prob, softmax(logits[:, :n].astype(float), axis=1))
            self.assertEqual(score[0], prob[0, start:].sum())
        self.assertEqual(direct("V19-B", logits[:, :3])[1].item(), .5)
        self.assertAlmostEqual(direct("V19-A", logits[:, :1])[1].item(), 1 / (1 + np.exp(3)))
        probe = dict(classes=np.arange(4), center=np.ones(2), coef=np.arange(8).reshape(4, 2),
                     intercept=np.zeros(4))
        p, score, _ = linear(probe, np.array([[4., 5.]]))
        np.testing.assert_allclose(p[0], softmax(probe["coef"] @ [.6, .8]))
        self.assertAlmostEqual(score.item(), 1 - p[0, 0])
        probe.update(classes=np.arange(5), coef=np.ones((5, 2)), intercept=np.zeros(5),
                     binary_coef=np.array([1., 0.]), binary_intercept=.2)
        _, score, early = linear(probe, np.array([[4., 5.]]))
        self.assertAlmostEqual(score.item(), .6)
        self.assertAlmostEqual(early.item(), .8)

    def test_checkpoint_and_synthetic_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "weights.pt"
            state = dict(network=Network("V19-B").state_dict(), update=3400,
                         contract=dict(config=dict(seed=11042), model="V19-B"))
            torch.save(state, weights)
            with self.assertRaises(ValueError):
                load_model("V19-B", weights, "0" * 64)
            net = load_model("V19-B", weights, digest(weights))
            path = root / "probe.npz"
            np.savez(path, checkpoint=net.checksum, classes=np.arange(4),
                     center=np.zeros(1280), coef=np.zeros((4, 1280)), intercept=np.zeros(4))
            probe = load_probe(net, path, digest(path))
            image = root / "sample.jpeg"
            self.assertTrue(cv2.imwrite(str(image), np.full((90, 106, 3), 115, np.uint8)))
            result = infer(net, [image, image], "cpu", probe)
            np.testing.assert_array_equal(result["probe"][1], [.75, .75])
            self.assertTrue(np.isfinite(result["direct"][1]).all())
            del state["network"]["classifier.bias"]
            torch.save(state, weights)
            with self.assertRaises(RuntimeError):
                load_model("V19-B", weights, digest(weights))

    def test_development_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i, role in enumerate(["fit", "selection"]):
                rows = [(f"{n}_{eye}", str(n), n % 5, "train")
                        for n in range(50 * i, 50 * i + 50) for eye in ["left", "right"]]
                pd.DataFrame(rows, columns=["image", "patient_id", "level", "split"]).to_csv(
                    Path(tmp) / (role + ".csv"), index=False)
            frame = cohorts(tmp)["fit"]
            counts = [6, 4, 5, 3, 2]
            for batch in sample_schedule(frame, counts, 4, 11045):
                self.assertEqual(frame.iloc[batch].patient_id.nunique(), 20)
                np.testing.assert_array_equal(np.bincount(frame.iloc[batch].level), counts)
            with self.assertRaises(ValueError):
                cohorts(tmp, historical=True)
            frame.to_csv(Path(tmp) / "selection.csv", index=False)
            with self.assertRaises(ValueError):
                cohorts(tmp)

    def test_targets_and_augmentation(self):
        grades = torch.arange(5)
        logits = torch.arange(15).reshape(5, 3).float() / 4
        targets = torch.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 1, 1]])
        torch.testing.assert_close(objective("V19-B", None, logits, grades, 5),
                                   torch.nn.functional.binary_cross_entropy_with_logits(
                                       logits, targets.float()))
        x = torch.full((5, 3, 32, 32), .6)
        field = torch.ones(5, 32, 32, dtype=torch.bool)
        torch.testing.assert_close(transform("V17-AUG", x, field, 11042, 0),
                                   transform("V19-B", x, field, 11042, 0))

    def test_paired_ties(self):
        grades = np.array([0, 1, 2, 3, 4, 0, 0, 2])
        y = grades >= 2
        scores = np.array([.1, .2, .2, .4, .5, .2, .8, .8])
        auc, ap = ranked(y, scores, np.ones((8, 1), dtype=int))
        self.assertAlmostEqual(auc.item(), roc_auc_score(y, scores))
        self.assertAlmostEqual(ap.item(), average_precision_score(y, scores))
        stats = paired(grades, np.repeat(np.arange(4), 2), scores, scores, draws=40)
        self.assertEqual(stats["roc_auc"]["lower"], 0)
        self.assertEqual(stats["ap"]["upper"], 0)
        json.dumps(stats, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
