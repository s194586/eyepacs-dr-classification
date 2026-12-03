from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from scripts import evaluate_retinal_metric_final_locked as validation
from scripts import train_retinal_metric_final_locked as training
from src.inpainting_experiment import sha256_file, write_json
from src.retinal_metric_data import GRADES
from src.retinal_metric_evaluation import classification_tables, fit_heads, train_pca, unit_rows
from src.retinal_metric_long_training import checkpoint_directory
from src.retinal_metric_locked_readouts import pca_transform, predict
from src.retinal_metric_locked_validation import bootstrap_tables, comparisons, per_grade_results


def cohort():
    grades = np.tile(GRADES, 20)
    return pd.DataFrame({"image": [f"{i // 2}_{['left', 'right'][i % 2]}" for i in range(len(grades))],
                         "patient_id": [str(i // 2) for i in range(len(grades))], "level": grades,
                         "split": "train", "quality": "Good"})


class LockedTrainingTests(unittest.TestCase):
    def test_primary_and_exploratory_milestone_order(self):
        self.assertEqual(training.targets_for(False), (("C", 1200), ("D", 1200), ("D", 6000)))
        self.assertEqual(training.targets_for(True), (*training.TARGETS, ("C", 10000)))

    def test_pause_resume_and_completion_receipts_without_updates(self):
        cfg = {"checkpoint_sha256": "v3"}
        protocol = "prepared"
        targets = training.targets_for(True)
        advanced = []

        def fake_advance(out, arm, step, *_):
            path = checkpoint_directory(out, arm, step)
            if path.exists():
                return
            path.mkdir(parents=True)
            state = path / "state.pt"
            state.write_bytes(f"fixture-{arm}-{step}".encode())
            write_json(path / "checkpoint.json", {"version": 1, "arm": arm, "update": step,
                                                "protocol_sha256": protocol, "source_checkpoint_sha256": "v3",
                                                "scheduler_last_epoch": step, "views_seen": 40 * step,
                                                "development": None, "state_sha256": sha256_file(state)})
            advanced.append((arm, step))

        with TemporaryDirectory() as temp:
            out = Path(temp)
            with (patch.object(training, "prepared_inputs", return_value=({}, cfg, None, None, None, targets, protocol)),
                  patch.object(training, "setup_long_cuda", return_value=None),
                  patch.object(training, "_advance", side_effect=fake_advance)):
                training.train(out, until="D6000")
                self.assertEqual(advanced, list(training.TARGETS))
                self.assertFalse((out / "training_complete.json").exists())
                initial = sha256_file(checkpoint_directory(out, "C", 1200) / "state.pt")
                with self.assertRaises(ValueError):
                    training.train(out)
                training.train(out, resume=True)
                self.assertEqual(advanced, list(targets))
                self.assertEqual(training.training_receipts(out, targets, cfg, protocol)["C1200"], initial)
                training.train(out, resume=True)
                self.assertEqual(advanced, list(targets))
                (checkpoint_directory(out, "D", 1200) / "state.pt").write_bytes(b"corrupt")
                with self.assertRaises(ValueError):
                    training.train(out, resume=True)

    def test_validation_gate_precedes_reading_validation(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "training_eyes.csv").write_text("image\n", encoding="utf-8")
            with (patch.object(validation, "prepared_inputs", return_value=(None, {"checkpoint_sha256": "v3"},
                       cohort(), None, None, training.TARGETS, "prepared")),
                  patch.object(validation, "training_receipts", return_value={"C1200": "example"}),
                  patch.object(validation, "verify_fitted", side_effect=ValueError("fitting incomplete")),
                  patch.object(validation, "validation_roster") as read_val):
                with self.assertRaisesRegex(ValueError, "fitting incomplete"):
                    validation.locked_inputs(out)
                read_val.assert_not_called()


class LockedReadoutTests(unittest.TestCase):
    def test_scoring_numpy_roundtrip_matches_original_probe_and_pca(self):
        rng = np.random.default_rng(42)
        rows = cohort()
        train = unit_rows(rng.normal(size=(len(rows), 20)).astype(np.float32))
        unit = unit_rows(rng.normal(size=(len(rows), 20)).astype(np.float32))
        centers, probe = fit_heads(train, rows, 62042)
        pca = train_pca(train, 2, 62042)
        np.testing.assert_array_equal(pca_transform(unit, pca.mean_, pca.components_), pca.transform(unit))
        decision = predict(rows, unit, {"centroids": centers, "probe_classes": probe.classes_,
                                       "probe_coef": probe.coef_, "probe_intercept": probe.intercept_})
        np.testing.assert_array_equal(decision.probe_prediction, probe.predict(unit))
        np.testing.assert_allclose(decision.probe_dr_score, 1 - probe.predict_proba(unit)[:, 0], atol=1e-14)

    def test_per_grade_and_paired_severity_results(self):
        cases = {}
        metrics = []
        for key in ("D1200", "C1200", "C10000"):
            for name in ("original256", "centered768"):
                frame = cohort()
                prediction = frame.level.copy()
                prediction.iloc[::3] = 0
                for head in ("probe", "centroid"):
                    frame[f"{head}_prediction"] = prediction
                    frame[f"{head}_dr_score"] = frame.level / 4
                cases[key, name] = frame
                table, confusion = classification_tables(frame, key)
                metrics.append(table.assign(representation=name))
        first = per_grade_results(confusion).query("cohort == 'all' and head == 'probe'")
        expected = precision_recall_fscore_support(frame.level, frame.probe_prediction, labels=GRADES, zero_division=0)
        np.testing.assert_allclose(first[["precision", "recall", "f1", "eyes"]].to_numpy().T, expected)
        intervals, paired = bootstrap_tables(cases, pd.concat(metrics), draws=24, seed=62042)
        self.assertEqual(set(intervals.query("endpoint == 'dr0_vs_dr1'").metric), {"roc_auc", "ap"})
        self.assertTrue(paired[["delta", "low", "high"]].eq(0).all().all())
        self.assertTrue(paired.query("variant == 'C10000'").analysis_tier.eq("exploratory_checkpoint").all())
        self.assertTrue(paired.query("comparison == 'matched_1200_objective'").reference.eq("D1200").all())
        self.assertIn((("C1200", "centered768"), ("C10000", "centered768"), "supcon_budget_exploratory"),
                      set(comparisons({key[0] for key in cases})))


if __name__ == "__main__":
    unittest.main()
