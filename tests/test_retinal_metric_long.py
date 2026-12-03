import copy
import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch

from src.inpainting_experiment import sha256_file, write_json
from src.retinal_metric_data import GRADES
from src.retinal_metric_long_data import (
    CONFIG, inner_partition, nested_schedules, permitted_cache, settings_and_config, verify_schedule,
)
from src.retinal_metric_long_training import (
    capture_rng, early_stop_update, learning_rate_factor, make_scheduler, matched_early_stop, patient_coverage,
    read_checkpoint, restore_rng,
)


class LongMetricDataTests(unittest.TestCase):
    def test_batch_sizes_share_the_same_images_and_augmentations(self):
        frame = pd.DataFrame([(f"{i}_left", str(i), i % 5) for i in range(150)],
                             columns=["image", "patient_id", "level"])
        _, cfg = settings_and_config(CONFIG)
        views = (20, 40, 60)
        schedules = nested_schedules(frame, cfg, views, 720)
        for size in views:
            schedule = schedules[size]
            verify_schedule(schedule, frame, 720 // size, size)
            pd.testing.assert_frame_equal(schedule.drop(columns=["update", "slot"]),
                                          schedules[20].drop(columns=["update", "slot"]))
        with self.assertRaises(ValueError):
            nested_schedules(frame, cfg, views, 719)

    def test_patient_coverage_counts_unique_and_repeat_draws_within_grade(self):
        roster = pd.DataFrame([(grade, str(grade * 10 + k)) for grade in GRADES for k in range(4)],
                              columns=["level", "patient_id"])
        draws = pd.DataFrame([(step, grade, str(grade * 10 + index)) for step in (1, 2)
                              for grade in GRADES for index in (0, step)],
                             columns=["update", "level", "patient_id"])
        rows = patient_coverage(draws, roster, 2)
        self.assertTrue(rows.patient_draws.eq(4).all())
        self.assertTrue(rows.unique_patients.eq(3).all())
        self.assertTrue(rows.repeat_draws.eq(1).all())
        self.assertTrue(rows.repeat_fraction.eq(.25).all())

    def test_pinned_inner_split_and_read_only_cache(self):
        settings, cfg = settings_and_config(CONFIG)
        train, fit, dev = inner_partition(settings, cfg)
        self.assertEqual((len(train), len(fit), len(dev)), (20898, 3072, 3690))
        self.assertFalse(set(train.patient_id) & set(dev.patient_id))
        self.assertEqual(int(dev.level.eq(0).sum()), 2708)
        permitted = {train.image.iloc[0]}
        cache, _ = permitted_cache(settings, cfg, permitted)
        self.assertEqual(set(cache.index), permitted)
        self.assertFalse(cache.images.flags.writeable)
        self.assertFalse(cache.fields.flags.writeable)
        with self.assertRaises(KeyError):
            cache.read(dev.image.iloc[0])


class LongMetricStateTests(unittest.TestCase):
    def test_cosine_plateau_midpoint_and_floor_at_locked_milestones(self):
        settings, _ = settings_and_config(CONFIG)
        schedule = settings["schedule"]
        for step in (1, 1200, 3000):
            self.assertEqual(learning_rate_factor(step, 10000, schedule), 1.0)
        self.assertAlmostEqual(learning_rate_factor(6500, 10000, schedule), .55)
        self.assertAlmostEqual(learning_rate_factor(10000, 10000, schedule), .10)
        self.assertEqual(learning_rate_factor(10000, 10000, {**schedule, "kind": "constant"}), 1.)
        self.assertEqual(settings["evaluate_at"], [1200, 3000, 6000, 10000])

    def test_restored_scheduler_and_adam_do_the_same_next_update(self):
        settings = {"updates": 8, "schedule": {"kind": "cosine", "decay_start": 3, "floor_ratio": .1}}

        def start():
            parameter = torch.nn.Parameter(torch.tensor([2., 4.]))
            optimizer = torch.optim.AdamW([parameter], lr=.01)
            return parameter, optimizer, make_scheduler(optimizer, settings)

        def step(parameter, optimizer, scheduler):
            optimizer.zero_grad(set_to_none=True)
            parameter.square().sum().backward()
            optimizer.step()
            scheduler.step()

        original, optimizer, scheduler = start()
        for _ in range(5):
            step(original, optimizer, scheduler)
        restored, other_optim, other_sched = start()
        with torch.no_grad():
            restored.copy_(original)
        other_optim.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        other_sched.load_state_dict(scheduler.state_dict())
        self.assertEqual(scheduler.get_last_lr(), other_sched.get_last_lr())
        step(original, optimizer, scheduler)
        step(restored, other_optim, other_sched)
        torch.testing.assert_close(original, restored, rtol=0, atol=0)

    def test_rng_round_trip_for_python_numpy_and_torch(self):
        def sample():
            return random.random(), np.random.random(3), torch.rand(3)

        saved = capture_rng()
        first = sample()
        sample()
        restore_rng(saved)
        actual = sample()
        self.assertEqual(actual[0], first[0])
        np.testing.assert_array_equal(actual[1], first[1])
        torch.testing.assert_close(actual[2], first[2], rtol=0, atol=0)

    def test_early_stop_requires_all_arms_at_an_eligible_milestone(self):
        initial = {"best": None, "best_update": None, "stale_checks": 0}
        policy = {"patience": 2, "min_update": 6000, "min_delta": .002}
        first = early_stop_update(initial, .3, 1200, .002)
        stagnant = early_stop_update(early_stop_update(first, .301, 3000, .002), .29, 6000, .002)
        improving = early_stop_update(first, .304, 6000, .002)
        self.assertFalse(matched_early_stop([stagnant, improving], 6000, policy))
        self.assertFalse(matched_early_stop([stagnant, stagnant], 3000, policy))
        self.assertTrue(matched_early_stop([stagnant, stagnant], 6000, policy))
        self.assertEqual(stagnant["best_update"], 1200)
        self.assertEqual(improving["best_update"], 6000)

    def test_checkpoint_rejects_mismatched_protocol_and_corruption(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            state = {"update": 1, "protocol_sha256": "expected", "history": [{"update": 1}],
                     "scheduler": {"last_epoch": 1}}
            torch.save(state, path / "state.pt")
            write_json(path / "checkpoint.json", {"version": 1, "arm": "C", **state,
                                                 "state_sha256": sha256_file(path / "state.pt")})
            self.assertEqual(read_checkpoint(path, "C", "expected")["update"], 1)
            with self.assertRaises(ValueError):
                read_checkpoint(path, "C", "different")
            with (path / "state.pt").open("ab") as file:
                file.write(b"changed")
            with self.assertRaises(ValueError):
                read_checkpoint(path, "C", "expected")


if __name__ == "__main__":
    unittest.main()
