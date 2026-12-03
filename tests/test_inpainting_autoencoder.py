"""V2 information barriers, coverage, patient boundaries and resume equivalence."""

import contextlib
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn

import src.inpainting_experiment as experiment
from scripts.train_inpainting_autoencoder import main as train_main, parse_args, resolve_config
from scripts.evaluate_inpainting_autoencoder import main as evaluate_main
from src.autoencoder_checkpoint import load_training_checkpoint
from src.inpainting_autoencoder_model import InpaintingAutoencoder
from src.inpainting_dataset import (
    InpaintingEyePACSDataset, masked_input, random_patch_mask, retinal_field,
)
from src.inpainting_anomaly import (
    aggregate_scores, inference_masks, inpainting_loss, masked_reconstruction, region_l1,
)
from src.inpainting_experiment import (
    bounded_subset, experiment_frames, make_loader, new_output, validate_splits, v2_output,
)


class ConstantModel(nn.Module):
    def forward(self, inputs):
        return torch.full_like(inputs[:, :3], .25)


def fixture_data(directory):
    directory = Path(directory)
    images = directory/"images"
    images.mkdir()
    rows = []
    rng = np.random.default_rng(7)
    for index, (split,level) in enumerate([
        ("train",0),("train",0),("train",0),("train",1),
        ("val",0),("val",0),("val",1),("val",2),("val",3),("val",4),("test",4),
    ]):
        name = f"{index}_left"
        rows.append({"image":name,"level":level,"split":split})
        # Do not create test or diseased train images: accidental access fails.
        if split == "test" or (split == "train" and level > 0):
            continue
        image = rng.integers(40,180,(64,64,3),dtype=np.uint8)
        image[:3] = 0
        image[-3:] = 0
        image[:,:3] = 0
        image[:,-3:] = 0
        cv2.imwrite(str(images/f"{name}.jpeg"),image)
    labels = pd.DataFrame(rows)
    csv = directory/"labels.csv"
    labels.to_csv(csv,index=False)
    return csv,images,validate_splits(labels)


class InpaintingModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_default_shapes_at_both_resolutions(self):
        model = InpaintingAutoencoder()
        for size in (256,512):
            x = torch.zeros(1,4,size,size)
            with torch.no_grad():
                state = x
                for block,channels,scale in zip(model.encoder,(32,64,128),(2,4,8)):
                    state = block(state)
                    self.assertEqual(tuple(state.shape),(1,channels,size//scale,size//scale))
                for block,channels,scale in zip(model.decoder[:3],(64,32,32),(4,2,1)):
                    state = block(state)
                    self.assertEqual(tuple(state.shape),(1,channels,size//scale,size//scale))
                reconstruction = model(x)
            self.assertEqual(tuple(reconstruction.shape),(1,3,size,size))
            self.assertTrue(((reconstruction >= 0) & (reconstruction <= 1)).all())

    def test_invalid_input_shapes(self):
        model = InpaintingAutoencoder(4)
        for shape in ((1,3,32,32),(1,4,31,32)):
            with self.assertRaises(ValueError):
                model(torch.zeros(shape))

    def test_hidden_rgb_has_no_input_or_gradient_path(self):
        image = torch.rand(1,3,64,64,requires_grad=True)
        hidden = torch.zeros(1,1,64,64,dtype=torch.bool)
        hidden[:,:,16:48,16:48] = True
        changed = image.detach().clone().masked_fill(hidden,999.)
        first = masked_input(image,hidden)
        second = masked_input(changed,hidden)
        self.assertTrue(torch.equal(first,second))
        self.assertTrue(torch.equal(first[:,3:4],hidden.float()))
        model = InpaintingAutoencoder(4).eval()
        self.assertTrue(torch.equal(model(first),model(second)))
        model(first).sum().backward()
        self.assertEqual(float(image.grad.masked_select(hidden).abs().sum()),0.)
        self.assertGreater(float(image.grad.masked_select(~hidden).abs().sum()),0.)

    def test_backward_reaches_encoder_and_decoder(self):
        model = InpaintingAutoencoder(4)
        target = torch.rand(2,3,64,64)
        valid = torch.ones(2,1,64,64,dtype=torch.bool)
        hidden = next(inference_masks(valid,16))
        loss = inpainting_loss(model(masked_input(target,hidden)),target,hidden,valid)
        loss.backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()),0.)


class InpaintingMaskLossTests(unittest.TestCase):
    def test_fov_fills_dark_holes_and_excludes_background(self):
        image = torch.zeros(3,64,64)
        image[:,8:56,8:56] = .3
        image[:,20:30,20:30] = 0
        valid = retinal_field(image)
        self.assertTrue(valid[:,20:30,20:30].all())
        self.assertFalse(valid[:,:8].any())
        with self.assertRaises(ValueError):
            retinal_field(torch.zeros_like(image))

    def test_random_masks_coverage_and_boundaries(self):
        valid = torch.zeros(1,256,256,dtype=torch.bool)
        valid[:,20:230,30:220] = True
        for size in (16,32):
            hidden = random_patch_mask(valid,size,.25,torch.Generator().manual_seed(10))
            self.assertFalse((hidden & ~valid).any())
            self.assertLess(abs(float(hidden.sum()/valid.sum())-.25),size**2/int(valid.sum()))
            self.assertTrue(hidden.any())
            self.assertTrue((valid & ~hidden).any())
            other = random_patch_mask(valid,size,.25,torch.Generator().manual_seed(10))
            self.assertTrue(torch.equal(hidden,other))

    def test_region_loss_normalization_and_visible_weight(self):
        target = torch.zeros(2,3,16,16)
        prediction = torch.ones_like(target,requires_grad=True)
        hidden = torch.zeros(2,1,16,16,dtype=torch.bool)
        hidden[0,:,:4,:4] = True
        hidden[1,:,:8,:8] = True
        valid = torch.ones_like(hidden)
        self.assertTrue(torch.equal(region_l1(prediction,target,hidden),torch.ones(2)))
        loss = inpainting_loss(prediction,target,hidden,valid,.05)
        self.assertAlmostEqual(float(loss.detach()),1.05,places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        with self.assertRaises(ValueError):
            inpainting_loss(prediction,target,hidden,valid,.5)
        with self.assertRaises(ValueError):
            region_l1(prediction,target,torch.zeros_like(hidden))

    def test_loss_ignores_visible_errors_by_default(self):
        hidden = torch.zeros(1,1,16,16,dtype=torch.bool)
        hidden[:,:,:8,:8] = True
        prediction = torch.ones(1,3,16,16,requires_grad=True)
        loss = inpainting_loss(prediction,torch.zeros_like(prediction),hidden,torch.ones_like(hidden))
        loss.backward()
        self.assertEqual(float(prediction.grad.masked_select(~hidden).sum()),0.)
        with self.assertRaises(ValueError):
            inpainting_loss(prediction,torch.zeros_like(prediction),hidden,~hidden)

    def test_optional_visible_contribution_cannot_dominate_loss(self):
        hidden = torch.zeros(1,1,16,16,dtype=torch.bool)
        hidden[:,:,:8,:8] = True
        prediction = torch.ones(1,3,16,16)
        prediction.masked_fill_(hidden,.01)
        loss = inpainting_loss(prediction,torch.zeros_like(prediction),hidden,
                               torch.ones_like(hidden),visible_weight=.1)
        self.assertAlmostEqual(float(loss),.011,places=6)

    def test_dataset_deterministic_validation_and_epoch_training_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            _,images,labels = fixture_data(directory)
            val = InpaintingEyePACSDataset(labels[labels.split == "val"],images,image_size=256)
            first = val[0]
            val.set_epoch(10)
            self.assertTrue(torch.equal(first["hidden_mask"],val[0]["hidden_mask"]))
            self.assertTrue(torch.equal(first["input"],masked_input(first["image"][None],first["hidden_mask"][None])[0]))
            train = InpaintingEyePACSDataset(labels[(labels.split == "train") & (labels.level == 0)],images,image_size=256,training=True)
            first = train[0]["hidden_mask"]
            train.set_epoch(1)
            self.assertFalse(torch.equal(first,train[0]["hidden_mask"]))
            train.set_epoch(0)
            self.assertTrue(torch.equal(first,train[0]["hidden_mask"]))

    def test_masks_independent_of_worker_count(self):
        with tempfile.TemporaryDirectory() as directory:
            csv,images,labels = fixture_data(directory)
            args = parse_args(["--labels-csv",str(csv),"--images-dir",str(images),"--device","cpu","--image-size","256","--num-workers","0"])
            config = resolve_config(args)
            val = labels[labels.split == "val"].iloc[:2]
            single = list(make_loader(val,config))
            config["num_workers"] = 2
            workers = list(make_loader(val,config))
            self.assertTrue(torch.equal(single[0]["input"],workers[0]["input"]))


class InpaintingInferenceTests(unittest.TestCase):
    def test_full_coverage_and_reproducible_shifted_cycles(self):
        valid = torch.ones(2,1,64,64,dtype=torch.bool)
        valid[1,:,:8] = False
        for count in (4,16):
            masks = list(inference_masks(valid,16,count))
            visits = torch.stack(masks).sum(0)
            self.assertTrue((visits[valid] == count//4).all())
            self.assertTrue((visits[~valid] == 0).all())
            self.assertTrue(torch.equal(torch.stack(masks),torch.stack(list(inference_masks(valid,16,count)))))
        self.assertFalse(torch.equal(masks[0],masks[4]))

    def test_masked_only_residuals_and_pattern_batching(self):
        target = torch.rand(2,3,64,64)
        valid = torch.ones(2,1,64,64,dtype=torch.bool)
        valid[:,:,:8] = False
        model = ConstantModel().train()
        reference = None
        for count in (1,3,4):
            result = masked_reconstruction(model,target,valid,patch_size=16,patterns=8,
                                           pattern_batch_size=count,score_patch_size=16)
            expected = (target-.25).abs().mean(1,keepdim=True)
            self.assertTrue(torch.allclose(result["anomaly_map"][valid],expected[valid]))
            self.assertTrue(torch.isnan(result["anomaly_map"][~valid]).all())
            self.assertTrue((result["coverage"][valid] == 2).all())
            self.assertTrue(model.training)
            if reference is not None:
                self.assertTrue(torch.allclose(result["scores"]["mean"],reference))
            reference = result["scores"]["mean"]

    def test_incomplete_coverage_rejected_or_explicit_nan(self):
        images = torch.zeros(1,3,64,64)
        valid = torch.ones(1,1,64,64,dtype=torch.bool)
        model = ConstantModel()
        with self.assertRaisesRegex(ValueError,"coverage"):
            masked_reconstruction(model,images,valid,patch_size=16,patterns=1,score_patch_size=16)
        result = masked_reconstruction(model,images,valid,patch_size=16,patterns=1,
                                       score_patch_size=16,require_full_coverage=False)
        self.assertLess(float(result["coverage_fraction"][0]),1.)
        self.assertTrue(torch.isnan(result["anomaly_map"][result["coverage"] == 0]).all())
        self.assertAlmostEqual(float(result["scores"]["mean"]),.25)

    def test_score_aggregation_known_values(self):
        values = torch.arange(400,dtype=torch.float32).reshape(1,1,20,20)/400
        coverage = torch.ones_like(values)
        valid = torch.ones_like(values,dtype=torch.bool)
        result = aggregate_scores(values,coverage,valid,patch_size=10,top_k=2)
        patch_values = values.reshape(1,1,2,10,2,10).mean((3,5)).flatten()
        self.assertAlmostEqual(float(result["mean"]),float(values.mean()))
        self.assertAlmostEqual(float(result["top5pct"]),float(values.flatten().topk(20).values.mean()))
        self.assertAlmostEqual(float(result["patch_max"]),float(patch_values.max()),places=6)
        self.assertAlmostEqual(float(result["patch_topk"]),float(patch_values.topk(2).values.mean()),places=6)
        values[:,:,:10,:10] = torch.nan
        coverage[:,:,:10,:10] = 0
        result = aggregate_scores(values,coverage,valid,10,2)
        self.assertTrue(torch.isfinite(result["mean"]).all())

    def test_visible_predictions_do_not_contribute_to_anomaly_map(self):
        class VisibleCopy(nn.Module):
            def forward(self, inputs):
                # Visible RGB reconstructed perfectly; hidden RGB predicts zero.
                return inputs[:,:3]
        images = torch.full((1,3,64,64),.8)
        valid = torch.ones(1,1,64,64,dtype=torch.bool)
        result = masked_reconstruction(VisibleCopy(),images,valid,patch_size=16,score_patch_size=16)
        self.assertTrue(torch.allclose(result["anomaly_map"],torch.full_like(result["anomaly_map"],.8)))
        self.assertAlmostEqual(float(result["scores"]["mean"]),.8,places=6)


class InpaintingExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_patient_leakage_and_forbidden_dataset_splits(self):
        frame = pd.DataFrame({"image":["1_left","1_right"],"level":[0,1],"split":["train","val"],"patient_id":["fake1","fake2"]})
        with self.assertRaisesRegex(ValueError,"Patient overlap"):
            validate_splits(frame)
        with tempfile.TemporaryDirectory() as directory:
            _,images,labels = fixture_data(directory)
            with self.assertRaises(ValueError):
                InpaintingEyePACSDataset(labels[labels.split == "test"],images)
            with self.assertRaises(ValueError):
                InpaintingEyePACSDataset(labels[labels.split == "train"],images,training=True)

    def test_subset_and_frames_never_include_test_or_diseased_train(self):
        with tempfile.TemporaryDirectory() as directory:
            _,_,labels = fixture_data(directory)
            config = {"max_train_samples":0,"max_healthy_val_samples":0,"max_validation_samples":5,"seed":42}
            train,healthy,diagnostic = experiment_frames(labels,config)
            self.assertTrue(((train.level == 0) & (train.split == "train")).all())
            self.assertTrue(((healthy.level == 0) & (healthy.split == "val")).all())
            self.assertEqual(set(diagnostic.level),set(range(5)))
            self.assertTrue((diagnostic.split == "val").all())
            self.assertEqual(bounded_subset(labels,5,42).image.tolist(),bounded_subset(labels,5,42).image.tolist())

    def test_output_guard_preserves_nonempty_runs_and_v1(self):
        with self.assertRaises(ValueError):
            v2_output("results/autoencoder/forbidden")
        with self.assertRaises(ValueError):
            v2_output("results/autoencoder_v2/../autoencoder_scoring/forbidden")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/"v2"
            with patch.object(experiment,"OUTPUT_ROOT",root):
                path = new_output(root/"run")
                sentinel = path/"sentinel.txt"
                sentinel.write_text("preserve")
                with self.assertRaises(FileExistsError):
                    new_output(path)
                self.assertEqual(sentinel.read_text(),"preserve")

    def test_training_resume_matches_uninterrupted_and_validation_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv,images,_ = fixture_data(root)
            out = root/"v2"
            common = ["--labels-csv",str(csv),"--images-dir",str(images),"--device","cpu",
                      "--image-size","256","--base-channels","2","--batch-size","2",
                      "--num-workers","0","--eval-every","2","--max-validation-samples","5"]
            with patch.object(experiment,"OUTPUT_ROOT",out), contextlib.redirect_stdout(io.StringIO()):
                continuous = train_main(common+["--output-dir",str(out/"continuous"),"--epochs","2"])
                resumed = train_main(common+["--output-dir",str(out/"resumed"),"--epochs","1"])
                # Saved configuration is restored without repeating command arguments.
                train_main(["--resume",str(resumed/"last_checkpoint.pt"),"--epochs","2"])
                a = load_training_checkpoint(continuous/"last_checkpoint.pt")
                b = load_training_checkpoint(resumed/"last_checkpoint.pt")
                self.assertEqual(b["last_completed_epoch"],2)
                self.assertEqual(len(b["history"]),2)
                for key in a["model_state_dict"]:
                    self.assertTrue(torch.equal(a["model_state_dict"][key],b["model_state_dict"][key]),key)
                self.assertTrue(torch.equal(a["train_loader_generator_state"],b["train_loader_generator_state"]))
                for key in ("train_masked_l1","val_healthy_masked_l1"):
                    self.assertEqual(a["history"][-1][key],b["history"][-1][key])
                with self.assertRaisesRegex(ValueError,"configuration changes"):
                    train_main(["--resume",str(resumed/"last_checkpoint.pt"),"--epochs","3","--mask-fraction","0.5"])
                evaluation = evaluate_main(["--checkpoint",str(resumed/"best_model.pt"),
                    "--output-dir",str(out/"evaluation"),"--device","cpu","--num-workers","0",
                    "--max-validation-samples","5","--examples-per-level","1"])
                self.assertTrue((evaluation/"roc.png").is_file())
                self.assertEqual(len(list((evaluation/"examples").glob("*.png"))),5)
                scores = pd.read_csv(evaluation/"scores.csv")
                self.assertTrue((scores.coverage_fraction == 1).all())
                self.assertEqual(set(scores.split),{"val"})
                with self.assertRaises(FileExistsError):
                    evaluate_main(["--checkpoint",str(resumed/"best_model.pt"),"--output-dir",str(evaluation),"--device","cpu"])

    def test_v1_artifact_audit_manifest_if_present(self):
        import json
        root = Path(__file__).resolve().parents[1]
        manifest = root/"results/autoencoder_v2/implementation_audit_20261123/before.json"
        if not manifest.exists():
            self.skipTest("One-time implementation preservation manifest is not in this checkout")
        data = json.loads(manifest.read_text())
        for relative,expected in data.items():
            if relative == "research_log_prefix":
                original_prefix = (root/"docs/autoencoder_research_log.md").read_bytes()[:expected["bytes"]]
                self.assertEqual(hashlib.sha256(original_prefix).hexdigest(),expected["sha256"])
            else:
                self.assertEqual(hashlib.sha256((root/relative).read_bytes()).hexdigest(),expected,relative)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
