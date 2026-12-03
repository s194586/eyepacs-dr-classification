"""Fixed-scale validation figures; residuals are not lesion annotations."""

from pathlib import Path

import cv2
import numpy as np


def save_inpainting_example(example: dict, path: Path, heatmap_vmax: float = 0.15) -> None:
    if heatmap_vmax <= 0:
        raise ValueError("heatmap_vmax must be positive and shared between examples")
    meta = example["metadata"]
    panels = []
    for key, title in (("original", "Original"), ("first_input", "Masked input (pattern 1)"),
                       ("first_prediction", "Prediction (pattern 1)"),
                       ("reconstruction", "Hidden-only reconstruction mosaic")):
        rgb = np.nan_to_num(example[key].permute(1, 2, 0).numpy(), nan=0).clip(0, 1)
        panel = cv2.cvtColor((rgb*255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        panel = cv2.resize(panel, (384, 384))
        panel = cv2.copyMakeBorder(panel, 35, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255,255,255))
        cv2.putText(panel, title, (7,23), cv2.FONT_HERSHEY_SIMPLEX, .48, (0,0,0), 1)
        panels.append(panel)
    for key, title in (("anomaly_map", f"All hidden residuals: 0 to {heatmap_vmax:g}"),
                       ("first_hidden", "Pattern 1 hidden region")):
        values = example[key][0].numpy()
        if key == "anomaly_map":
            heat = cv2.applyColorMap((np.nan_to_num(values/heatmap_vmax).clip(0,1)*255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            heat[~np.isfinite(values)] = (160,160,160)
        else:
            heat = np.repeat((values*255).astype(np.uint8)[...,None],3,axis=2)
        heat = cv2.resize(heat, (384,384), interpolation=cv2.INTER_NEAREST)
        heat = cv2.copyMakeBorder(heat,35,0,0,0,cv2.BORDER_CONSTANT,value=(255,255,255))
        cv2.putText(heat,title,(7,23),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),1)
        panels.append(heat)
    image = np.concatenate([np.concatenate(panels[:3],1),np.concatenate(panels[3:],1)],0)
    header = np.full((65,image.shape[1],3),255,np.uint8)
    cv2.putText(header,f"{meta['image']} | level {meta['level']} | mean={meta['mean']:.5f} | top5%={meta['top5pct']:.5f}",
                (10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),1)
    cv2.putText(header,"Exploratory residuals; grey=unmeasured/background. No lesion-level ground truth.",
                (10,50),cv2.FONT_HERSHEY_SIMPLEX,.52,(0,0,0),1)
    path.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(path),np.concatenate([header,image],0)):
        raise OSError(f"Cannot write {path}")
