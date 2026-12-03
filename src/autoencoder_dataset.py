"""Dataset adapter for autoencoder reconstruction experiments."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.dataset import PREPROCESSING_FUNCTIONS


class AutoencoderEyePACSDataset(Dataset):
    """Load preprocessed EyePACS images without ImageNet normalization.

    Returned images are RGB ``float32`` tensors in the [0, 1] range. Metadata
    remains available so anomaly scores can be traced back to the original DR
    level and patient-level split.
    """

    def __init__(
        self,
        labels_df: pd.DataFrame,
        images_dir: str | Path,
        preprocessing: str = "crop_resize",
        image_size: int = 256,
    ) -> None:
        required_columns = {"image", "level"}
        missing_columns = required_columns.difference(labels_df.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"labels_df is missing required columns: {missing}")
        if preprocessing not in PREPROCESSING_FUNCTIONS:
            available = ", ".join(PREPROCESSING_FUNCTIONS)
            raise ValueError(
                f"Unknown preprocessing: {preprocessing}. Available options: {available}"
            )

        self.labels_df = labels_df.reset_index(drop=True).copy()
        if "binary_label" not in self.labels_df.columns:
            self.labels_df["binary_label"] = (
                self.labels_df["level"].astype(int) > 0
            ).astype(int)

        self.images_dir = Path(images_dir)
        self.preprocessing = preprocessing
        self.preprocessing_fn = PREPROCESSING_FUNCTIONS[preprocessing]
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.labels_df)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.labels_df.iloc[index]
        image_name = str(row["image"])
        image_path = self.images_dir / f"{image_name}.jpeg"

        image = self.preprocessing_fn(image_path, size=self.image_size)
        image = np.ascontiguousarray(image, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(image).permute(2, 0, 1)

        patient_id = str(
            row.get("patient_id", image_name.rsplit("_", maxsplit=1)[0])
        )
        split = str(row.get("split", "unspecified"))

        return {
            "image": image_tensor,
            "binary_label": torch.tensor(
                int(row["binary_label"]), dtype=torch.long
            ),
            "level": torch.tensor(int(row["level"]), dtype=torch.long),
            "image_name": image_name,
            "patient_id": patient_id,
            "split": split,
        }
