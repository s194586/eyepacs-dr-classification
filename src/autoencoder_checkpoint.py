"""Versioned checkpoint helpers for resumable autoencoder training."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


CHECKPOINT_FORMAT_VERSION = 1
CHECKPOINT_TYPE = "eyepacs_autoencoder_training_state"


def capture_random_states() -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch, and available CUDA RNG states."""
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": numpy_state[0],
            "state": torch.from_numpy(numpy_state[1].copy()),
            "position": int(numpy_state[2]),
            "has_gaussian": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_random_states(states: dict[str, Any]) -> None:
    """Restore random states captured by :func:`capture_random_states`."""
    required_keys = {"python", "numpy", "torch_cpu", "torch_cuda"}
    missing = required_keys.difference(states)
    if missing:
        raise ValueError(f"Checkpoint random state is incomplete: {sorted(missing)}")

    random.setstate(states["python"])
    numpy_state = states["numpy"]
    np.random.set_state(
        (
            numpy_state["bit_generator"],
            numpy_state["state"].cpu().numpy(),
            int(numpy_state["position"]),
            int(numpy_state["has_gaussian"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    torch.set_rng_state(states["torch_cpu"].cpu())

    cuda_states = states["torch_cuda"]
    if cuda_states:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Checkpoint contains CUDA RNG state but CUDA is not available"
            )
        if len(cuda_states) != torch.cuda.device_count():
            raise RuntimeError(
                "CUDA device count differs from the saved training state: "
                f"saved={len(cuda_states)}, current={torch.cuda.device_count()}"
            )
        torch.cuda.set_rng_state_all(cuda_states)


def atomic_torch_save(payload: dict[str, Any], path: str | Path) -> None:
    """Write a torch checkpoint atomically, retaining the old file on failure."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def build_training_checkpoint(
    *,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    best_val_loss: float,
    best_epoch: int,
    epochs_without_improvement: int,
    history: list[dict[str, Any]],
    experiment_config: dict[str, Any],
    train_loader_generator: torch.Generator,
) -> dict[str, Any]:
    """Build the complete state needed to continue at the next epoch."""
    return {
        "checkpoint_type": CHECKPOINT_TYPE,
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "last_completed_epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_val_healthy_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "epochs_without_improvement": int(epochs_without_improvement),
        "history": history,
        "experiment_config": experiment_config,
        "random_states": capture_random_states(),
        "train_loader_generator_state": train_loader_generator.get_state(),
    }


def load_training_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=True,
    )
    if checkpoint.get("checkpoint_type") != CHECKPOINT_TYPE:
        raise ValueError(
            "The selected file is not a resumable autoencoder training checkpoint. "
            "Use last_checkpoint.pt created by the updated training script; legacy "
            "best_model.pt files do not contain scaler, counter, or RNG state."
        )
    if checkpoint.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            "Unsupported checkpoint format version: "
            f"{checkpoint.get('format_version')!r}"
        )
    return checkpoint


def validate_experiment_config(
    checkpoint_config: dict[str, Any],
    current_config: dict[str, Any],
) -> None:
    """Reject resumption if a training-affecting setting has changed."""
    if set(checkpoint_config) != set(current_config):
        missing = sorted(set(checkpoint_config).difference(current_config))
        extra = sorted(set(current_config).difference(checkpoint_config))
        raise ValueError(
            "Experiment configuration keys are incompatible with the checkpoint. "
            f"Missing={missing}; extra={extra}"
        )

    differences = {
        key: (checkpoint_config[key], current_config[key])
        for key in checkpoint_config
        if checkpoint_config[key] != current_config[key]
    }
    if differences:
        details = "; ".join(
            f"{key}: saved={saved!r}, current={current!r}"
            for key, (saved, current) in differences.items()
        )
        raise ValueError(
            "Cannot resume with training-affecting configuration changes. " + details
        )


def restore_training_checkpoint(
    checkpoint: dict[str, Any],
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    train_loader_generator: torch.Generator,
) -> dict[str, Any]:
    """Restore mutable training and random state and return loop metadata."""
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scaler.load_state_dict(checkpoint["scaler_state_dict"])
    train_loader_generator.set_state(checkpoint["train_loader_generator_state"].cpu())
    restore_random_states(checkpoint["random_states"])

    return {
        "start_epoch": int(checkpoint["last_completed_epoch"]) + 1,
        "last_completed_epoch": int(checkpoint["last_completed_epoch"]),
        "best_val_loss": float(checkpoint["best_val_healthy_loss"]),
        "best_epoch": int(checkpoint["best_epoch"]),
        "epochs_without_improvement": int(
            checkpoint["epochs_without_improvement"]
        ),
        "history": list(checkpoint["history"]),
    }
