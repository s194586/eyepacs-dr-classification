"""Shared projection network and verified local weights. No implicit downloads."""
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_tiny, efficientnet_b0

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "representation_learning"
RECIPE = json.loads((CONFIG / "recipe.json").read_text())
CHECKS = json.loads((CONFIG / "checksums.json").read_text())
MODELS = ("V11.1-CE", "V11.1-SupCon", "V15", "V15-Tiny", "V17-AUG",
          "V17-BAL", "V18", "V19-A", "V19-B")
THRESHOLDS = {"V19-A": [2], "V19-B": [1, 2, 3]}


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verified(path, expected):
    if not expected or digest(path) != expected:
        raise ValueError("Missing or incorrect SHA-256")
    return Path(path)


class Network(nn.Module):
    def __init__(self, name, seed=11042, initialization=None):
        super().__init__()
        if name not in MODELS:
            raise ValueError("Unknown model")
        self.name = name
        tiny = name == "V15-Tiny"
        width = 768 if tiny else 1280
        factory = convnext_tiny if tiny else efficientnet_b0
        stock = factory(weights=None)
        if initialization is not None:
            sha = RECIPE["initialization_sha256"][factory.__name__]
            stock.load_state_dict(torch.load(verified(initialization, sha), map_location="cpu",
                                              weights_only=True), strict=True)
        self.encoder = stock.features
        for key, values in (("mean", [.485, .456, .406]), ("std", [.229, .224, .225])):
            self.register_buffer(key, torch.tensor(values)[None, :, None, None], persistent=False)

        # V11.1 used the global seeded stream. Later runs isolated the head RNG
        # and matched the shared layers across unequal encoder widths.
        if name.startswith("V11.1"):
            self._heads(width)
        else:
            with torch.random.fork_rng(devices=[]):
                self._heads(width, seed)
                rows = THRESHOLDS.get(name, [0, 1, 2, 3] if name == "V18" else None)
                if rows:
                    original = self.classifier
                    self.classifier = nn.Linear(256, len(rows))
                    with torch.no_grad():
                        self.classifier.weight.copy_(original.weight[rows])
                        self.classifier.bias.copy_(original.bias[rows])

    def _heads(self, width, seed=None):
        if seed is not None:
            torch.random.default_generator.manual_seed(seed + 17000)
        first = nn.Linear(width, 512)
        if seed is not None:
            torch.random.default_generator.manual_seed(seed + 17001)
        self.projection = nn.Sequential(first, nn.LayerNorm(512), nn.GELU(), nn.Linear(512, 256))
        self.classifier = nn.Linear(256, 5)

    def descriptor(self, rgb, field):
        maps = self.encoder((rgb - self.mean) / self.std)
        mask = F.adaptive_avg_pool2d(field[:, None].float(), maps.shape[-2:]).ge(.5)
        mask = mask | ~mask.any((-2, -1), keepdim=True)
        return (maps.float() * mask).sum((-2, -1)) / mask.sum((-2, -1))

    def forward(self, rgb, field, microbatch=5):
        d = torch.cat([self.descriptor(x, m) for x, m in
                       zip(rgb.split(microbatch), field.split(microbatch), strict=True)])
        z = F.normalize(self.projection(d).float(), dim=1, eps=1e-8)
        return d, z, 8 * self.classifier(z).float()


def load_model(name, path, sha=None, device="cpu"):
    expected = sha or CHECKS.get(name, {}).get("selected.pt")
    state = torch.load(verified(path, expected), weights_only=True, map_location="cpu")
    contract = state["contract"]
    config = contract if name.startswith("V11.1") and "config" not in contract else contract["config"]
    if state["update"] != 3400 or config["seed"] not in RECIPE["seeds"]:
        raise ValueError("Unexpected checkpoint update or seed")
    registered = next((k for k, v in CHECKS.items() if v["selected.pt"] == expected), None)
    if contract.get("model", name) != name or registered not in (None, name):
        raise ValueError("Model mismatch")
    net = Network(name)
    net.load_state_dict(state["network"], strict=True)
    if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
        raise ValueError("Nonfinite checkpoint")
    net.checksum = expected
    return net.to(device).eval()
