"""Optional deep-feature similarity (``--deep``). Torch is imported only when this is used.

An ImageNet ResNet-18 embeds the golden crop and the pose-aligned test crop; the
cosine similarity becomes one more evidence signal. It runs on the CPU. Install
with ``pip install -r requirements-deep.txt``; the weights (about 45 MB) are
downloaded by torchvision on first use.
"""

from __future__ import annotations

import numpy as np


class DeepEmbedder:
    def __init__(self) -> None:
        try:
            import torch
            from torchvision.models import ResNet18_Weights, resnet18
        except ImportError as error:  # pragma: no cover - depends on the optional extra
            raise RuntimeError("--deep needs the optional extra: pip install -r requirements-deep.txt") from error
        self.torch = torch
        weights = ResNet18_Weights.IMAGENET1K_V1
        model = resnet18(weights=weights)
        model.fc = torch.nn.Identity()
        self.model = model.eval()
        preset = weights.transforms()
        self.mean = torch.tensor(preset.mean).view(1, 3, 1, 1)
        self.std = torch.tensor(preset.std).view(1, 3, 1, 1)

    def _embed(self, rgb: np.ndarray):
        torch = self.torch
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].float() / 255.0
        tensor = torch.nn.functional.interpolate(tensor, size=(224, 224), mode="bilinear", antialias=True,
                                                 align_corners=False)
        with torch.inference_mode():
            return self.model((tensor - self.mean) / self.std)[0]

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity of the embeddings of two RGB crops."""
        va, vb = self._embed(a), self._embed(b)
        return float(self.torch.nn.functional.cosine_similarity(va, vb, dim=0))
