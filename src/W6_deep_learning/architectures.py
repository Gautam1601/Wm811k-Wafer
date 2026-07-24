"""CNN architecture(s) for direct wafer-map classification.

`WaferCNNSmall` operates on the 3-channel [normal_die, defect, footprint]
tensor W2 produces (see `src/W2_preprocessing/tensor_encode.py`) rather
than a single raw channel, for the same reason described there: the
{0,1,2} categorical encoding is not something convolution should treat as
ordinal.

Sized deliberately small (4 conv blocks, <500K params) for a 64x64 input
— WM811K wafer maps carry far less visual complexity than natural images,
and an oversized network on ~800K wafers (real dataset) or a few thousand
(synthetic smoke test) invites overfitting long before it invites
underfitting.
"""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except Exception:  # noqa: BLE001 - broken/partial torch installs must degrade the same as "not installed"
    TORCH_AVAILABLE = False
    nn = None  # type: ignore


if TORCH_AVAILABLE:

    class WaferCNNSmall(nn.Module):
        """Small CNN: 4 conv blocks -> global average pool -> linear classifier.

        `forward(..., return_embedding=True)` also returns the pre-classifier
        pooled feature vector — this is what W7's embedding visualization and
        the "learned_embeddings" feature group in feature_sets.yaml consume,
        so the CNN doubles as a feature extractor without any separate
        architecture needed.
        """

        def __init__(self, n_classes: int, in_channels: int = 3):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(in_channels, 16, kernel_size=3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=False),
                nn.MaxPool2d(2),  # 64 -> 32
                nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=False),
                nn.MaxPool2d(2),  # 32 -> 16
                nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=False),
                nn.MaxPool2d(2),  # 16 -> 8
                nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=False),
                nn.AdaptiveAvgPool2d(1),  # -> (128, 1, 1), doubles as Grad-CAM's target layer input
            )
            self.dropout = nn.Dropout(0.3)
            self.classifier = nn.Linear(128, n_classes)

        def forward(self, x, return_embedding: bool = False):
            feats = self.features(x)              # (B, 128, 1, 1)
            embedding = torch.flatten(feats, 1)    # (B, 128)
            logits = self.classifier(self.dropout(embedding))
            if return_embedding:
                return logits, embedding
            return logits

        @property
        def gradcam_target_layer(self):
            """Last convolutional layer, used by W7's Grad-CAM implementation."""
            return self.features[9]  # the Conv2d immediately before AdaptiveAvgPool2d


ARCHITECTURE_REGISTRY = {"wafer_cnn_small": "WaferCNNSmall"}


def build_architecture(name: str, n_classes: int, in_channels: int = 3):
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is not installed — see README §Known gaps for how to enable W6.")
    if name not in ARCHITECTURE_REGISTRY:
        raise ValueError(f"Unknown architecture '{name}'. Available: {list(ARCHITECTURE_REGISTRY)}")
    return WaferCNNSmall(n_classes=n_classes, in_channels=in_channels)
