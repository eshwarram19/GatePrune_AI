# -*- coding: utf-8 -*-
"""
Self-Pruning Neural Network — Model Definition
================================================

Custom PrunableLinear layer and SelfPruningCNN architecture for CIFAR-10.
Extracted from self_pruning_network.py for use in the web application.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# PRUNABLE LINEAR LAYER
# =============================================================================
class PrunableLinear(nn.Module):
    """
    Drop-in replacement for nn.Linear with learnable per-weight gates.

    Parameters
    ----------
    in_features  : int - size of each input sample
    out_features : int - size of each output sample

    Learnable parameters
    --------------------
    weight       : (out_features, in_features) - standard linear weight
    bias         : (out_features,)             - standard bias term
    gate_scores  : (out_features, in_features) - raw scores passed through
                   sigmoid to produce gates in (0, 1)

    Forward pass
    ------------
    gates         = sigmoid(gate_scores)
    pruned_weight = weight * gates
    output        = input @ pruned_weight^T + bias
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight & bias (same init as nn.Linear)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))

        # Gate scores - initialised so that sigmoid ~ 1 (gates fully open)
        # Using a value of 5.0 gives sigmoid(5) ~ 0.993
        self.gate_scores = nn.Parameter(torch.full((out_features, in_features), 5.0))

        # Kaiming uniform initialisation for weights (matches nn.Linear)
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        # Bias initialisation (uniform in +/-1/sqrt(fan_in))
        bound = 1.0 / (in_features ** 0.5)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute soft gates in (0, 1)
        gates = torch.sigmoid(self.gate_scores)
        # Element-wise masking of weights
        pruned_weight = self.weight * gates
        # Standard linear transformation
        return F.linear(x, pruned_weight, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return the current gate values (detached, on CPU)."""
        return torch.sigmoid(self.gate_scores).detach().cpu()

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, bias=True, gated=True")


# =============================================================================
# SELF-PRUNING CNN MODEL
# =============================================================================
class SelfPruningCNN(nn.Module):
    """
    Hybrid CNN + PrunableLinear classifier for CIFAR-10.

    Architecture
    ------------
    Feature extractor (standard Conv layers - no pruning):
        Conv2d(3->32, 3x3, pad=1) -> ReLU -> MaxPool2d(2)
        Conv2d(32->64, 3x3, pad=1) -> ReLU -> MaxPool2d(2)
        Flatten  ->  64 x 8 x 8 = 4096

    Classifier (prunable fully-connected layers):
        PrunableLinear(4096 -> 512) -> ReLU
        PrunableLinear(512  -> 256) -> ReLU
        PrunableLinear(256  -> 10)
    """

    def __init__(self):
        super().__init__()

        # -- Feature extractor ------------------------------------------------
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),   # 32x32 -> 32x32
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                               # 32x32 -> 16x16

            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # 16x16 -> 16x16
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                               # 16x16 -> 8x8
        )

        # -- Classifier with prunable layers ----------------------------------
        self.classifier = nn.Sequential(
            PrunableLinear(64 * 8 * 8, 512),   # 4096 -> 512
            nn.ReLU(inplace=True),
            PrunableLinear(512, 256),            # 512  -> 256
            nn.ReLU(inplace=True),
            PrunableLinear(256, 10),             # 256  -> 10
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)  # Flatten: (B, 64, 8, 8) -> (B, 4096)
        x = self.classifier(x)
        return x

    def get_prunable_layers(self) -> list:
        """Return all PrunableLinear layers in the model."""
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]


# =============================================================================
# SPARSITY LOSS
# =============================================================================
def compute_sparsity_loss(model: SelfPruningCNN, device: torch.device) -> torch.Tensor:
    """
    L1 penalty on gate activations.

    SparsityLoss = sum( sigmoid(gate_scores) )  over all PrunableLinear layers.
    """
    loss = torch.tensor(0.0, device=device)
    for layer in model.get_prunable_layers():
        gates = torch.sigmoid(layer.gate_scores)
        loss = loss + gates.sum()
    return loss


# =============================================================================
# SPARSITY METRIC
# =============================================================================
def compute_sparsity(model: SelfPruningCNN, threshold: float = 1e-2) -> dict:
    """
    Calculate the percentage of gate values below `threshold`.

    Returns
    -------
    dict with keys:
        'sparsity_pct'    : overall sparsity percentage
        'total_weights'   : total number of gated weights
        'pruned_weights'  : number of weights with gate < threshold
        'active_weights'  : number of weights with gate >= threshold
        'layer_sparsity'  : per-layer sparsity percentages
    """
    total = 0
    pruned = 0
    layer_sparsity = {}

    for i, layer in enumerate(model.get_prunable_layers()):
        gates = layer.get_gates()
        n = gates.numel()
        p = (gates < threshold).sum().item()
        total += n
        pruned += p
        layer_sparsity[f"PrunableLinear_{i}"] = {
            "shape": f"{layer.in_features}->{layer.out_features}",
            "total": n,
            "pruned": p,
            "active": n - p,
            "sparsity_pct": round(100.0 * p / n, 2) if n > 0 else 0.0,
        }

    return {
        "sparsity_pct": round(100.0 * pruned / total, 2) if total > 0 else 0.0,
        "total_weights": total,
        "pruned_weights": pruned,
        "active_weights": total - pruned,
        "layer_sparsity": layer_sparsity,
    }
