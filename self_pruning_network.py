# -*- coding: utf-8 -*-
"""
Self-Pruning Neural Network for CIFAR-10 Image Classification
==============================================================

This project implements dynamic weight pruning during training using learnable
gate parameters and L1 sparsity regularization. A custom PrunableLinear layer
replaces torch.nn.Linear, introducing per-weight gate scores that the network
learns to drive toward zero, effectively pruning unimportant connections.

Key ideas:
  - Each weight has a corresponding gate_score (learnable parameter).
  - gates = sigmoid(gate_scores)  ->  values in (0, 1)
  - pruned_weight = weight * gates  ->  gates near 0 disable the weight
  - Sparsity loss = lambda * sum(gates)  ->  encourages gates toward 0

Author : Auto-generated
Date   : 2026-04-21
"""

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (no GUI popup)
import matplotlib.pyplot as plt
import numpy as np
import time
import os

# -----------------------------------------------------------------------------
# 0. REPRODUCIBILITY
# -----------------------------------------------------------------------------
SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# 1. PRUNABLE LINEAR LAYER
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

    Gradients flow through both `weight` and `gate_scores`.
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
# 2. SELF-PRUNING CNN MODEL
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
# 3. SPARSITY LOSS
# =============================================================================
def compute_sparsity_loss(model: SelfPruningCNN) -> torch.Tensor:
    """
    L1 penalty on gate activations.

    SparsityLoss = sum( sigmoid(gate_scores) )  over all PrunableLinear layers.

    This encourages gate values toward 0, which effectively prunes weights.
    """
    loss = torch.tensor(0.0, device=DEVICE)
    for layer in model.get_prunable_layers():
        gates = torch.sigmoid(layer.gate_scores)
        loss = loss + gates.sum()
    return loss


# =============================================================================
# 4. SPARSITY METRIC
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
            "sparsity_pct": 100.0 * p / n if n > 0 else 0.0,
        }

    return {
        "sparsity_pct": 100.0 * pruned / total if total > 0 else 0.0,
        "total_weights": total,
        "pruned_weights": pruned,
        "active_weights": total - pruned,
        "layer_sparsity": layer_sparsity,
    }


# =============================================================================
# 5. DATASET
# =============================================================================
def get_dataloaders(batch_size: int = 64):
    """
    Load CIFAR-10 with standard normalisation.

    Returns train_loader, test_loader.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform
    )

    use_pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=use_pin
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=use_pin
    )

    return train_loader, test_loader


# =============================================================================
# 6. TRAINING LOOP
# =============================================================================
def train_model(
    model: SelfPruningCNN,
    train_loader: DataLoader,
    lam: float,
    epochs: int = 10,
    lr: float = 0.001,
) -> list:
    """
    Train the model with combined CrossEntropy + lambda * SparsityLoss.

    Parameters
    ----------
    model        : the network to train (moved to DEVICE internally)
    train_loader : CIFAR-10 training DataLoader
    lam          : sparsity regularisation strength (lambda)
    epochs       : number of training epochs
    lr           : learning rate for Adam

    Returns
    -------
    List of average training losses per epoch.
    """
    model.to(DEVICE)
    model.train()

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    loss_history = []

    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        running_ce = 0.0
        running_sp = 0.0
        num_batches = 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            ce_loss = criterion(outputs, labels)
            sp_loss = compute_sparsity_loss(model)
            total_loss = ce_loss + lam * sp_loss

            total_loss.backward()
            optimizer.step()

            running_loss += total_loss.item()
            running_ce += ce_loss.item()
            running_sp += sp_loss.item()
            num_batches += 1

        avg_loss = running_loss / num_batches
        avg_ce = running_ce / num_batches
        avg_sp = running_sp / num_batches
        loss_history.append(avg_loss)

        print(f"  Epoch [{epoch:2d}/{epochs}]  "
              f"Total: {avg_loss:.4f}  "
              f"CE: {avg_ce:.4f}  "
              f"Sparsity: {avg_sp:.1f}  "
              f"lam*Sparsity: {lam * avg_sp:.6f}", flush=True)

    return loss_history


# =============================================================================
# 7. EVALUATION
# =============================================================================
@torch.no_grad()
def evaluate_model(model: SelfPruningCNN, test_loader: DataLoader) -> float:
    """
    Evaluate model accuracy on the test set.

    Returns
    -------
    Accuracy as a percentage (0-100).
    """
    model.to(DEVICE)
    model.eval()

    correct = 0
    total = 0

    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    accuracy = 100.0 * correct / total
    return accuracy


# =============================================================================
# 8. VISUALIZATION
# =============================================================================
def plot_gate_distributions(results: dict, save_path: str = "gate_distributions.png"):
    """
    Plot histograms of gate values for each lambda value.

    A large spike near zero indicates successful pruning.
    """
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), squeeze=False)
    axes = axes[0]

    for idx, (lam, info) in enumerate(results.items()):
        ax = axes[idx]
        gate_vals = info["gate_values"]

        ax.hist(gate_vals, bins=100, color="#6C63FF", edgecolor="black",
                alpha=0.85, log=True)
        ax.set_title(f"lambda = {lam}\n"
                     f"Acc: {info['accuracy']:.2f}%  |  "
                     f"Sparsity: {info['sparsity_pct']:.2f}%",
                     fontsize=11, fontweight="bold")
        ax.set_xlabel("Gate Value", fontsize=10)
        ax.set_ylabel("Count (log scale)", fontsize=10)
        ax.axvline(x=0.01, color="red", linestyle="--", linewidth=1.2,
                   label="Pruning threshold (0.01)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle("Distribution of Gate Values Across Lambda Settings",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\n[PLOT] Gate distribution plot saved to: {save_path}")


def plot_training_curves(all_losses: dict, save_path: str = "training_curves.png"):
    """
    Plot training loss curves for each lambda value.
    """
    plt.figure(figsize=(10, 6))

    colors = ["#FF6B6B", "#6C63FF", "#48C774"]
    for idx, (lam, losses) in enumerate(all_losses.items()):
        plt.plot(range(1, len(losses) + 1), losses,
                 marker="o", linewidth=2, markersize=5,
                 color=colors[idx % len(colors)],
                 label=f"lambda = {lam}")

    plt.title("Training Loss Curves", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Total Loss", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[PLOT] Training curves saved to: {save_path}")


# =============================================================================
# 9. RESULTS TABLE
# =============================================================================
def print_results_table(results: dict):
    """
    Print a formatted comparison table of results across lambda values.
    """
    print("\n" + "=" * 80)
    print("                    SELF-PRUNING NEURAL NETWORK -- RESULTS")
    print("=" * 80)
    print(f"{'Lambda':<12} {'Test Acc (%)':<15} {'Sparsity (%)':<15} "
          f"{'Active Weights':<18} {'Pruned Weights':<18}")
    print("-" * 80)

    for lam, info in results.items():
        print(f"{lam:<12.0e} {info['accuracy']:<15.2f} "
              f"{info['sparsity_pct']:<15.2f} "
              f"{info['active_weights']:<18,} "
              f"{info['pruned_weights']:<18,}")

    print("-" * 80)

    # Parameter count comparison
    first_info = next(iter(results.values()))
    total = first_info["total_weights"]
    print(f"\nTotal gated parameters (per model): {total:,}")
    print(f"{'Lambda':<12} {'Original #':<15} {'After Pruning':<18} {'Compression':<15}")
    print("-" * 60)
    for lam, info in results.items():
        active = info["active_weights"]
        compression = total / active if active > 0 else float("inf")
        print(f"{lam:<12.0e} {total:<15,} {active:<18,} {compression:<15.2f}x")
    print("=" * 80)


# =============================================================================
# 10. MAIN EXECUTION
# =============================================================================
def main():
    """
    Full pipeline:
      1. Load CIFAR-10
      2. For each lambda in [1e-5, 1e-4, 1e-3]:
         a. Build a fresh model
         b. Train with sparsity regularisation
         c. Evaluate test accuracy
         d. Compute sparsity metrics
      3. Print comparison table
      4. Visualise gate distributions
    """
    # -- Hyperparameters ------------------------------------------------------
    BATCH_SIZE = 64
    EPOCHS = 5
    LR = 0.001
    LAMBDA_VALUES = [1e-5, 1e-4, 1e-3]

    # -- Load data ------------------------------------------------------------
    print(f"Using device: {DEVICE}")
    print("=" * 60)
    print("  Loading CIFAR-10 dataset ...")
    print("=" * 60)
    train_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE)
    print(f"  Training samples : {len(train_loader.dataset):,}")
    print(f"  Test samples     : {len(test_loader.dataset):,}")
    print(f"  Batch size       : {BATCH_SIZE}")
    print(f"  Epochs           : {EPOCHS}")
    print(f"  Learning rate    : {LR}")
    print(f"  Lambda values    : {LAMBDA_VALUES}")
    print()

    # -- Results storage ------------------------------------------------------
    results = {}       # lam -> {accuracy, sparsity_pct, ...}
    all_losses = {}    # lam -> [loss_per_epoch]

    # -- Train & evaluate for each lambda -------------------------------------
    for lam in LAMBDA_VALUES:
        print("-" * 60)
        print(f"  Training with lambda = {lam:.0e}")
        print("-" * 60)

        # Reset seed for fair comparison
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

        model = SelfPruningCNN()
        start_time = time.time()
        loss_history = train_model(model, train_loader, lam=lam,
                                   epochs=EPOCHS, lr=LR)
        elapsed = time.time() - start_time
        print(f"  Training time: {elapsed:.1f}s")

        # Evaluate
        accuracy = evaluate_model(model, test_loader)
        print(f"  Test accuracy: {accuracy:.2f}%")

        # Sparsity
        sparsity_info = compute_sparsity(model)
        print(f"  Overall sparsity: {sparsity_info['sparsity_pct']:.2f}%")
        print(f"  Active weights: {sparsity_info['active_weights']:,} / "
              f"{sparsity_info['total_weights']:,}")

        # Per-layer breakdown
        for name, info in sparsity_info["layer_sparsity"].items():
            print(f"    {name} ({info['shape']}): "
                  f"{info['sparsity_pct']:.2f}% pruned "
                  f"({info['pruned']:,}/{info['total']:,})")

        # Collect all gate values for histogram
        gate_values = []
        for layer in model.get_prunable_layers():
            gate_values.append(layer.get_gates().numpy().flatten())
        gate_values = np.concatenate(gate_values)

        results[lam] = {
            "accuracy": accuracy,
            "sparsity_pct": sparsity_info["sparsity_pct"],
            "total_weights": sparsity_info["total_weights"],
            "pruned_weights": sparsity_info["pruned_weights"],
            "active_weights": sparsity_info["active_weights"],
            "gate_values": gate_values,
            "layer_sparsity": sparsity_info["layer_sparsity"],
        }
        all_losses[lam] = loss_history
        print()

    # -- Print comparison table -----------------------------------------------
    print_results_table(results)

    # -- Visualise ------------------------------------------------------------
    plot_gate_distributions(results, save_path="gate_distributions.png")
    plot_training_curves(all_losses, save_path="training_curves.png")

    print("\n[DONE] All experiments complete!")


# -----------------------------------------------------------------------------
if __name__ == "__main__":
    main()
