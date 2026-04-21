# -*- coding: utf-8 -*-
"""
Self-Pruning Neural Network — Training Pipeline
=================================================

Trains the SelfPruningCNN on CIFAR-10 for multiple lambda values,
saves the best model and comprehensive training results as JSON.
"""

import sys
import os
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import numpy as np

# Add parent to path for model import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import SelfPruningCNN, PrunableLinear, compute_sparsity_loss, compute_sparsity

# ─── Reproducibility ─────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# CIFAR-10 class names
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


# ─── Data Loading ────────────────────────────────────────────────────────────
def get_dataloaders(batch_size: int = 64, data_dir: str = None):
    """Load CIFAR-10 with standard normalisation."""
    if data_dir is None:
        # Use project root /data directory
        data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform
    )

    use_pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=use_pin
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=use_pin
    )

    return train_loader, test_loader


# ─── Training ────────────────────────────────────────────────────────────────
def train_model(model, train_loader, lam, epochs=10, lr=0.001):
    """Train with combined CrossEntropy + lambda * SparsityLoss."""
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
            sp_loss = compute_sparsity_loss(model, DEVICE)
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


# ─── Evaluation ──────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate_model(model, test_loader):
    """Evaluate model accuracy on the test set."""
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

    return round(100.0 * correct / total, 2)


# ─── Main Pipeline ───────────────────────────────────────────────────────────
def main():
    """
    Full pipeline:
      1. Load CIFAR-10
      2. For each lambda in [1e-5, 1e-4, 1e-3]:
         a. Build a fresh model
         b. Train with sparsity regularisation
         c. Evaluate test accuracy
         d. Compute sparsity metrics
      3. Save best model as model.pt
      4. Save training_results.json
    """
    BATCH_SIZE = 64
    EPOCHS = 5
    LR = 0.001
    LAMBDA_VALUES = [1e-5, 1e-4, 1e-3]

    backend_dir = os.path.dirname(os.path.abspath(__file__))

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

    results = {}
    all_losses = {}
    best_accuracy = 0.0
    best_lambda = None
    best_model_state = None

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

        for name, info in sparsity_info["layer_sparsity"].items():
            print(f"    {name} ({info['shape']}): "
                  f"{info['sparsity_pct']:.2f}% pruned "
                  f"({info['pruned']:,}/{info['total']:,})")

        # Collect all gate values for histogram
        gate_values = []
        for layer in model.get_prunable_layers():
            gate_values.append(layer.get_gates().numpy().flatten())
        gate_values = np.concatenate(gate_values)

        results[str(lam)] = {
            "lambda": lam,
            "accuracy": accuracy,
            "sparsity_pct": sparsity_info["sparsity_pct"],
            "total_weights": sparsity_info["total_weights"],
            "pruned_weights": sparsity_info["pruned_weights"],
            "active_weights": sparsity_info["active_weights"],
            "gate_values": gate_values.tolist(),
            "layer_sparsity": sparsity_info["layer_sparsity"],
            "loss_history": loss_history,
            "training_time": round(elapsed, 1),
        }
        all_losses[str(lam)] = loss_history

        # Track best model (highest accuracy)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_lambda = lam
            best_model_state = model.state_dict()

        print()

    # ─── Save Best Model ─────────────────────────────────────────────────
    model_path = os.path.join(backend_dir, "model.pt")
    torch.save({
        "model_state_dict": best_model_state,
        "lambda": best_lambda,
        "accuracy": best_accuracy,
        "classes": CIFAR10_CLASSES,
    }, model_path)
    print(f"\n[SAVED] Best model (lambda={best_lambda:.0e}, acc={best_accuracy:.2f}%) -> {model_path}")

    # ─── Save Training Results ───────────────────────────────────────────
    training_results = {
        "best_lambda": best_lambda,
        "best_accuracy": best_accuracy,
        "classes": CIFAR10_CLASSES,
        "hyperparameters": {
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LR,
            "lambda_values": LAMBDA_VALUES,
        },
        "results": results,
    }

    results_path = os.path.join(backend_dir, "training_results.json")
    with open(results_path, "w") as f:
        json.dump(training_results, f, indent=2)
    print(f"[SAVED] Training results -> {results_path}")

    # ─── Print Summary Table ─────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("                    SELF-PRUNING NEURAL NETWORK -- RESULTS")
    print("=" * 80)
    print(f"{'Lambda':<12} {'Test Acc (%)':<15} {'Sparsity (%)':<15} "
          f"{'Active Weights':<18} {'Pruned Weights':<18}")
    print("-" * 80)
    for lam_str, info in results.items():
        lam = info["lambda"]
        print(f"{lam:<12.0e} {info['accuracy']:<15.2f} "
              f"{info['sparsity_pct']:<15.2f} "
              f"{info['active_weights']:<18,} "
              f"{info['pruned_weights']:<18,}")
    print("=" * 80)

    print("\n[DONE] Training pipeline complete!")


if __name__ == "__main__":
    main()
