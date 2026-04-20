"""
Self-Pruning Neural Network for CIFAR-10
=========================================

This script implements a feed-forward neural network that learns to prune itself
during training. Each weight is associated with a learnable "gate" parameter that
controls whether the weight is active. An L1 sparsity penalty on the gates
encourages the network to zero out unimportant connections automatically.

Author: Self-Pruning Neural Network Assignment
"""

import os
import ssl
import time
import json
import numpy as np

# ── Fix SSL certificates on macOS (required for torchvision downloads) ──
try:
    import certifi
    os.environ["SSL_CERT_FILE"] = certifi.where()
except ImportError:
    pass

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms


# =============================================================================
# Part 1: The "Prunable" Linear Layer
# =============================================================================

class PrunableLinear(nn.Module):
    """
    A custom linear layer with learnable gate parameters for self-pruning.

    Each weight w_ij has an associated learnable gate score g_ij. During the
    forward pass, gate scores are passed through a sigmoid to produce gate
    values in [0, 1]. The effective weight becomes:

        pruned_weight_ij = weight_ij * sigmoid(gate_score_ij)

    When a gate value approaches 0, the corresponding weight is effectively
    removed (pruned) from the network.

    Parameters
    ----------
    in_features : int
        Number of input features.
    out_features : int
        Number of output features.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight and bias parameters (same as nn.Linear)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))

        # Gate score parameter — same shape as weight.
        # Initialized to positive values so that sigmoid(gate_scores) ≈ 0.73,
        # meaning all weights start active and gates learn which to close.
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        # Initialize parameters
        self._reset_parameters()

    def _reset_parameters(self):
        """Initialize weights with Kaiming uniform, bias with uniform, and
        gate scores with a constant so that initial gate values are ~0.73."""
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))

        # Bias initialization (same as nn.Linear)
        fan_in = self.in_features
        bound = 1.0 / np.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)

        # Gate scores initialized to 1.0 → sigmoid(1.0) ≈ 0.73
        # All weights start mostly active; the network learns which to prune.
        nn.init.constant_(self.gate_scores, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with gated weights.

        Steps:
            1. Compute gates = sigmoid(gate_scores)  → values in [0, 1]
            2. Compute pruned_weights = weight * gates  (element-wise)
            3. Return x @ pruned_weights^T + bias  (standard linear op)

        Gradients flow through both `weight` and `gate_scores` automatically
        because all operations are differentiable PyTorch ops.
        """
        # Step 1: Transform gate scores into gate values in [0, 1]
        gates = torch.sigmoid(self.gate_scores)

        # Step 2: Element-wise multiply weights by gates
        pruned_weights = self.weight * gates

        # Step 3: Standard linear operation: y = x @ W^T + b
        return F.linear(x, pruned_weights, self.bias)

    def get_gate_values(self) -> torch.Tensor:
        """Return the current gate values (after sigmoid), detached from graph."""
        with torch.no_grad():
            return torch.sigmoid(self.gate_scores).detach()

    def get_sparsity(self, threshold: float = 1e-2) -> float:
        """
        Compute the percentage of weights that are effectively pruned.

        A weight is considered pruned if its gate value < threshold.
        """
        gates = self.get_gate_values()
        num_pruned = (gates < threshold).sum().item()
        total = gates.numel()
        return (num_pruned / total) * 100.0

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"sparsity={self.get_sparsity():.1f}%")


# =============================================================================
# Part 2: The Self-Pruning Neural Network
# =============================================================================

class SelfPruningNetwork(nn.Module):
    """
    A feed-forward neural network for CIFAR-10 using PrunableLinear layers.

    Architecture:
        Input (3072) → PrunableLinear(512) → ReLU → BN → Dropout
                      → PrunableLinear(256) → ReLU → BN → Dropout
                      → PrunableLinear(128) → ReLU → BN → Dropout
                      → PrunableLinear(10)  → output logits

    The network is intentionally over-parameterized so that pruning can
    demonstrate meaningful compression.
    """

    def __init__(self):
        super().__init__()

        # Prunable fully-connected layers
        self.fc1 = PrunableLinear(3 * 32 * 32, 512)   # 3072 → 512
        self.fc2 = PrunableLinear(512, 256)             # 512  → 256
        self.fc3 = PrunableLinear(256, 128)             # 256  → 128
        self.fc4 = PrunableLinear(128, 10)              # 128  → 10

        # Batch normalization for stable training
        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
        self.bn3 = nn.BatchNorm1d(128)

        # Dropout for additional regularization
        self.dropout = nn.Dropout(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: flatten input, then feed through prunable layers."""
        x = x.view(x.size(0), -1)  # Flatten: (B, 3, 32, 32) → (B, 3072)

        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.fc3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.fc4(x)
        return x

    def get_all_gate_values(self) -> torch.Tensor:
        """Collect all gate values from every PrunableLinear layer into one tensor."""
        gate_list = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gate_list.append(module.get_gate_values().cpu().flatten())
        return torch.cat(gate_list)

    def compute_sparsity_loss(self) -> torch.Tensor:
        """
        Compute the L1 sparsity regularization loss.

        This is the sum of all gate values (sigmoid of gate_scores) across
        all PrunableLinear layers. Since sigmoid outputs are always positive,
        the L1 norm is simply their sum.

        Minimizing this term pushes gate values toward 0, encouraging pruning.
        """
        total = torch.tensor(0.0, device=next(self.parameters()).device)
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                total = total + gates.sum()
        return total

    def get_overall_sparsity(self, threshold: float = 1e-2) -> float:
        """Compute the overall sparsity percentage across all prunable layers."""
        total_pruned = 0
        total_weights = 0
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = module.get_gate_values()
                total_pruned += (gates < threshold).sum().item()
                total_weights += gates.numel()
        return (total_pruned / total_weights) * 100.0 if total_weights > 0 else 0.0

    def print_layer_sparsity(self):
        """Print a per-layer sparsity summary."""
        print("\n" + "=" * 60)
        print("  Layer-wise Sparsity Report")
        print("=" * 60)
        for name, module in self.named_modules():
            if isinstance(module, PrunableLinear):
                gates = module.get_gate_values()
                sparsity = module.get_sparsity()
                mean_gate = gates.mean().item()
                print(f"  {name:8s}  "
                      f"shape={tuple(module.weight.shape)}  "
                      f"sparsity={sparsity:6.2f}%  "
                      f"mean_gate={mean_gate:.4f}")
        print(f"\n  Overall sparsity: {self.get_overall_sparsity():.2f}%")
        print("=" * 60)


# =============================================================================
# Part 3: Data Loading Utilities
# =============================================================================

def get_cifar10_loaders(batch_size: int = 128, num_workers: int = 2):
    """
    Load the CIFAR-10 dataset with standard data augmentation for training.

    Returns
    -------
    train_loader, test_loader : DataLoader
    """
    # Training transforms: augmentation + normalization
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                              (0.2470, 0.2435, 0.2616)),
    ])

    # Test transforms: normalization only
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                              (0.2470, 0.2435, 0.2616)),
    ])

    # Download and load datasets
    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform_train
    )
    test_set = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform_test
    )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    return train_loader, test_loader


# =============================================================================
# Part 4: Training and Evaluation
# =============================================================================

def train_one_epoch(model, train_loader, optimizer, device, lambda_sparse):
    """
    Train the model for one epoch.

    Parameters
    ----------
    model : SelfPruningNetwork
    train_loader : DataLoader
    optimizer : torch.optim.Optimizer
    device : torch.device
    lambda_sparse : float
        Sparsity regularization coefficient (λ).

    Returns
    -------
    avg_loss : float
        Average total loss over the epoch.
    avg_acc : float
        Training accuracy over the epoch.
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()

        # Forward pass
        outputs = model(inputs)

        # Classification loss (Cross-Entropy)
        cls_loss = F.cross_entropy(outputs, targets)

        # Sparsity loss (L1 norm of all gate values)
        sparsity_loss = model.compute_sparsity_loss()

        # Total loss = Classification Loss + λ * Sparsity Loss
        total_loss_batch = cls_loss + lambda_sparse * sparsity_loss

        # Backward pass and optimization
        total_loss_batch.backward()
        optimizer.step()

        # Track metrics
        total_loss += total_loss_batch.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    avg_loss = total_loss / len(train_loader)
    avg_acc = 100.0 * correct / total
    return avg_loss, avg_acc


def evaluate(model, test_loader, device):
    """
    Evaluate the model on the test set.

    Returns
    -------
    test_acc : float
        Test accuracy in percent.
    test_loss : float
        Average cross-entropy loss on the test set.
    """
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = F.cross_entropy(outputs, targets)

            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    test_acc = 100.0 * correct / total
    test_loss /= len(test_loader)
    return test_acc, test_loss


def train_and_evaluate(lambda_sparse, num_epochs=30, batch_size=128,
                       learning_rate=1e-3, device=None):
    """
    Full training and evaluation pipeline for a given lambda value.

    Parameters
    ----------
    lambda_sparse : float
        The sparsity regularization coefficient (λ).
    num_epochs : int
        Number of training epochs.
    batch_size : int
        Batch size for data loaders.
    learning_rate : float
        Learning rate for the Adam optimizer.
    device : torch.device or None
        Compute device. Auto-detected if None.

    Returns
    -------
    results : dict
        Dictionary with keys: lambda, test_accuracy, sparsity, gate_values,
        train_losses, test_accuracies, sparsities_over_time.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available()
                              else "mps" if torch.backends.mps.is_available()
                              else "cpu")

    print(f"\n{'#' * 70}")
    print(f"  Training with λ = {lambda_sparse}")
    print(f"  Device: {device} | Epochs: {num_epochs} | LR: {learning_rate}")
    print(f"{'#' * 70}\n")

    # Data
    train_loader, test_loader = get_cifar10_loaders(batch_size)

    # Model
    model = SelfPruningNetwork().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")

    # Optimizer — Adam works well for training both weights and gates
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0)

    # Learning rate scheduler — cosine annealing for smoother convergence
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    # Tracking
    train_losses = []
    test_accuracies = []
    sparsities_over_time = []

    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, device, lambda_sparse
        )

        # Evaluate
        test_acc, test_loss = evaluate(model, test_loader, device)

        # Sparsity
        sparsity = model.get_overall_sparsity()

        # Step scheduler
        scheduler.step()

        # Track
        train_losses.append(train_loss)
        test_accuracies.append(test_acc)
        sparsities_over_time.append(sparsity)

        # Print progress every 5 epochs or at the last epoch
        if epoch % 5 == 0 or epoch == 1 or epoch == num_epochs:
            elapsed = time.time() - start_time
            print(f"  Epoch {epoch:3d}/{num_epochs}  |  "
                  f"Train Loss: {train_loss:.4f}  |  "
                  f"Train Acc: {train_acc:.2f}%  |  "
                  f"Test Acc: {test_acc:.2f}%  |  "
                  f"Sparsity: {sparsity:.2f}%  |  "
                  f"Time: {elapsed:.1f}s")

    # Final evaluation
    final_test_acc, _ = evaluate(model, test_loader, device)
    final_sparsity = model.get_overall_sparsity()
    gate_values = model.get_all_gate_values().numpy()

    # Print layer-wise report
    model.print_layer_sparsity()

    elapsed_total = time.time() - start_time
    print(f"\n  Final Results for λ = {lambda_sparse}:")
    print(f"    Test Accuracy:  {final_test_acc:.2f}%")
    print(f"    Sparsity:       {final_sparsity:.2f}%")
    print(f"    Training Time:  {elapsed_total:.1f}s\n")

    return {
        "lambda": lambda_sparse,
        "test_accuracy": final_test_acc,
        "sparsity": final_sparsity,
        "gate_values": gate_values,
        "train_losses": train_losses,
        "test_accuracies": test_accuracies,
        "sparsities_over_time": sparsities_over_time,
    }


# =============================================================================
# Part 5: Visualization
# =============================================================================

def plot_gate_distribution(gate_values, lambda_val, save_path="gate_distribution.png"):
    """
    Plot a histogram of gate values showing the distribution.

    A successful self-pruning network will show:
    - A large spike near 0 (pruned weights)
    - A cluster of values away from 0 (active weights)
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(gate_values, bins=100, color="#4C72B0", edgecolor="white",
            linewidth=0.5, alpha=0.85)

    ax.set_xlabel("Gate Value (sigmoid output)", fontsize=13)
    ax.set_ylabel("Count", fontsize=13)
    ax.set_title(f"Distribution of Gate Values (λ = {lambda_val})", fontsize=15)
    ax.axvline(x=0.01, color="red", linestyle="--", linewidth=1.5,
               label=f"Pruning threshold (0.01)")

    # Add sparsity annotation
    num_pruned = (gate_values < 0.01).sum()
    total = len(gate_values)
    sparsity_pct = 100.0 * num_pruned / total
    ax.text(0.97, 0.95,
            f"Pruned: {num_pruned:,}/{total:,}\nSparsity: {sparsity_pct:.1f}%",
            transform=ax.transAxes, fontsize=11,
            verticalalignment="top", horizontalalignment="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="wheat", alpha=0.8))

    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Gate distribution plot saved to: {save_path}")


def plot_training_curves(all_results, save_path="training_curves.png"):
    """
    Plot training loss, test accuracy, and sparsity over epochs for all λ values.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]

    for i, result in enumerate(all_results):
        lam = result["lambda"]
        color = colors[i % len(colors)]
        epochs = range(1, len(result["train_losses"]) + 1)

        # Training Loss
        axes[0].plot(epochs, result["train_losses"],
                     label=f"λ={lam}", color=color, linewidth=2)

        # Test Accuracy
        axes[1].plot(epochs, result["test_accuracies"],
                     label=f"λ={lam}", color=color, linewidth=2)

        # Sparsity
        axes[2].plot(epochs, result["sparsities_over_time"],
                     label=f"λ={lam}", color=color, linewidth=2)

    axes[0].set_title("Training Loss", fontsize=14)
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Total Loss", fontsize=12)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Test Accuracy", fontsize=14)
    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Accuracy (%)", fontsize=12)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    axes[2].set_title("Sparsity Over Training", fontsize=14)
    axes[2].set_xlabel("Epoch", fontsize=12)
    axes[2].set_ylabel("Sparsity (%)", fontsize=12)
    axes[2].legend(fontsize=10)
    axes[2].grid(True, alpha=0.3)

    plt.suptitle("Self-Pruning Network: Training Dynamics", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Training curves plot saved to: {save_path}")


def plot_sparsity_vs_accuracy(all_results, save_path="sparsity_vs_accuracy.png"):
    """
    Scatter plot showing the trade-off between sparsity and accuracy
    for different lambda values.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    lambdas = [r["lambda"] for r in all_results]
    sparsities = [r["sparsity"] for r in all_results]
    accuracies = [r["test_accuracy"] for r in all_results]

    scatter = ax.scatter(sparsities, accuracies, s=200, c=range(len(lambdas)),
                         cmap="coolwarm", edgecolors="black", linewidth=1.5,
                         zorder=5)

    for i, lam in enumerate(lambdas):
        ax.annotate(f"λ={lam}", (sparsities[i], accuracies[i]),
                    textcoords="offset points", xytext=(10, 10),
                    fontsize=11, fontweight="bold")

    ax.set_xlabel("Sparsity (%)", fontsize=13)
    ax.set_ylabel("Test Accuracy (%)", fontsize=13)
    ax.set_title("Sparsity vs. Accuracy Trade-off", fontsize=15)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Sparsity vs. accuracy plot saved to: {save_path}")


# =============================================================================
# Part 6: Main Execution
# =============================================================================

def main():
    """
    Main entry point. Trains the self-pruning network with multiple lambda
    values and generates all reports and visualizations.
    """
    print("=" * 70)
    print("  Self-Pruning Neural Network — CIFAR-10 Experiment")
    print("=" * 70)

    # Detect device
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available()
                          else "cpu")
    print(f"\n  Using device: {device}")

    # Create output directory for results
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)

    # ── Hyperparameters ──
    NUM_EPOCHS = 40
    BATCH_SIZE = 128
    LEARNING_RATE = 1e-3

    # Lambda values to compare: low, medium, high
    # Higher lambdas are needed to push gates fully below the pruning threshold
    LAMBDA_VALUES = [1e-4, 5e-3, 1e-2]

    # ── Run experiments ──
    all_results = []

    for lam in LAMBDA_VALUES:
        result = train_and_evaluate(
            lambda_sparse=lam,
            num_epochs=NUM_EPOCHS,
            batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE,
            device=device,
        )
        all_results.append(result)

    # ── Print Summary Table ──
    print("\n" + "=" * 70)
    print("  SUMMARY OF RESULTS")
    print("=" * 70)
    print(f"  {'Lambda':<12} {'Test Accuracy':<18} {'Sparsity (%)':<15}")
    print(f"  {'-' * 12} {'-' * 18} {'-' * 15}")
    for r in all_results:
        print(f"  {r['lambda']:<12.1e} {r['test_accuracy']:<18.2f} {r['sparsity']:<15.2f}")
    print("=" * 70)

    # ── Save results as JSON ──
    results_json = []
    for r in all_results:
        results_json.append({
            "lambda": r["lambda"],
            "test_accuracy": r["test_accuracy"],
            "sparsity": r["sparsity"],
        })
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results_json, f, indent=2)
    print(f"\n  Results saved to {output_dir}/results.json")

    # ── Generate Plots ──

    # 1. Gate distribution for each lambda
    for r in all_results:
        lam_str = f"{r['lambda']:.0e}".replace("+", "").replace("-", "neg")
        plot_gate_distribution(
            r["gate_values"], r["lambda"],
            save_path=os.path.join(output_dir, f"gate_distribution_lambda_{lam_str}.png"),
        )

    # 2. Gate distribution for the best model (highest accuracy among reasonable sparsity)
    # We pick the model with the best balance — medium lambda
    best_result = max(all_results, key=lambda r: r["test_accuracy"])
    plot_gate_distribution(
        best_result["gate_values"], best_result["lambda"],
        save_path=os.path.join(output_dir, "gate_distribution_best.png"),
    )

    # 3. Training curves comparison
    plot_training_curves(all_results,
                         save_path=os.path.join(output_dir, "training_curves.png"))

    # 4. Sparsity vs. accuracy trade-off
    plot_sparsity_vs_accuracy(all_results,
                              save_path=os.path.join(output_dir, "sparsity_vs_accuracy.png"))

    print(f"\n  All plots saved to '{output_dir}/' directory.")
    print("  Done!\n")


if __name__ == "__main__":
    main()
