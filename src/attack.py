#!/usr/bin/env python3
"""
FGSM (Fast Gradient Sign Method) adversarial attack implementation.

Generates adversarial examples from ATTACK-labelled test samples so that
they evade the neural network classifier.  Supports both PyTorch (gradient-
based) and sklearn MLP (numerical gradient) backends.

Core formula:
    x_adv = x + ε · sign(∇_x L(θ, x, y))

Usage:
    python src/attack.py [--model models/nn_classifier.pt] [--epsilon 0.1]
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------------------
# PyTorch imports (optional)
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn

    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False

# Reuse model class from training (import if PyTorch available)
if PYTORCH_AVAILABLE:
    # We import the class definition inline so this file also works standalone.
    class TrafficClassifierNN(nn.Module):
        """Mirror of the model defined in train_classifier.py."""

        def __init__(self, n_features: int) -> None:
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(n_features, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
                nn.Sigmoid(),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.network(x).squeeze(-1)


# ---------------------------------------------------------------------------
# FGSM — PyTorch
# ---------------------------------------------------------------------------

def fgsm_attack_pytorch(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    """
    Generate adversarial examples using FGSM with PyTorch autograd.

    Parameters
    ----------
    model : TrafficClassifierNN  (PyTorch)
    X : ndarray of shape (n_samples, n_features)
    y : ndarray of shape (n_samples,) — true labels
    epsilon : float — perturbation magnitude

    Returns
    -------
    X_adv : ndarray — adversarial counterparts of X
    """
    device = next(model.parameters()).device
    model.eval()  # we still need gradients w.r.t. input, but dropout should be off
    criterion = nn.BCELoss()

    X_tensor = torch.FloatTensor(X).to(device)
    y_tensor = torch.FloatTensor(y).to(device)

    # Enable gradient computation on the input
    X_tensor.requires_grad_(True)

    # Forward pass
    output = model(X_tensor)
    loss = criterion(output, y_tensor)

    # Backward pass — gradient of loss w.r.t. input
    model.zero_grad()
    loss.backward()

    # FGSM: perturb in the direction of the gradient sign
    grad_sign = X_tensor.grad.data.sign()
    X_adv = X_tensor.data + epsilon * grad_sign

    return X_adv.cpu().numpy()


# ---------------------------------------------------------------------------
# FGSM — sklearn (numerical gradient)
# ---------------------------------------------------------------------------

def _numerical_gradient(model: Any, x: np.ndarray, y: int, delta: float = 1e-5) -> np.ndarray:
    """
    Compute gradient of the cross-entropy loss w.r.t. input using finite
    differences.  Works with any model that has .predict_proba().

    This is slower than autograd but serves as a PyTorch-free fallback.
    """
    grad = np.zeros_like(x)
    for i in range(len(x)):
        x_plus = x.copy()
        x_plus[i] += delta
        x_minus = x.copy()
        x_minus[i] -= delta
        # Cross-entropy loss components
        loss_plus = -np.log(model.predict_proba([x_plus])[0][y] + 1e-10)
        loss_minus = -np.log(model.predict_proba([x_minus])[0][y] + 1e-10)
        grad[i] = (loss_plus - loss_minus) / (2 * delta)
    return grad


def fgsm_attack_sklearn(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    epsilon: float,
    max_samples: int = 2000,
) -> np.ndarray:
    """
    Generate adversarial examples using FGSM with numerical gradients.

    Slower than PyTorch — limits samples processed for practicality.
    """
    # Limit samples because numerical gradient is O(n_features) per sample
    if len(X) > max_samples:
        idx = np.random.RandomState(42).choice(len(X), max_samples, replace=False)
        X = X[idx]
        y = y[idx]

    X_adv = X.copy()
    for i in tqdm(range(len(X)), desc="  FGSM (numerical grad)"):
        grad = _numerical_gradient(model, X[i], int(y[i]))
        X_adv[i] = X[i] + epsilon * np.sign(grad)
    return X_adv


# ---------------------------------------------------------------------------
# Attack runner
# ---------------------------------------------------------------------------

def run_fgsm_attack(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epsilons: list[float] | None = None,
    use_pytorch: bool = True,
) -> dict:
    """
    Run FGSM attack at multiple epsilon values and measure impact.

    Returns
    -------
    dict with keys:
      - results : list of dicts (one per epsilon)
      - adversarial_samples : dict mapping epsilon → X_adv for attack samples
    """
    if epsilons is None:
        epsilons = [0.01, 0.05, 0.1, 0.15, 0.2, 0.3]

    # Isolate ATTACK samples (label=1) — we perturb these to evade detection
    attack_mask = y_test == 1
    X_attack = X_test[attack_mask]
    y_attack = y_test[attack_mask]

    print(f"  Total test samples : {len(y_test):,}")
    print(f"  ATTACK samples     : {len(y_attack):,}")

    results = []
    adv_samples = {}

    # Baseline accuracy (no attack)
    if use_pytorch and PYTORCH_AVAILABLE:
        device = next(model.parameters()).device
        model.eval()
        with torch.no_grad():
            probs = model(torch.FloatTensor(X_test).to(device)).cpu().numpy()
        baseline_pred = (probs >= 0.5).astype(int)
    else:
        baseline_pred = model.predict(X_test)
    baseline_acc = np.mean(baseline_pred == y_test)
    print(f"  Baseline accuracy  : {baseline_acc:.4f}")

    print(f"\n  {'Epsilon':>8} | {'Evasion Rate':>13} | {'Model Accuracy':>15} | {'Avg L2 Perturbation':>20}")
    print(f"  {'-'*8}-+-{'-'*13}-+-{'-'*15}-+-{'-'*20}")

    for eps in epsilons:
        # Generate adversarial examples for ATTACK samples only
        if use_pytorch and PYTORCH_AVAILABLE:
            X_adv = fgsm_attack_pytorch(model, X_attack, y_attack.astype(np.float32), eps)
        else:
            X_adv = fgsm_attack_sklearn(model, X_attack, y_attack, eps)

        # Clip perturbed values to valid range (based on min/max of original data)
        # This keeps features realistic
        X_adv = np.clip(X_adv, X_test.min(axis=0), X_test.max(axis=0))
        adv_samples[eps] = X_adv

        # Evaluate: how many ATTACK samples now labeled BENIGN?
        if use_pytorch and PYTORCH_AVAILABLE:
            with torch.no_grad():
                adv_probs = model(torch.FloatTensor(X_adv).to(device)).cpu().numpy()
            adv_pred = (adv_probs >= 0.5).astype(int)
        else:
            adv_pred = model.predict(X_adv)

        # Evasion rate: fraction of ATTACK samples misclassified as BENIGN
        evasion_rate = np.mean(adv_pred == 0)  # predicted benign when actually attack

        # Overall accuracy: replace attack samples with adversarial versions
        X_full = X_test.copy()
        X_full[attack_mask] = X_adv[:np.sum(attack_mask)]  # in case of truncation
        if use_pytorch and PYTORCH_AVAILABLE:
            with torch.no_grad():
                full_probs = model(torch.FloatTensor(X_full).to(device)).cpu().numpy()
            full_pred = (full_probs >= 0.5).astype(int)
        else:
            full_pred = model.predict(X_full)
        overall_acc = np.mean(full_pred == y_test)

        # Mean L2 perturbation
        l2 = np.mean(np.linalg.norm(X_adv - X_attack, axis=1))

        results.append({
            "epsilon": eps,
            "evasion_rate": evasion_rate,
            "accuracy": overall_acc,
            "l2_perturbation": l2,
        })

        print(f"  {eps:>8.2f} | {evasion_rate:>12.1%} | {overall_acc:>14.1%} | {l2:>20.3f}")

    return {"results": results, "adversarial_samples": adv_samples}


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def save_attack_charts(results: list[dict], results_dir: Path) -> None:
    """Save evasion-rate and accuracy-vs-epsilon line plots."""
    results_dir.mkdir(parents=True, exist_ok=True)
    epsilons = [r["epsilon"] for r in results]
    evasion_rates = [r["evasion_rate"] * 100 for r in results]
    accuracies = [r["accuracy"] * 100 for r in results]

    # --- Evasion rate vs epsilon ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epsilons, evasion_rates, "ro-", linewidth=2, markersize=8)
    ax.set_xlabel("Epsilon (ε)", fontsize=12)
    ax.set_ylabel("Evasion Rate (%)", fontsize=12)
    ax.set_title("FGSM Evasion Rate vs. Perturbation Magnitude", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(results_dir / "evasion_rate_vs_epsilon.png", dpi=150)
    plt.close(fig)
    print(f"  → Saved: {results_dir / 'evasion_rate_vs_epsilon.png'}")

    # --- Accuracy vs epsilon ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epsilons, accuracies, "bs-", linewidth=2, markersize=8)
    ax.set_xlabel("Epsilon (ε)", fontsize=12)
    ax.set_ylabel("Model Accuracy (%)", fontsize=12)
    ax.set_title("Model Accuracy Degradation Under FGSM Attack", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(results_dir / "accuracy_vs_epsilon.png", dpi=150)
    plt.close(fig)
    print(f"  → Saved: {results_dir / 'accuracy_vs_epsilon.png'}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_nn_model(models_dir: Path) -> tuple[Any, bool]:
    """
    Load the neural network model from disk.

    Returns (model, is_pytorch).
    """
    pt_path = models_dir / "nn_classifier.pt"
    pkl_path = models_dir / "nn_classifier.pkl"

    if PYTORCH_AVAILABLE and pt_path.exists():
        meta = torch.load(models_dir / "nn_meta.pt", weights_only=True)
        n_features = meta["n_features"]
        model = TrafficClassifierNN(n_features)
        model.load_state_dict(torch.load(pt_path, weights_only=True))
        model.eval()
        print(f"  → Loaded PyTorch model from {pt_path}")
        return model, True
    elif pkl_path.exists():
        import joblib
        model = joblib.load(pkl_path)
        print(f"  → Loaded sklearn model from {pkl_path}")
        return model, False
    else:
        raise FileNotFoundError(
            f"No neural network model found in {models_dir}. "
            "Run train_classifier.py first."
        )


def attack_pipeline(
    data_dir: Path,
    models_dir: Path,
    results_dir: Path,
    epsilons: list[float] | None = None,
) -> dict:
    """
    Full attack pipeline: load model + data, run FGSM at multiple epsilons,
    save results and charts.
    """
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    model, is_pytorch = load_nn_model(models_dir)

    # Load test data
    test_data = np.load(data_dir / "test.npz")
    X_test, y_test = test_data["X"], test_data["y"]

    # Run attack
    attack_results = run_fgsm_attack(
        model, X_test, y_test,
        epsilons=epsilons,
        use_pytorch=is_pytorch,
    )

    # Save charts
    print("\n  Saving attack visualisations...")
    save_attack_charts(attack_results["results"], results_dir)

    # Save adversarial samples (for the default epsilon = 0.1)
    default_eps = 0.1
    if default_eps in attack_results["adversarial_samples"]:
        save_path = results_dir / "adversarial_samples.npz"
        np.savez(
            save_path,
            X_adv=attack_results["adversarial_samples"][default_eps],
            epsilon=default_eps,
        )
        print(f"  → Saved adversarial samples to {save_path}")

    return attack_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run FGSM adversarial attack")
    parser.add_argument("--model", type=str, default="models/nn_classifier.pt", help="Model path")
    parser.add_argument("--data", type=str, default="data/", help="Data directory")
    parser.add_argument("--results", type=str, default="results/", help="Results directory")
    parser.add_argument("--epsilon", type=float, default=None, help="Single epsilon to test")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = project_root / data_path
    models_path = Path(args.model)
    if not models_path.is_absolute():
        models_path = project_root / "models"
    results_path = Path(args.results)
    if not results_path.is_absolute():
        results_path = project_root / results_path

    epsilons = [args.epsilon] if args.epsilon else None

    print("=== FGSM Adversarial Attack ===")
    attack_pipeline(data_path, models_path, results_path, epsilons=epsilons)
    print("\n✅ Attack complete!")
