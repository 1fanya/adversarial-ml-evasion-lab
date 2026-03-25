#!/usr/bin/env python3
"""
Defense mechanisms against FGSM adversarial attacks.

Implements three strategies:
  1. Input Validation / Feature Squeezing
  2. Adversarial Training (retrain on augmented data)
  3. Ensemble Detection (RF + NN agreement)

Usage:
    python src/defend.py [--epsilon 0.1]
"""

import argparse
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score
from tqdm import tqdm

# ---------------------------------------------------------------------------
# PyTorch imports
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False

if PYTORCH_AVAILABLE:
    from src.attack import TrafficClassifierNN


# ---------------------------------------------------------------------------
# Prediction helpers (unify PyTorch / sklearn interface)
# ---------------------------------------------------------------------------

def _predict(model: Any, X: np.ndarray, is_pytorch: bool) -> np.ndarray:
    """Return binary predictions from either model type."""
    if is_pytorch and PYTORCH_AVAILABLE:
        device = next(model.parameters()).device
        model.eval()
        with torch.no_grad():
            probs = model(torch.FloatTensor(X).to(device)).cpu().numpy()
        return (probs >= 0.5).astype(int)
    else:
        return model.predict(X)


# ---------------------------------------------------------------------------
# Defense 1: Input Validation / Feature Squeezing
# ---------------------------------------------------------------------------

def feature_squeezing(
    X: np.ndarray,
    train_min: np.ndarray,
    train_max: np.ndarray,
    precision: int = 2,
    boundary_threshold: float = 0.30,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply feature squeezing as a pre-processing defense.

    Steps:
      1. Clip features to their training-set [min, max] range
      2. Round to `precision` decimal places to reduce adversarial precision
      3. Flag inputs where > boundary_threshold of features sit at boundaries

    Returns
    -------
    X_squeezed : ndarray — cleaned inputs
    valid_mask : ndarray[bool] — True for inputs that pass validation
    """
    # 1. Clip to training range
    X_clipped = np.clip(X, train_min, train_max)

    # 2. Round to reduce precision
    X_squeezed = np.round(X_clipped, precision)

    # 3. Reject boundary-heavy inputs
    at_min = np.isclose(X_squeezed, train_min, atol=1e-6)
    at_max = np.isclose(X_squeezed, train_max, atol=1e-6)
    boundary_fraction = (at_min | at_max).mean(axis=1)
    valid_mask = boundary_fraction <= boundary_threshold

    return X_squeezed, valid_mask


def evaluate_feature_squeezing(
    model: Any,
    X_clean: np.ndarray,
    X_adv: np.ndarray,
    y_true_clean: np.ndarray,
    y_true_adv: np.ndarray,
    train_min: np.ndarray,
    train_max: np.ndarray,
    is_pytorch: bool,
) -> dict:
    """Evaluate feature-squeezing defense on clean and adversarial data."""
    # Clean data
    X_sq_clean, mask_clean = feature_squeezing(X_clean, train_min, train_max)
    pred_clean = _predict(model, X_sq_clean[mask_clean], is_pytorch)
    acc_clean = accuracy_score(y_true_clean[mask_clean], pred_clean)

    # Adversarial data
    X_sq_adv, mask_adv = feature_squeezing(X_adv, train_min, train_max)
    # For rejected samples, we flag them as ATTACK (suspicious)
    pred_adv = np.ones(len(X_adv), dtype=int)  # default: flag as attack
    if mask_adv.any():
        pred_adv[mask_adv] = _predict(model, X_sq_adv[mask_adv], is_pytorch)
    acc_adv = accuracy_score(y_true_adv, pred_adv)

    return {
        "name": "Input Validation",
        "acc_clean": acc_clean,
        "acc_adv": acc_adv,
        "rejected_clean": (~mask_clean).sum(),
        "rejected_adv": (~mask_adv).sum(),
    }


# ---------------------------------------------------------------------------
# Defense 2: Adversarial Training
# ---------------------------------------------------------------------------

def adversarial_training(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    models_dir: Path,
    epsilon: float = 0.1,
    epochs: int = 50,
    patience: int = 5,
    batch_size: int = 256,
) -> Any:
    """
    Retrain the neural network on original + adversarial training data.

    Generates FGSM adversarial examples from the training set, combines them
    with the originals, and trains a new model on the augmented dataset.
    """
    if not PYTORCH_AVAILABLE:
        # sklearn fallback
        return _adversarial_training_sklearn(X_train, y_train, X_val, y_val, models_dir, epsilon)

    from src.attack import fgsm_attack_pytorch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load original model to generate adversarial examples
    meta = torch.load(models_dir / "nn_meta.pt", weights_only=True)
    n_features = meta["n_features"]
    original_model = TrafficClassifierNN(n_features).to(device)
    original_model.load_state_dict(torch.load(models_dir / "nn_classifier.pt", weights_only=True))
    original_model.eval()

    # Generate adversarial versions of ATTACK training samples
    attack_mask = y_train == 1
    X_attack_train = X_train[attack_mask]
    y_attack_train = y_train[attack_mask].astype(np.float32)

    print(f"  → Generating adversarial training samples (ε={epsilon})...")
    X_adv_train = fgsm_attack_pytorch(original_model, X_attack_train, y_attack_train, epsilon)

    # Augment: original data + adversarial examples (still labelled as ATTACK)
    X_augmented = np.vstack([X_train, X_adv_train])
    y_augmented = np.concatenate([y_train, y_train[attack_mask]])
    print(f"  → Augmented training set: {len(y_augmented):,} samples")

    # Shuffle
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(y_augmented))
    X_augmented = X_augmented[perm]
    y_augmented = y_augmented[perm]

    # Train new model
    print("  → Training adversarially-robust model...")
    model = TrafficClassifierNN(n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()

    train_ds = TensorDataset(
        torch.FloatTensor(X_augmented), torch.FloatTensor(y_augmented)
    )
    val_ds = TensorDataset(
        torch.FloatTensor(X_val), torch.FloatTensor(y_val.astype(np.float32))
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    best_val_loss = float("inf")
    no_improve = 0
    save_path = models_dir / "nn_adversarial_trained.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            out = model(X_b)
            loss = criterion(out, y_b)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                val_loss += criterion(model(X_b), y_b).item() * len(y_b)
        val_loss /= len(val_ds)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0
            torch.save(model.state_dict(), save_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"    → Early stopping at epoch {epoch}")
                break

    model.load_state_dict(torch.load(save_path, weights_only=True))
    model.eval()
    print(f"  → Saved adversarially-trained model to {save_path}")
    return model


def _adversarial_training_sklearn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    models_dir: Path,
    epsilon: float,
) -> Any:
    """Fallback adversarial training using sklearn."""
    from sklearn.neural_network import MLPClassifier
    from src.attack import fgsm_attack_sklearn

    # Load original
    model = joblib.load(models_dir / "nn_classifier.pkl")

    attack_mask = y_train == 1
    X_attack_train = X_train[attack_mask]
    y_attack_train = y_train[attack_mask]

    print(f"  → Generating adversarial training samples (ε={epsilon}, sklearn)...")
    X_adv_train = fgsm_attack_sklearn(model, X_attack_train, y_attack_train, epsilon, max_samples=2000)

    X_augmented = np.vstack([X_train, X_adv_train])
    y_augmented = np.concatenate([y_train, y_train[attack_mask][:len(X_adv_train)]])

    print(f"  → Augmented training set: {len(y_augmented):,} samples")
    print("  → Training adversarially-robust MLP...")

    new_model = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        max_iter=200,
        early_stopping=True,
        random_state=42,
    )
    new_model.fit(X_augmented, y_augmented)

    save_path = models_dir / "nn_adversarial_trained.pkl"
    joblib.dump(new_model, save_path)
    print(f"  → Saved adversarially-trained MLP to {save_path}")
    return new_model


# ---------------------------------------------------------------------------
# Defense 3: Ensemble Detection
# ---------------------------------------------------------------------------

def ensemble_detection(
    rf_model: Any,
    nn_model: Any,
    X: np.ndarray,
    y_true: np.ndarray,
    is_pytorch: bool,
) -> dict:
    """
    Use Random Forest + Neural Network as an ensemble detector.

    Decision rule:
      - If both models agree → accept the prediction
      - If they disagree → flag as suspicious (predict ATTACK to be safe)

    FGSM is model-specific: adversarial examples crafted for the NN
    often don't fool the RF, so the ensemble catches many evasion attempts.
    """
    rf_pred = rf_model.predict(X)
    nn_pred = _predict(nn_model, X, is_pytorch)

    # Ensemble: agree → use prediction; disagree → flag as ATTACK (1)
    ensemble_pred = np.where(rf_pred == nn_pred, rf_pred, 1)

    acc = accuracy_score(y_true, ensemble_pred)
    disagree_rate = np.mean(rf_pred != nn_pred)

    return {
        "accuracy": acc,
        "disagree_rate": disagree_rate,
        "predictions": ensemble_pred,
    }


# ---------------------------------------------------------------------------
# Full defense pipeline
# ---------------------------------------------------------------------------

def defense_pipeline(
    data_dir: Path,
    models_dir: Path,
    results_dir: Path,
    epsilon: float = 0.1,
    nn_epochs: int = 50,
) -> list[dict]:
    """
    Run all three defense strategies and compare results.

    Returns list of defense result dicts.
    """
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    test_data = np.load(data_dir / "test.npz")
    train_data = np.load(data_dir / "train.npz")
    val_data = np.load(data_dir / "val.npz")
    X_test, y_test = test_data["X"], test_data["y"]
    X_train, y_train = train_data["X"], train_data["y"]
    X_val, y_val = val_data["X"], val_data["y"]

    # Load training stats for feature squeezing
    stats = np.load(data_dir / "train_stats.npz")
    train_min, train_max = stats["min"], stats["max"]

    # Load models
    from src.attack import load_nn_model, fgsm_attack_pytorch
    nn_model, is_pytorch = load_nn_model(models_dir)
    rf_model = joblib.load(models_dir / "rf_classifier.pkl")

    # Generate adversarial test data
    attack_mask = y_test == 1
    X_attack = X_test[attack_mask]
    y_attack = y_test[attack_mask]

    print(f"\n  Generating adversarial test samples (ε={epsilon})...")
    if is_pytorch and PYTORCH_AVAILABLE:
        X_adv = fgsm_attack_pytorch(nn_model, X_attack, y_attack.astype(np.float32), epsilon)
    else:
        from src.attack import fgsm_attack_sklearn
        X_adv = fgsm_attack_sklearn(nn_model, X_attack, y_attack, epsilon)
    X_adv = np.clip(X_adv, X_test.min(axis=0), X_test.max(axis=0))

    # Build full adversarial test set (benign stays, attack replaced)
    X_test_adv = X_test.copy()
    X_test_adv[attack_mask] = X_adv

    # --- No Defense (baseline) ---
    pred_no_def = _predict(nn_model, X_test_adv, is_pytorch)
    acc_no_def_adv = accuracy_score(y_test, pred_no_def)
    pred_clean = _predict(nn_model, X_test, is_pytorch)
    acc_no_def_clean = accuracy_score(y_test, pred_clean)

    defense_results = [
        {
            "name": "No Defense",
            "acc_clean": acc_no_def_clean,
            "acc_adv": acc_no_def_adv,
            "recovery": 0.0,
        }
    ]
    print(f"\n  {'Defense Strategy':<25} | {'Acc (clean)':>11} | {'Acc (FGSM ε={:.2f})'.format(epsilon):>20} | {'Recovery':>9}")
    print(f"  {'-'*25}-+-{'-'*11}-+-{'-'*20}-+-{'-'*9}")
    print(f"  {'No Defense':<25} | {acc_no_def_clean:>10.1%} | {acc_no_def_adv:>19.1%} | {'—':>9}")

    # --- Defense 1: Input Validation ---
    print("\n  [Defense 1] Input Validation / Feature Squeezing...")
    # For adversarial accuracy, apply squeezing to the adversarial attack samples
    sq_result = evaluate_feature_squeezing(
        nn_model, X_test, X_test_adv, y_test, y_test,
        train_min, train_max, is_pytorch,
    )
    recovery = sq_result["acc_adv"] - acc_no_def_adv
    defense_results.append({
        "name": "Input Validation",
        "acc_clean": sq_result["acc_clean"],
        "acc_adv": sq_result["acc_adv"],
        "recovery": recovery,
    })
    print(f"  {'Input Validation':<25} | {sq_result['acc_clean']:>10.1%} | {sq_result['acc_adv']:>19.1%} | {recovery:>+8.1%}")

    # --- Defense 2: Adversarial Training ---
    print("\n  [Defense 2] Adversarial Training...")
    adv_model = adversarial_training(
        X_train, y_train, X_val, y_val,
        models_dir, epsilon=epsilon, epochs=nn_epochs,
    )
    is_adv_pytorch = PYTORCH_AVAILABLE and hasattr(adv_model, "parameters")
    pred_adv_clean = _predict(adv_model, X_test, is_adv_pytorch)
    pred_adv_attacked = _predict(adv_model, X_test_adv, is_adv_pytorch)
    acc_at_clean = accuracy_score(y_test, pred_adv_clean)
    acc_at_adv = accuracy_score(y_test, pred_adv_attacked)
    recovery = acc_at_adv - acc_no_def_adv
    defense_results.append({
        "name": "Adversarial Training",
        "acc_clean": acc_at_clean,
        "acc_adv": acc_at_adv,
        "recovery": recovery,
    })
    print(f"  {'Adversarial Training':<25} | {acc_at_clean:>10.1%} | {acc_at_adv:>19.1%} | {recovery:>+8.1%}")

    # --- Defense 3: Ensemble Detection ---
    print("\n  [Defense 3] Ensemble Detection (RF + NN)...")
    ens_clean = ensemble_detection(rf_model, nn_model, X_test, y_test, is_pytorch)
    ens_adv = ensemble_detection(rf_model, nn_model, X_test_adv, y_test, is_pytorch)
    recovery = ens_adv["accuracy"] - acc_no_def_adv
    defense_results.append({
        "name": "Ensemble Detection",
        "acc_clean": ens_clean["accuracy"],
        "acc_adv": ens_adv["accuracy"],
        "recovery": recovery,
    })
    print(f"  {'Ensemble Detection':<25} | {ens_clean['accuracy']:>10.1%} | {ens_adv['accuracy']:>19.1%} | {recovery:>+8.1%}")
    print(f"    (Model disagreement on adversarial data: {ens_adv['disagree_rate']:.1%})")

    # Save comparison chart
    _save_defense_chart(defense_results, epsilon, results_dir)

    return defense_results


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def _save_defense_chart(results: list[dict], epsilon: float, results_dir: Path) -> None:
    """Save a grouped bar chart comparing defense strategies."""
    names = [r["name"] for r in results]
    acc_clean = [r["acc_clean"] * 100 for r in results]
    acc_adv = [r["acc_adv"] * 100 for r in results]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, acc_clean, width, label="Clean Data", color="#2196F3")
    bars2 = ax.bar(x + width / 2, acc_adv, width, label=f"FGSM ε={epsilon}", color="#F44336")

    ax.set_xlabel("Defense Strategy", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Defense Strategy Comparison", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.legend()
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis="y")

    # Add value labels on bars
    for bar in bars1 + bars2:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3), textcoords="offset points",
            ha="center", fontsize=9,
        )

    fig.tight_layout()
    path = results_dir / "defense_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\n  → Saved: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run defense mechanisms")
    parser.add_argument("--epsilon", type=float, default=0.1, help="FGSM epsilon")
    parser.add_argument("--data", type=str, default="data/", help="Data directory")
    parser.add_argument("--models", type=str, default="models/", help="Models directory")
    parser.add_argument("--results", type=str, default="results/", help="Results directory")
    parser.add_argument("--epochs", type=int, default=50, help="Adversarial training epochs")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = project_root / data_path
    models_path = Path(args.models)
    if not models_path.is_absolute():
        models_path = project_root / models_path
    results_path = Path(args.results)
    if not results_path.is_absolute():
        results_path = project_root / results_path

    print("=== Defense Mechanisms ===")
    defense_pipeline(data_path, models_path, results_path, epsilon=args.epsilon, nn_epochs=args.epochs)
    print("\n✅ Defense evaluation complete!")
