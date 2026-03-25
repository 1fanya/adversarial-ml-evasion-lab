#!/usr/bin/env python3
"""
Train classifiers for the Adversarial ML Evasion Lab.

Trains two models on preprocessed network traffic data:
  1. Random Forest — primary benchmark classifier
  2. Neural Network — differentiable model needed for FGSM attacks

The neural network uses PyTorch when available, falling back to sklearn's
MLPClassifier if PyTorch is not installed.

Usage:
    python src/train_classifier.py [--data data/] [--output models/]
"""

import argparse
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for servers / CI
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tqdm import tqdm

# ---------------------------------------------------------------------------
# PyTorch import — graceful fallback to sklearn MLP
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False


# ---------------------------------------------------------------------------
# PyTorch Neural Network definition
# ---------------------------------------------------------------------------

if PYTORCH_AVAILABLE:

    class TrafficClassifierNN(nn.Module):
        """
        Simple feed-forward network for binary traffic classification.

        Architecture (as specified):
          Input → 128 (ReLU, Dropout 0.3)
                → 64  (ReLU, Dropout 0.3)
                → 32  (ReLU)
                → 1   (Sigmoid)
        """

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
# Training helpers
# ---------------------------------------------------------------------------

def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    models_dir: Path,
    results_dir: Path,
) -> RandomForestClassifier:
    """Train a Random Forest classifier and save it."""
    print("\n  Training Random Forest (200 trees, max_depth=20)...")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    # Evaluate on test set
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    print(f"  → Random Forest — Accuracy={acc:.4f}, Precision={prec:.4f}, Recall={rec:.4f}, F1={f1:.4f}")

    # Save model
    model_path = models_dir / "rf_classifier.pkl"
    joblib.dump(rf, model_path)
    print(f"  → Saved to {model_path}")

    # Confusion matrix
    _save_confusion_matrix(y_test, y_pred, results_dir / "confusion_matrix_rf.png", "Random Forest")

    return rf


def train_neural_network_pytorch(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    models_dir: Path,
    results_dir: Path,
    epochs: int = 50,
    batch_size: int = 256,
    patience: int = 5,
) -> Any:
    """Train a PyTorch neural network with early stopping."""
    print("\n  Training Neural Network (PyTorch)...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  → Device: {device}")

    n_features = X_train.shape[1]
    model = TrafficClassifierNN(n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()

    # DataLoaders
    train_ds = TensorDataset(
        torch.FloatTensor(X_train), torch.FloatTensor(y_train)
    )
    val_ds = TensorDataset(
        torch.FloatTensor(X_val), torch.FloatTensor(y_val)
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    # Training loop with early stopping
    best_val_loss = float("inf")
    epochs_no_improve = 0
    train_losses, val_losses = [], []

    for epoch in range(1, epochs + 1):
        # --- Train ---
        model.train()
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            out = model(X_batch)
            loss = criterion(out, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(y_batch)
        train_loss = epoch_loss / len(train_ds)
        train_losses.append(train_loss)

        # --- Validate ---
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                out = model(X_batch)
                val_loss += criterion(out, y_batch).item() * len(y_batch)
        val_loss /= len(val_ds)
        val_losses.append(val_loss)

        if epoch % 5 == 0 or epoch == 1:
            print(f"    Epoch {epoch:3d}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            # Save best checkpoint
            torch.save(model.state_dict(), models_dir / "nn_classifier.pt")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"    → Early stopping at epoch {epoch} (patience={patience})")
                break

    # Load best checkpoint for evaluation
    model.load_state_dict(torch.load(models_dir / "nn_classifier.pt", weights_only=True))
    model.eval()

    # Evaluate on test set
    with torch.no_grad():
        X_test_t = torch.FloatTensor(X_test).to(device)
        probs = model(X_test_t).cpu().numpy()
    y_pred = (probs >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    print(f"  → Neural Network — Accuracy={acc:.4f}, Precision={prec:.4f}, Recall={rec:.4f}, F1={f1:.4f}")
    print(f"  → Saved to {models_dir / 'nn_classifier.pt'}")

    # Save n_features metadata so attack.py can reconstruct the model
    torch.save({"n_features": n_features}, models_dir / "nn_meta.pt")

    # Confusion matrix
    _save_confusion_matrix(y_test, y_pred, results_dir / "confusion_matrix_nn.png", "Neural Network")

    # Save training curves
    _save_training_curves(train_losses, val_losses, results_dir / "nn_training_curves.png")

    return model


def train_neural_network_sklearn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    models_dir: Path,
    results_dir: Path,
) -> Any:
    """Fallback: train an sklearn MLPClassifier when PyTorch is not available."""
    from sklearn.neural_network import MLPClassifier

    print("\n  Training Neural Network (sklearn MLPClassifier — PyTorch not available)...")
    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        max_iter=200,
        early_stopping=True,
        random_state=42,
        verbose=False,
    )
    mlp.fit(X_train, y_train)

    y_pred = mlp.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    print(f"  → MLP — Accuracy={acc:.4f}, Precision={prec:.4f}, Recall={rec:.4f}, F1={f1:.4f}")

    model_path = models_dir / "nn_classifier.pkl"
    joblib.dump(mlp, model_path)
    print(f"  → Saved to {model_path}")

    _save_confusion_matrix(y_test, y_pred, results_dir / "confusion_matrix_nn.png", "Neural Network (MLP)")

    return mlp


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

def _save_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, path: Path, title: str
) -> None:
    """Save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["BENIGN", "ATTACK"],
        yticklabels=["BENIGN", "ATTACK"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {title}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  → Saved confusion matrix to {path}")


def _save_training_curves(
    train_losses: list[float], val_losses: list[float], path: Path
) -> None:
    """Save a training/validation loss plot."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_losses, label="Train Loss")
    ax.plot(val_losses, label="Val Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE Loss")
    ax.set_title("Neural Network Training Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def train_models(
    data_dir: Path,
    models_dir: Path,
    results_dir: Path,
    nn_epochs: int = 50,
) -> dict[str, Any]:
    """
    Train both classifiers and return them.

    Returns
    -------
    dict with keys 'rf' and 'nn' containing the trained models.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load preprocessed data
    train_data = np.load(data_dir / "train.npz")
    val_data = np.load(data_dir / "val.npz")
    test_data = np.load(data_dir / "test.npz")

    X_train, y_train = train_data["X"], train_data["y"]
    X_val, y_val = val_data["X"], val_data["y"]
    X_test, y_test = test_data["X"], test_data["y"]

    print(f"  Data loaded: {X_train.shape[0]:,} train, {X_val.shape[0]:,} val, {X_test.shape[0]:,} test")
    print(f"  Features: {X_train.shape[1]}")

    # --- Random Forest ---
    rf = train_random_forest(X_train, y_train, X_test, y_test, models_dir, results_dir)

    # --- Neural Network ---
    if PYTORCH_AVAILABLE:
        nn_model = train_neural_network_pytorch(
            X_train, y_train, X_val, y_val, X_test, y_test,
            models_dir, results_dir, epochs=nn_epochs,
        )
    else:
        nn_model = train_neural_network_sklearn(
            X_train, y_train, X_test, y_test, models_dir, results_dir,
        )

    # Save classification reports
    _save_classification_reports(
        rf, nn_model, X_test, y_test, results_dir,
    )

    return {"rf": rf, "nn": nn_model}


def _save_classification_reports(
    rf: Any, nn_model: Any, X_test: np.ndarray, y_test: np.ndarray, results_dir: Path
) -> None:
    """Save a combined classification report for both models."""
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / "baseline_results.txt"

    rf_pred = rf.predict(X_test)

    if PYTORCH_AVAILABLE:
        import torch as _torch
        nn_model.eval()
        device = next(nn_model.parameters()).device
        with _torch.no_grad():
            probs = nn_model(_torch.FloatTensor(X_test).to(device)).cpu().numpy()
        nn_pred = (probs >= 0.5).astype(int)
    else:
        nn_pred = nn_model.predict(X_test)

    with open(report_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("Baseline Classification Results\n")
        f.write("=" * 60 + "\n\n")

        f.write("--- Random Forest ---\n")
        f.write(classification_report(y_test, rf_pred, target_names=["BENIGN", "ATTACK"], labels=[0, 1]))
        f.write("\n\n")

        f.write("--- Neural Network ---\n")
        f.write(classification_report(y_test, nn_pred, target_names=["BENIGN", "ATTACK"], labels=[0, 1]))
    print(f"  → Saved classification reports to {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train traffic classifiers")
    parser.add_argument("--data", type=str, default="data/", help="Processed data directory")
    parser.add_argument("--output", type=str, default="models/", help="Models output directory")
    parser.add_argument("--results", type=str, default="results/", help="Results output directory")
    parser.add_argument("--epochs", type=int, default=50, help="NN training epochs")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = project_root / data_path
    models_path = Path(args.output)
    if not models_path.is_absolute():
        models_path = project_root / models_path
    results_path = Path(args.results)
    if not results_path.is_absolute():
        results_path = project_root / results_path

    print("=== Training Classifiers ===")
    train_models(data_path, models_path, results_path, nn_epochs=args.epochs)
    print("\n✅ Training complete!")
