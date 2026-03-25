#!/usr/bin/env python3
"""
Unified evaluation and comparison for the Adversarial ML Evasion Lab.

Provides utilities for cross-model and cross-defense evaluation, summary
tables, and comparison reports.

Usage:
    python src/evaluate.py [--data data/] [--models models/] [--results results/]
"""

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

try:
    import torch
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False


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


def evaluate_model(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    model_name: str,
    is_pytorch: bool = False,
) -> dict:
    """
    Evaluate a single model and return a metrics dictionary.

    Parameters
    ----------
    model : trained model (sklearn or PyTorch)
    X : input features
    y : true labels
    model_name : descriptive name for the model
    is_pytorch : whether the model is a PyTorch module

    Returns
    -------
    dict with keys: name, accuracy, precision, recall, f1
    """
    y_pred = _predict(model, X, is_pytorch)

    return {
        "name": model_name,
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
    }


def print_comparison_table(results: list[dict]) -> None:
    """Print a formatted comparison table from a list of metric dicts."""
    header = f"  {'Model':<30} | {'Accuracy':>9} | {'Precision':>10} | {'Recall':>7} | {'F1':>6}"
    sep = f"  {'-'*30}-+-{'-'*9}-+-{'-'*10}-+-{'-'*7}-+-{'-'*6}"
    print(header)
    print(sep)
    for r in results:
        print(
            f"  {r['name']:<30} | {r['accuracy']:>8.1%} | "
            f"{r['precision']:>9.1%} | {r['recall']:>6.1%} | {r['f1']:>5.3f}"
        )


def full_evaluation(
    data_dir: Path,
    models_dir: Path,
    results_dir: Path,
) -> list[dict]:
    """
    Run evaluation across all available models and print summary.
    """
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load test data
    test_data = np.load(data_dir / "test.npz")
    X_test, y_test = test_data["X"], test_data["y"]

    results = []

    # Random Forest
    rf_path = models_dir / "rf_classifier.pkl"
    if rf_path.exists():
        rf = joblib.load(rf_path)
        results.append(evaluate_model(rf, X_test, y_test, "Random Forest"))

    # Neural Network (original)
    from src.attack import load_nn_model
    try:
        nn_model, is_pytorch = load_nn_model(models_dir)
        results.append(evaluate_model(nn_model, X_test, y_test, "Neural Network", is_pytorch))
    except FileNotFoundError:
        pass

    # Neural Network (adversarially trained)
    adv_pt = models_dir / "nn_adversarial_trained.pt"
    adv_pkl = models_dir / "nn_adversarial_trained.pkl"
    if PYTORCH_AVAILABLE and adv_pt.exists():
        meta = torch.load(models_dir / "nn_meta.pt", weights_only=True)
        from src.attack import TrafficClassifierNN
        adv_model = TrafficClassifierNN(meta["n_features"])
        adv_model.load_state_dict(torch.load(adv_pt, weights_only=True))
        adv_model.eval()
        results.append(evaluate_model(adv_model, X_test, y_test, "NN (Adversarially Trained)", True))
    elif adv_pkl.exists():
        adv_model = joblib.load(adv_pkl)
        results.append(evaluate_model(adv_model, X_test, y_test, "NN (Adversarially Trained)"))

    if results:
        print("\n  Model Evaluation Summary (Test Set)")
        print(f"  {'=' * 75}")
        print_comparison_table(results)

    # Save summary
    summary_path = results_dir / "evaluation_summary.txt"
    with open(summary_path, "w") as f:
        f.write("Model Evaluation Summary\n")
        f.write("=" * 60 + "\n\n")
        for r in results:
            f.write(f"{r['name']}:\n")
            f.write(f"  Accuracy:  {r['accuracy']:.4f}\n")
            f.write(f"  Precision: {r['precision']:.4f}\n")
            f.write(f"  Recall:    {r['recall']:.4f}\n")
            f.write(f"  F1:        {r['f1']:.4f}\n\n")
    print(f"\n  → Saved evaluation summary to {summary_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified model evaluation")
    parser.add_argument("--data", type=str, default="data/", help="Data directory")
    parser.add_argument("--models", type=str, default="models/", help="Models directory")
    parser.add_argument("--results", type=str, default="results/", help="Results directory")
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

    print("=== Model Evaluation ===")
    full_evaluation(data_path, models_path, results_path)
    print("\n✅ Evaluation complete!")
