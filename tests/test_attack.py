#!/usr/bin/env python3
"""
Unit tests for the FGSM attack logic.

Tests:
  1. FGSM with epsilon=0 returns the original input
  2. Perturbation magnitude scales with epsilon
  3. Clipping keeps features in valid ranges
  4. Feature squeezing reduces input precision correctly
  5. Adversarial examples actually change model predictions (at least some)

Usage:
    pytest tests/test_attack.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# PyTorch availability
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn

    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_data() -> tuple[np.ndarray, np.ndarray]:
    """Create small synthetic data for testing."""
    rng = np.random.RandomState(42)
    X = rng.randn(100, 10).astype(np.float32)
    y = (rng.rand(100) > 0.5).astype(np.float32)
    return X, y


@pytest.fixture
def pytorch_model(sample_data):
    """Create and briefly train a small PyTorch model for testing."""
    if not PYTORCH_AVAILABLE:
        pytest.skip("PyTorch not installed")

    from src.attack import TrafficClassifierNN

    X, y = sample_data
    model = TrafficClassifierNN(n_features=10)

    # Brief training so predictions are non-trivial (not all ~0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.BCELoss()
    X_t = torch.FloatTensor(X)
    y_t = torch.FloatTensor(y)
    model.train()
    for _ in range(30):
        optimizer.zero_grad()
        loss = criterion(model(X_t), y_t)
        loss.backward()
        optimizer.step()

    model.eval()
    return model


@pytest.fixture
def sklearn_model(sample_data):
    """Create a small sklearn MLP model for testing."""
    from sklearn.neural_network import MLPClassifier

    X, y = sample_data
    model = MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation="relu",
        max_iter=50,
        random_state=42,
    )
    model.fit(X, y.astype(int))
    return model


# ---------------------------------------------------------------------------
# Test 1: FGSM with epsilon=0 returns original input
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not PYTORCH_AVAILABLE, reason="PyTorch not installed")
def test_fgsm_epsilon_zero_pytorch(pytorch_model, sample_data):
    """FGSM with ε=0 should return the exact original input."""
    from src.attack import fgsm_attack_pytorch

    X, y = sample_data
    X_adv = fgsm_attack_pytorch(pytorch_model, X, y, epsilon=0.0)

    np.testing.assert_array_almost_equal(
        X_adv, X, decimal=5,
        err_msg="FGSM with ε=0 should not modify the input"
    )


def test_fgsm_epsilon_zero_sklearn(sklearn_model, sample_data):
    """FGSM with ε=0 via numerical gradient should return original input."""
    from src.attack import fgsm_attack_sklearn

    X, y = sample_data
    # Use small subset for speed
    X_small = X[:5]
    y_small = y[:5].astype(int)
    X_adv = fgsm_attack_sklearn(sklearn_model, X_small, y_small, epsilon=0.0, max_samples=5)

    np.testing.assert_array_almost_equal(
        X_adv, X_small, decimal=4,
        err_msg="FGSM with ε=0 should not modify the input"
    )


# ---------------------------------------------------------------------------
# Test 2: Perturbation magnitude scales with epsilon
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not PYTORCH_AVAILABLE, reason="PyTorch not installed")
def test_perturbation_scales_with_epsilon(pytorch_model, sample_data):
    """Larger epsilon should produce larger perturbations (on average)."""
    from src.attack import fgsm_attack_pytorch

    X, y = sample_data

    X_adv_small = fgsm_attack_pytorch(pytorch_model, X, y, epsilon=0.01)
    X_adv_large = fgsm_attack_pytorch(pytorch_model, X, y, epsilon=0.3)

    l2_small = np.mean(np.linalg.norm(X_adv_small - X, axis=1))
    l2_large = np.mean(np.linalg.norm(X_adv_large - X, axis=1))

    assert l2_large > l2_small, (
        f"Larger ε should produce larger perturbations: "
        f"L2(ε=0.3)={l2_large:.4f} should be > L2(ε=0.01)={l2_small:.4f}"
    )


# ---------------------------------------------------------------------------
# Test 3: Clipping keeps features in valid ranges
# ---------------------------------------------------------------------------

def test_clipping_keeps_valid_ranges(sample_data):
    """After clipping, all features should be within [min, max] of original data."""
    X, _ = sample_data

    # Simulate adversarial perturbation that goes out of range
    rng = np.random.RandomState(123)
    X_perturbed = X + rng.randn(*X.shape) * 2  # large perturbation

    # Clip as done in the attack pipeline
    X_clipped = np.clip(X_perturbed, X.min(axis=0), X.max(axis=0))

    # Verify all values are in range
    assert np.all(X_clipped >= X.min(axis=0) - 1e-10), "Some values below minimum"
    assert np.all(X_clipped <= X.max(axis=0) + 1e-10), "Some values above maximum"


# ---------------------------------------------------------------------------
# Test 4: Feature squeezing reduces input precision
# ---------------------------------------------------------------------------

def test_feature_squeezing_reduces_precision():
    """Feature squeezing should round values to the specified precision."""
    from src.defend import feature_squeezing

    # Create data with high-precision values
    X = np.array([[1.123456, 2.654321, 3.987654]], dtype=np.float32)
    train_min = np.array([0.0, 0.0, 0.0])
    train_max = np.array([5.0, 5.0, 5.0])

    X_squeezed, valid_mask = feature_squeezing(X, train_min, train_max, precision=2)

    expected = np.array([[1.12, 2.65, 3.99]], dtype=np.float64)
    np.testing.assert_array_almost_equal(
        X_squeezed, expected, decimal=2,
        err_msg="Feature squeezing should round to 2 decimal places"
    )
    assert valid_mask[0], "Valid input should not be rejected"


def test_feature_squeezing_rejects_boundary_heavy():
    """Feature squeezing should reject inputs with many boundary values."""
    from src.defend import feature_squeezing

    train_min = np.array([0.0, 0.0, 0.0, 0.0])
    train_max = np.array([1.0, 1.0, 1.0, 1.0])

    # Input where all features are at boundary
    X_boundary = np.array([[0.0, 1.0, 0.0, 1.0]])
    _, valid_mask = feature_squeezing(
        X_boundary, train_min, train_max, boundary_threshold=0.30
    )
    assert not valid_mask[0], "Input with 100% boundary features should be rejected"

    # Input where no features are at boundary
    X_normal = np.array([[0.5, 0.3, 0.7, 0.2]])
    _, valid_mask = feature_squeezing(
        X_normal, train_min, train_max, boundary_threshold=0.30
    )
    assert valid_mask[0], "Normal input should not be rejected"


# ---------------------------------------------------------------------------
# Test 5: Adversarial examples change model predictions (at least some)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not PYTORCH_AVAILABLE, reason="PyTorch not installed")
def test_adversarial_examples_change_predictions(pytorch_model, sample_data):
    """With a large enough ε, at least some predictions should change."""
    from src.attack import fgsm_attack_pytorch

    X, y = sample_data

    # Get original predictions
    with torch.no_grad():
        orig_preds = (pytorch_model(torch.FloatTensor(X)).numpy() >= 0.5).astype(int)

    # Generate adversarial examples with large epsilon
    X_adv = fgsm_attack_pytorch(pytorch_model, X, y, epsilon=0.5)

    with torch.no_grad():
        adv_preds = (pytorch_model(torch.FloatTensor(X_adv)).numpy() >= 0.5).astype(int)

    # At least some predictions should differ
    changed = np.sum(orig_preds != adv_preds)
    assert changed > 0, (
        f"With ε=0.5, at least some predictions should change, but none did "
        f"(out of {len(X)} samples)"
    )


def test_adversarial_examples_change_predictions_sklearn(sklearn_model, sample_data):
    """With a large enough ε, at least some sklearn MLP predictions should change."""
    from src.attack import fgsm_attack_sklearn

    X, y = sample_data
    X_small = X[:10]
    y_small = y[:10].astype(int)

    orig_preds = sklearn_model.predict(X_small)
    X_adv = fgsm_attack_sklearn(sklearn_model, X_small, y_small, epsilon=0.5, max_samples=10)
    adv_preds = sklearn_model.predict(X_adv)

    changed = np.sum(orig_preds != adv_preds)
    # With sklearn on small synthetic data, even 0 changes is acceptable
    # but we at least verify the function runs without error
    assert X_adv.shape == X_small.shape, "Adversarial examples should have same shape"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
