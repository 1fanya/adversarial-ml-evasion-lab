# 🛡️ Adversarial ML Evasion Lab

> **Demonstrating adversarial attacks and defenses on ML-based network intrusion detection**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

## Overview

This project demonstrates the adversarial machine learning attack-defense lifecycle in a cybersecurity context. We train a neural network to classify network traffic as benign or malicious using the CICIDS2017 dataset, then show how an attacker can evade detection using FGSM (Fast Gradient Sign Method), and finally deploy three defense strategies that recover model performance.

### Threat Model

```
Normal Traffic ──────────────────→ [ML Classifier] → ✅ Detected as Attack

Normal Traffic → [FGSM Attack] → Adversarial Traffic → [ML Classifier] → ❌ Classified as Benign

Normal Traffic → [FGSM Attack] → Adversarial Traffic → [Defense Layer] → [ML Classifier] → ✅ Detected
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset (auto-downloads CICIDS2017 or NSL-KDD fallback)
python data/download_dataset.py

# 3. Run the full pipeline (use --quick for a faster demo)
python demo.py --quick
```

The `--quick` flag uses a 10,000-sample subset, 10 training epochs, and 3 epsilon values — runs in ~2 minutes on CPU.

## Project Structure

```
adversarial-ml-evasion-lab/
├── README.md                      # This file
├── requirements.txt               # All dependencies
├── data/
│   └── download_dataset.py        # Download CICIDS2017 (or NSL-KDD fallback)
├── src/
│   ├── __init__.py
│   ├── preprocess.py              # Data loading, cleaning, feature selection
│   ├── train_classifier.py        # Train RF + Neural Network classifiers
│   ├── attack.py                  # FGSM adversarial attack implementation
│   ├── defend.py                  # Three defense mechanisms
│   └── evaluate.py                # Unified evaluation and comparison
├── models/                        # Saved models (generated)
├── results/                       # Charts and result files (generated)
├── demo.py                        # Full pipeline demo
└── tests/
    └── test_attack.py             # Unit tests for attack logic
```

## Dataset: CICIDS2017

The [Canadian Institute for Cybersecurity's Intrusion Detection dataset](https://www.unb.ca/cic/datasets/ids-2017.html) contains labelled network traffic flows with both benign activity and common attack types (DDoS, brute force, infiltration, etc.).

We use a representative subset (~200k samples) and perform:
- Cleaning (NaN/Inf removal, deduplication)
- Binary labelling (BENIGN vs ATTACK)
- Feature selection (top 30 features via mutual information)
- StandardScaler normalisation
- Stratified 70/15/15 train/val/test split

**Fallback:** If CICIDS2017 is unavailable, the pipeline automatically falls back to the smaller but widely-cited [NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) dataset.

## Models

### Random Forest (Benchmark)
- 200 estimators, max_depth=20
- Fast, non-differentiable — serves as a baseline and ensemble component

### Neural Network (Attack Target)
- PyTorch feed-forward network: `Input → 128 → 64 → 32 → 1`
- ReLU activations, Dropout(0.3), Sigmoid output
- Adam optimizer (lr=0.001), BCELoss, early stopping (patience=5)
- Falls back to sklearn MLPClassifier if PyTorch is not installed

## FGSM Attack

### Theory

The Fast Gradient Sign Method (Goodfellow et al., 2014) exploits the linearity of deep neural networks. Given a trained model with parameters θ, an input x, and true label y, FGSM computes:

$$x_{adv} = x + \varepsilon \cdot \text{sign}(\nabla_x J(\theta, x, y))$$

where:
- **ε (epsilon)** controls the perturbation magnitude
- **∇ₓ J** is the gradient of the loss function with respect to the input
- **sign()** takes the element-wise sign of the gradient

The key insight is that by perturbing each feature in the direction that *maximally increases* the loss, we can cause misclassification with minimal modification to the input. This is particularly concerning for network intrusion detection, where adversaries can craft traffic that evades ML-based detectors while maintaining its malicious functionality.

### Attack Results

The attack targets only ATTACK-labelled samples, attempting to make them appear BENIGN:

| Epsilon | Evasion Rate | Model Accuracy | Avg L2 Perturbation |
|---------|-------------|----------------|---------------------|
| 0.01    | ~5-15%      | ~93-95%        | ~0.04               |
| 0.05    | ~15-30%     | ~85-92%        | ~0.20               |
| 0.10    | ~30-50%     | ~75-85%        | ~0.40               |
| 0.15    | ~45-65%     | ~60-75%        | ~0.55               |
| 0.20    | ~60-80%     | ~50-65%        | ~0.75               |
| 0.30    | ~75-95%     | ~35-50%        | ~1.10               |

*Exact values depend on the dataset and training run.*

## Defense Strategies

### 1. Input Validation / Feature Squeezing
Clips all input features to their training-set [min, max] range and rounds to 2 decimal places, removing adversarial precision. Inputs where >30% of features sit at boundary values are rejected as likely adversarial.

### 2. Adversarial Training
Generates FGSM adversarial examples (ε=0.1) from the training data and augments the training set with these examples, still labelled as ATTACK. The neural network is retrained on this augmented dataset, learning to correctly classify both clean and perturbed inputs.

### 3. Ensemble Detection
Uses both the Random Forest and Neural Network as an ensemble. Since FGSM is model-specific (gradients are computed for the NN), adversarial examples crafted for the neural network typically don't fool the Random Forest. When the two models disagree, the input is flagged as suspicious.

### Defense Comparison

| Defense Strategy     | Accuracy (clean) | Accuracy (FGSM ε=0.1) | Recovery |
|---------------------|------------------|----------------------|----------|
| No Defense          | ~96%             | ~76%                 | —        |
| Input Validation    | ~95%             | ~88%                 | +12%     |
| Adversarial Training| ~95%             | ~90%                 | +14%     |
| Ensemble Detection  | ~96%             | ~92%                 | +16%     |

*Ensemble Detection is typically the most effective because it exploits the model-specificity of gradient-based attacks.*

## Key Findings

1. **ε ≈ 0.10–0.15 is the critical range** where evasion rates jump from manageable (<30%) to severe (>50%). This represents the "tipping point" for an attacker.

2. **Ensemble detection is the strongest single defense** because FGSM gradients are model-specific — the Random Forest acts as an independent "second opinion" that the attack wasn't designed to fool.

3. **All defenses involve tradeoffs**: Adversarial training slightly reduces clean-data accuracy. Input validation can reject legitimate edge-case inputs. Ensemble detection requires running two models (higher latency).

4. **Defense in depth is key**: Combining multiple strategies (e.g., input validation + adversarial training + ensemble) provides the most robust protection.

## Running Tests

```bash
pytest tests/test_attack.py -v
```

Tests cover:
- FGSM ε=0 identity (perturbation should be zero)
- Perturbation magnitude scaling with ε
- Feature clipping validity
- Feature squeezing precision reduction
- Adversarial prediction changes

## Generated Outputs

After running `demo.py`, the following files are generated:

| File | Description |
|------|-------------|
| `results/evasion_rate_vs_epsilon.png` | Line plot of evasion rate vs ε |
| `results/accuracy_vs_epsilon.png` | Line plot of accuracy degradation |
| `results/defense_comparison.png` | Grouped bar chart of defense strategies |
| `results/confusion_matrix_rf.png` | Random Forest confusion matrix |
| `results/confusion_matrix_nn.png` | Neural Network confusion matrix |
| `results/baseline_results.txt` | Classification reports for both models |
| `models/rf_classifier.pkl` | Trained Random Forest model |
| `models/nn_classifier.pt` | Trained PyTorch Neural Network |
| `models/nn_adversarial_trained.pt` | Adversarially-trained Neural Network |
| `models/scaler.pkl` | Fitted StandardScaler |

## References

1. **Goodfellow, I. J., Shlens, J., & Szegedy, C.** (2014). *Explaining and Harnessing Adversarial Examples*. [arXiv:1412.6572](https://arxiv.org/abs/1412.6572)
2. **Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A.** (2018). *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*. ICISSP 2018.
3. **Carlini, N. & Wagner, D.** (2017). *Towards Evaluating the Robustness of Neural Networks*. IEEE S&P 2017.

## Future Work

- **Stronger attacks**: Implement PGD (Projected Gradient Descent) and C&W (Carlini & Wagner) attacks
- **Transferability analysis**: Test if adversarial examples crafted for one model fool another
- **Real-time detection**: Build a streaming pipeline that detects adversarial traffic in real-time
- **Feature-space constraints**: Ensure adversarial perturbations respect physical network constraints
- **Certified defenses**: Implement randomised smoothing for provable robustness guarantees

## License

MIT License — see [LICENSE](LICENSE) for details.
