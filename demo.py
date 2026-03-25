#!/usr/bin/env python3
"""
Full pipeline demo for the Adversarial ML Evasion Lab.

Runs the entire pipeline end-to-end:
  1. Download & preprocess data
  2. Train classifiers (RF + NN)
  3. Launch FGSM attacks
  4. Deploy defenses
  5. Generate visualisations

Usage:
    python demo.py [--quick]        # --quick uses smaller subset for speed
"""

import argparse
import sys
import time
from pathlib import Path

# Ensure the project root is on sys.path so 'src' is importable
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Adversarial ML Evasion Lab — Full Pipeline Demo"
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Quick mode: 10k samples, fewer epochs, fewer epsilons"
    )
    args = parser.parse_args()

    # Quick-mode parameters
    if args.quick:
        max_samples = 10_000
        nn_epochs = 10
        epsilons = [0.05, 0.1, 0.2]
        print("  ℹ Running in QUICK mode (10k samples, 10 epochs, 3 epsilons)\n")
    else:
        max_samples = None
        nn_epochs = 50
        epsilons = [0.01, 0.05, 0.1, 0.15, 0.2, 0.3]

    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"
    results_dir = PROJECT_ROOT / "results"
    start = time.time()

    print("=" * 55)
    print("  Adversarial ML Evasion Lab")
    print("=" * 55)

    # -----------------------------------------------------------------------
    # Step 1: Download & Preprocess
    # -----------------------------------------------------------------------
    print("\n[Step 1/5] Loading and preprocessing data...")
    from data.download_dataset import download_dataset
    download_dataset(data_dir)

    from src.preprocess import preprocess
    data = preprocess(
        data_dir, models_dir,
        n_features=30,
        max_samples=max_samples,
    )
    n_benign = int((data["y_train"] == 0).sum() + (data["y_val"] == 0).sum() + (data["y_test"] == 0).sum())
    n_attack = int((data["y_train"] == 1).sum() + (data["y_val"] == 1).sum() + (data["y_test"] == 1).sum())
    total = n_benign + n_attack
    print(f"\n  → Loaded {total:,} samples ({n_benign:,} BENIGN, {n_attack:,} ATTACK)")
    print(f"  → Selected {data['X_train'].shape[1]} features, normalised, split into train/val/test")

    # -----------------------------------------------------------------------
    # Step 2: Train classifiers
    # -----------------------------------------------------------------------
    print("\n[Step 2/5] Training classifiers...")
    from src.train_classifier import train_models
    models = train_models(data_dir, models_dir, results_dir, nn_epochs=nn_epochs)

    # -----------------------------------------------------------------------
    # Step 3: FGSM attack
    # -----------------------------------------------------------------------
    print("\n[Step 3/5] Launching FGSM attack...")
    from src.attack import attack_pipeline
    attack_results = attack_pipeline(data_dir, models_dir, results_dir, epsilons=epsilons)

    # Find result for ε=0.1 (or nearest)
    eps_01 = next(
        (r for r in attack_results["results"] if abs(r["epsilon"] - 0.1) < 0.001),
        attack_results["results"][len(attack_results["results"]) // 2],
    )
    print(f"\n  → Evasion rate: {eps_01['evasion_rate']:.1%} of attack traffic now evades detection")
    print(f"  → Model accuracy dropped from baseline → {eps_01['accuracy']:.1%}")
    print(f"  → ⚠️  Adversarial examples generated successfully")

    # -----------------------------------------------------------------------
    # Step 4: Deploy defenses
    # -----------------------------------------------------------------------
    print("\n[Step 4/5] Deploying defenses...")
    from src.defend import defense_pipeline
    defense_results = defense_pipeline(
        data_dir, models_dir, results_dir,
        epsilon=0.1, nn_epochs=nn_epochs,
    )

    for d in defense_results[1:]:  # skip "No Defense"
        print(f"  → {d['name']:<25} Accuracy recovered to {d['acc_adv']:.1%}")

    # -----------------------------------------------------------------------
    # Step 5: Generate visualisations (already saved by attack + defense)
    # -----------------------------------------------------------------------
    print("\n[Step 5/5] Generating visualisations...")
    chart_files = [
        "evasion_rate_vs_epsilon.png",
        "accuracy_vs_epsilon.png",
        "defense_comparison.png",
        "confusion_matrix_rf.png",
        "confusion_matrix_nn.png",
    ]
    for f in chart_files:
        path = results_dir / f
        status = "✓" if path.exists() else "✗"
        print(f"  → {status} {path}")

    # Final evaluation summary
    print("\n[Bonus] Running unified evaluation...")
    from src.evaluate import full_evaluation
    full_evaluation(data_dir, models_dir, results_dir)

    elapsed = time.time() - start
    print(f"\n{'=' * 55}")
    print(f"  ✅ Pipeline complete! ({elapsed:.1f}s)")
    print(f"  Check the results/ directory for charts.")
    print(f"{'=' * 55}")


if __name__ == "__main__":
    main()
