#!/usr/bin/env python3
"""
Data preprocessing for the Adversarial ML Evasion Lab.

Loads raw CICIDS2017 (or NSL-KDD) CSV files, cleans them, performs feature
selection, normalises, and splits into train/val/test sets stored as .npz.

Usage:
    python src/preprocess.py [--data data/] [--output data/processed.csv]
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_nsl_kdd(df: pd.DataFrame) -> bool:
    """Detect whether the dataframe looks like NSL-KDD (has 'protocol_type')."""
    return "protocol_type" in df.columns or "service" in df.columns


def _prepare_nsl_kdd(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert NSL-KDD to a format compatible with the rest of the pipeline.

    NSL-KDD uses named attack labels; we map them to binary and also keep the
    original label.  Categorical columns are one-hot encoded.
    """
    print("  ℹ Detected NSL-KDD format — applying special preprocessing")

    # Strip whitespace from label column
    if "label" in df.columns:
        df["label"] = df["label"].astype(str).str.strip()

    # Keep original attack type
    df["attack_type"] = df["label"].copy()

    # Map to BENIGN / ATTACK string labels (matching CICIDS2017 format so
    # that create_binary_labels() can process them correctly downstream)
    df["Label"] = df["label"].apply(lambda x: "BENIGN" if x.lower() == "normal" else "ATTACK")

    # Drop original label and difficulty_level
    df.drop(columns=["label", "difficulty_level"], errors="ignore", inplace=True)

    # One-hot encode categorical columns (exclude attack_type and Label)
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    cat_cols = [c for c in cat_cols if c not in ("attack_type", "Label")]
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
        print(f"  → One-hot encoded {len(cat_cols)} categorical columns")

    return df


# ---------------------------------------------------------------------------
# Core preprocessing
# ---------------------------------------------------------------------------

def load_and_clean(data_dir: Path) -> pd.DataFrame:
    """Load CSV files, concatenate, and clean."""
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        print(f"ERROR: No CSV files found in {data_dir}")
        sys.exit(1)

    print(f"  Loading {len(csv_files)} CSV file(s)...")
    dfs = []
    for f in tqdm(csv_files, desc="  Reading CSVs"):
        try:
            df = pd.read_csv(f, low_memory=False)
            dfs.append(df)
        except Exception as exc:
            print(f"  ⚠ Skipping {f.name}: {exc}")
    df = pd.concat(dfs, ignore_index=True)

    # Strip whitespace from column names (CICIDS2017 has trailing spaces)
    df.columns = df.columns.str.strip()

    # Handle NSL-KDD format
    if _is_nsl_kdd(df):
        df = _prepare_nsl_kdd(df)

    # Replace infinity with NaN, then drop NaN rows
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    before = len(df)
    df.dropna(inplace=True)
    after = len(df)
    if before != after:
        print(f"  → Dropped {before - after:,} rows with NaN/Inf values")

    # Remove duplicates
    before = len(df)
    df.drop_duplicates(inplace=True)
    after = len(df)
    if before != after:
        print(f"  → Dropped {before - after:,} duplicate rows")

    print(f"  → Clean dataset: {len(df):,} rows, {len(df.columns)} columns")
    return df


def create_binary_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Map labels to binary: 0 = BENIGN, 1 = ATTACK."""
    # Identify the label column (CICIDS2017 uses ' Label' or 'Label')
    label_col = None
    for candidate in ["Label", " Label"]:
        if candidate in df.columns:
            label_col = candidate
            break
    if label_col is None:
        print("ERROR: Could not find label column. Available columns:", list(df.columns[:10]))
        sys.exit(1)

    df[label_col] = df[label_col].astype(str).str.strip()

    # Keep original labels for analysis
    if "attack_type" not in df.columns:
        df["attack_type"] = df[label_col].copy()

    # Binary mapping
    df["label"] = (df[label_col] != "BENIGN").astype(int)
    if label_col != "label":
        df.drop(columns=[label_col], inplace=True)

    # Print class distribution
    counts = df["label"].value_counts()
    print(f"  → Class distribution:")
    print(f"      BENIGN (0): {counts.get(0, 0):,}")
    print(f"      ATTACK (1): {counts.get(1, 0):,}")
    return df


def select_features(
    X: pd.DataFrame, y: pd.Series, n_features: int = 30
) -> tuple[pd.DataFrame, list[str]]:
    """
    Feature selection pipeline:
      1. Drop non-numeric columns
      2. Drop zero-variance features
      3. Drop highly correlated features (>0.95)
      4. Select top-N via mutual information
    """
    # 1. Keep only numeric columns
    X = X.select_dtypes(include=[np.number]).copy()
    print(f"  → {X.shape[1]} numeric features after dropping non-numeric")

    # 2. Drop zero-variance
    variances = X.var()
    zero_var = variances[variances == 0].index.tolist()
    if zero_var:
        X.drop(columns=zero_var, inplace=True)
        print(f"  → Dropped {len(zero_var)} zero-variance features")

    # 3. Drop highly correlated (>0.95)
    print("  → Computing correlation matrix...")
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > 0.95)]
    if to_drop:
        X.drop(columns=to_drop, inplace=True)
        print(f"  → Dropped {len(to_drop)} highly correlated features (>0.95)")

    # 4. Mutual information — top N features
    n_features = min(n_features, X.shape[1])
    print(f"  → Computing mutual information for {X.shape[1]} features...")
    # Use a subsample for speed if dataset is large
    if len(X) > 50_000:
        idx = np.random.RandomState(42).choice(len(X), 50_000, replace=False)
        mi = mutual_info_classif(X.iloc[idx], y.iloc[idx], random_state=42, n_jobs=-1)
    else:
        mi = mutual_info_classif(X, y, random_state=42, n_jobs=-1)

    mi_series = pd.Series(mi, index=X.columns).sort_values(ascending=False)
    selected = mi_series.head(n_features).index.tolist()
    X = X[selected]

    print(f"  → Selected top {n_features} features:")
    for i, feat in enumerate(selected, 1):
        print(f"      {i:2d}. {feat} (MI={mi_series[feat]:.4f})")

    return X, selected


def preprocess(
    data_dir: Path,
    models_dir: Path,
    n_features: int = 30,
    max_samples: int | None = None,
) -> dict:
    """
    Full preprocessing pipeline. Returns dict with train/val/test arrays.

    Parameters
    ----------
    data_dir : Path
        Directory containing raw CSV files.
    models_dir : Path
        Directory to save the fitted scaler.
    n_features : int
        Number of features to select via mutual information.
    max_samples : int or None
        If set, subsample to this many rows (stratified) for quick mode.
    """
    # 1. Load & clean
    print("\n[1/6] Loading and cleaning data...")
    df = load_and_clean(data_dir)

    # 2. Binary labels
    print("\n[2/6] Creating binary labels...")
    df = create_binary_labels(df)

    # Optional subsample
    if max_samples and len(df) > max_samples:
        print(f"\n  ℹ Subsampling to {max_samples:,} rows (stratified)...")
        df, _ = train_test_split(
            df, train_size=max_samples, stratify=df["label"], random_state=42
        )
        df = df.reset_index(drop=True)

    # Separate features and labels
    drop_cols = ["label", "attack_type"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df["label"]

    # 3. Feature selection
    print("\n[3/6] Feature selection...")
    X, selected_features = select_features(X, y, n_features=n_features)

    # 4. Normalise
    print("\n[4/6] Normalising features (StandardScaler)...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    models_dir.mkdir(parents=True, exist_ok=True)
    scaler_path = models_dir / "scaler.pkl"
    joblib.dump(scaler, scaler_path)
    print(f"  → Saved scaler to {scaler_path}")

    # 5. Split: 70 / 15 / 15 (stratified)
    print("\n[5/6] Splitting data (70/15/15, stratified)...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_scaled, y.values, test_size=0.30, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    # 6. Save
    print("\n[6/6] Saving processed datasets...")
    data_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        data_dir / "train.npz", X=X_train, y=y_train,
    )
    np.savez(
        data_dir / "val.npz", X=X_val, y=y_val,
    )
    np.savez(
        data_dir / "test.npz", X=X_test, y=y_test,
    )

    # Also save feature names for later reference
    np.save(data_dir / "feature_names.npy", np.array(selected_features))

    # Also save training set min/max for defense (feature squeezing)
    np.savez(
        data_dir / "train_stats.npz",
        min=X_train.min(axis=0),
        max=X_train.max(axis=0),
    )

    # Summary
    print(f"\n{'=' * 50}")
    print("Preprocessing Summary")
    print(f"{'=' * 50}")
    print(f"  Total samples : {len(y):,}")
    print(f"  Features       : {X_scaled.shape[1]}")
    print(f"  Train          : {X_train.shape[0]:,}  (BENIGN={np.sum(y_train==0):,}, ATTACK={np.sum(y_train==1):,})")
    print(f"  Validation     : {X_val.shape[0]:,}  (BENIGN={np.sum(y_val==0):,}, ATTACK={np.sum(y_val==1):,})")
    print(f"  Test           : {X_test.shape[0]:,}  (BENIGN={np.sum(y_test==0):,}, ATTACK={np.sum(y_test==1):,})")

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "feature_names": selected_features,
        "scaler": scaler,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess network traffic data")
    parser.add_argument("--data", type=str, default="data/", help="Raw data directory")
    parser.add_argument("--models", type=str, default="models/", help="Models output directory")
    parser.add_argument(
        "--features", type=int, default=30, help="Number of features to select"
    )
    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="Max samples to use (for quick testing)"
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = project_root / data_path
    models_path = Path(args.models)
    if not models_path.is_absolute():
        models_path = project_root / models_path

    print("=== Data Preprocessing ===")
    preprocess(data_path, models_path, n_features=args.features, max_samples=args.max_samples)
    print("\n✅ Preprocessing complete!")
