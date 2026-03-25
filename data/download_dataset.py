#!/usr/bin/env python3
"""
Download the CICIDS2017 dataset for the Adversarial ML Evasion Lab.

Attempts multiple sources in order:
  1. Direct CIC mirror (representative CSV subset)
  2. Kaggle mirror via kagglehub
  3. NSL-KDD fallback (smaller, always available)

If all automated methods fail, prints manual download instructions.

Usage:
    python data/download_dataset.py [--output data/]
"""

import argparse
import os
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Representative subset files (keeps download manageable, ~200-400 MB total)
CICIDS_SUBSET_FILES = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
]

# NSL-KDD fallback URLs (small, reliable)
NSL_KDD_URLS = {
    "KDDTrain+.csv": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.csv",
    "KDDTest+.csv": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.csv",
}

# NSL-KDD column names (the CSV files have no header)
NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty_level",
]


def _download_file(url: str, dest: Path, desc: str = "") -> bool:
    """Download a file with a progress bar. Returns True on success."""
    try:
        resp = requests.get(url, stream=True, timeout=30)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=desc or dest.name
        ) as bar:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                bar.update(len(chunk))
        return True
    except Exception as exc:
        print(f"  ✗ Download failed: {exc}")
        if dest.exists():
            dest.unlink()
        return False


# ---------------------------------------------------------------------------
# Strategy 1: Try direct CIC / GitHub mirrors for CICIDS2017 CSV subset
# ---------------------------------------------------------------------------

# Community mirrors that host individual CSV files
_CICIDS_MIRRORS = [
    # GitHub mirrors (commonly used in academic repos)
    "https://raw.githubusercontent.com/cneagoe/cicids2017/master/",
    # Fallback direct links
    "https://iscxdownloads.cs.unb.ca/iscxdownloads/CIC-IDS-2017/CSVs/",
]


def _try_cicids_direct(output_dir: Path) -> bool:
    """Try to download CICIDS2017 CSV subset from known mirrors."""
    print("\n[Strategy 1] Attempting CICIDS2017 download from mirrors...")
    for mirror in _CICIDS_MIRRORS:
        print(f"  Trying mirror: {mirror}")
        success = True
        for fname in CICIDS_SUBSET_FILES:
            url = mirror + fname
            dest = output_dir / fname
            if dest.exists():
                print(f"  ✓ {fname} already exists, skipping")
                continue
            if not _download_file(url, dest, desc=fname):
                success = False
                break
        if success and all((output_dir / f).exists() for f in CICIDS_SUBSET_FILES):
            print("  ✓ CICIDS2017 subset downloaded successfully!")
            return True
    return False


# ---------------------------------------------------------------------------
# Strategy 2: Try kagglehub (if installed)
# ---------------------------------------------------------------------------

def _try_kaggle(output_dir: Path) -> bool:
    """Try downloading CICIDS2017 from Kaggle via kagglehub."""
    print("\n[Strategy 2] Attempting Kaggle download...")
    try:
        import kagglehub  # noqa: F811
        path = kagglehub.dataset_download("cicdataset/cicids2017")
        print(f"  ✓ Downloaded to: {path}")
        # Copy relevant CSVs to our output dir
        import shutil
        kaggle_path = Path(path)
        copied = 0
        for csv_file in kaggle_path.rglob("*.csv"):
            dest = output_dir / csv_file.name
            if not dest.exists():
                shutil.copy2(csv_file, dest)
                copied += 1
        if copied > 0:
            print(f"  ✓ Copied {copied} CSV files to {output_dir}")
            return True
        else:
            print("  ✗ No CSV files found in Kaggle download")
            return False
    except ImportError:
        print("  ✗ kagglehub not installed (pip install kagglehub)")
        return False
    except Exception as exc:
        print(f"  ✗ Kaggle download failed: {exc}")
        return False


# ---------------------------------------------------------------------------
# Strategy 3: NSL-KDD fallback (small, always available)
# ---------------------------------------------------------------------------

def _try_nsl_kdd(output_dir: Path) -> bool:
    """Download the NSL-KDD dataset as a fallback."""
    print("\n[Strategy 3 — Fallback] Downloading NSL-KDD dataset...")
    import pandas as pd

    success = True
    for fname, url in NSL_KDD_URLS.items():
        dest = output_dir / fname
        if dest.exists():
            print(f"  ✓ {fname} already exists, skipping")
            continue
        if not _download_file(url, dest, desc=fname):
            success = False
            break

    if not success:
        return False

    # Add column headers and re-save so downstream code can read them
    for fname in NSL_KDD_URLS:
        fpath = output_dir / fname
        try:
            df = pd.read_csv(fpath, header=None, names=NSL_KDD_COLUMNS)
            df.to_csv(fpath, index=False)
            print(f"  ✓ Added headers to {fname}")
        except Exception as exc:
            print(f"  ⚠ Could not add headers to {fname}: {exc}")

    print("  ✓ NSL-KDD dataset downloaded successfully!")
    print("  ℹ NSL-KDD is smaller than CICIDS2017 but widely cited for IDS research.")
    return True


# ---------------------------------------------------------------------------
# Print manual instructions
# ---------------------------------------------------------------------------

def _print_manual_instructions() -> None:
    """Print manual download instructions when all automated methods fail."""
    print("\n" + "=" * 60)
    print("AUTO-DOWNLOAD FAILED — Manual Download Instructions")
    print("=" * 60)
    print("""
Option A: CICIDS2017 (recommended)
  1. Visit: https://www.unb.ca/cic/datasets/ids-2017.html
  2. Download 'MachineLearningCSV.zip' (~300 MB)
  3. Extract CSV files to the data/ directory

Option B: Kaggle
  1. pip install kagglehub
  2. Re-run this script

Option C: NSL-KDD (smaller alternative)
  1. Visit: https://www.unb.ca/cic/datasets/nsl.html
  2. Download KDDTrain+.csv and KDDTest+.csv
  3. Place them in the data/ directory
""")


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def print_dataset_stats(data_dir: Path) -> None:
    """Print basic statistics about downloaded CSV files."""
    import pandas as pd

    csv_files = list(data_dir.glob("*.csv"))
    if not csv_files:
        print("\n  ⚠ No CSV files found in", data_dir)
        return

    print(f"\n{'=' * 50}")
    print("Dataset Statistics")
    print(f"{'=' * 50}")
    total_rows = 0
    for csv_file in sorted(csv_files):
        try:
            df = pd.read_csv(csv_file, nrows=0)  # just headers
            row_count = sum(1 for _ in open(csv_file, encoding="utf-8", errors="ignore")) - 1
            total_rows += row_count
            print(f"  {csv_file.name}: {row_count:,} rows, {len(df.columns)} columns")
        except Exception as exc:
            print(f"  {csv_file.name}: could not read ({exc})")
    print(f"  Total: {total_rows:,} rows across {len(csv_files)} file(s)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def download_dataset(output_dir: Path) -> bool:
    """
    Attempt to download a network traffic dataset.

    Tries CICIDS2017 first (from mirrors, then Kaggle), falls back to NSL-KDD.
    Returns True if any dataset was successfully downloaded.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check if data already exists
    existing_csvs = list(output_dir.glob("*.csv"))
    if existing_csvs:
        print(f"✓ Found {len(existing_csvs)} existing CSV file(s) in {output_dir}")
        print_dataset_stats(output_dir)
        return True

    # Try each strategy in order
    if _try_cicids_direct(output_dir):
        print_dataset_stats(output_dir)
        return True

    if _try_kaggle(output_dir):
        print_dataset_stats(output_dir)
        return True

    if _try_nsl_kdd(output_dir):
        print_dataset_stats(output_dir)
        return True

    # All strategies failed
    _print_manual_instructions()
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download CICIDS2017 (or fallback) dataset"
    )
    parser.add_argument(
        "--output", type=str, default="data/",
        help="Directory to save downloaded files (default: data/)"
    )
    args = parser.parse_args()

    # Resolve relative to project root
    project_root = Path(__file__).resolve().parent.parent
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_root / output_path

    print("=== CICIDS2017 Dataset Downloader ===")
    success = download_dataset(output_path)
    sys.exit(0 if success else 1)
