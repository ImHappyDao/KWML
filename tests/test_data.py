"""Data and feature-contract tests for the trained listing models."""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

# Baselines are recorded from the repository data so accidental source changes
# fail loudly instead of being hidden by a test that hashes the current file.
EXPECTED_CSV_SHA256 = {
    "listings.csv": "1f48e027c4d09c76e3dca7ecffcf9dd7b1488da35e4719c3288b3d9031387b04",
    "listings_reported.csv": "a47669bc690776ce303ce85ef71d161cd9edc0a2ec9b28818c4e6009cdd42aca",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model_features(model_name: str) -> set[str]:
    model_path = MODELS_DIR / model_name
    with model_path.open("rb") as model_file:
        model = pickle.load(model_file)
    return set(model.feature_names_in_)


def test_similar_avg_price_is_excluded_from_model_features() -> None:
    """The price and suspicious models must not consume the leakage-prone column."""
    for model_name in ("price_model.pkl", "suspicious_model.pkl"):
        features = _model_features(model_name)
        assert "similar_avg_price" not in features, (
            f"{model_name} includes similar_avg_price; remove this leakage-prone "
            "feature from the training inputs."
        )


def test_source_csv_files_are_unchanged() -> None:
    """The original training CSV bytes must remain identical to the baseline."""
    for file_name, expected_hash in EXPECTED_CSV_SHA256.items():
        path = DATA_DIR / file_name
        actual_hash = _sha256(path)
        assert actual_hash == expected_hash, (
            f"{file_name} was modified: expected SHA-256 {expected_hash}, "
            f"found {actual_hash}. Restore the original CSV instead of editing it."
        )


def test_expected_source_csv_columns_exist() -> None:
    """The source files must retain the columns used by the documented pipeline."""
    price_columns = set(pd.read_csv(DATA_DIR / "listings.csv", nrows=0).columns)
    suspicious_columns = set(
        pd.read_csv(DATA_DIR / "listings_reported.csv", nrows=0).columns
    )
    assert "similar_avg_price" in price_columns, (
        "listings.csv is missing similar_avg_price; verify the source dataset "
        "before evaluating the price leakage rule."
    )
    assert "is_suspicious" in suspicious_columns, (
        "listings_reported.csv is missing is_suspicious; verify the source dataset "
        "before evaluating suspicious-listing metrics."
    )
