"""Metric-contract tests for the saved price and suspicious-listing models."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, recall_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from train_price import FEATURES as PRICE_FEATURES  # noqa: E402
from train_price import RANDOM_STATE as PRICE_RANDOM_STATE  # noqa: E402
from train_price import remove_price_outliers  # noqa: E402


SUSPICIOUS_RANDOM_STATE = 42


def test_price_model_mae_beats_training_mean_baseline_and_r2_is_bounded() -> None:
    """Evaluate the saved price model on the documented held-out split."""
    data = pd.read_csv(ROOT / "data" / "listings.csv", encoding="utf-8-sig")
    data = data.drop(columns=["similar_avg_price"])
    train, holdout = train_test_split(
        data, test_size=0.2, random_state=PRICE_RANDOM_STATE
    )
    _, test = train_test_split(
        holdout, test_size=0.5, random_state=PRICE_RANDOM_STATE
    )
    q1 = train["price"].quantile(0.25)
    q3 = train["price"].quantile(0.75)
    bounds = (q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
    train = remove_price_outliers(train, *bounds)
    test = remove_price_outliers(test, *bounds)

    with (ROOT / "models" / "price_model.pkl").open("rb") as model_file:
        model = pickle.load(model_file)
    predictions = model.predict(test[PRICE_FEATURES])
    baseline = [train["price"].mean()] * len(test)
    model_mae = mean_absolute_error(test["price"], predictions)
    baseline_mae = mean_absolute_error(test["price"], baseline)
    model_r2 = r2_score(test["price"], predictions)

    assert model_mae < baseline_mae, (
        f"Price model MAE {model_mae:,.2f} is not smaller than the training-mean "
        f"baseline MAE {baseline_mae:,.2f}."
    )
    assert model_r2 <= 0.99, (
        f"Price model R² {model_r2:.6f} exceeds 0.99; check for target leakage or "
        "an invalid evaluation split."
    )


def test_suspicious_model_recall_is_at_least_half() -> None:
    """Evaluate suspicious recall at the configured operational threshold."""
    data = pd.read_csv(
        ROOT / "data" / "listings_reported.csv", encoding="utf-8-sig"
    )
    features = data.drop(columns=["listing_id", "title", "is_suspicious"])
    labels = data["is_suspicious"].astype(int)
    _, test_features, _, test_labels = train_test_split(
        features,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=SUSPICIOUS_RANDOM_STATE,
    )
    with (ROOT / "models" / "suspicious_model.pkl").open("rb") as model_file:
        model = pickle.load(model_file)
    probabilities = model.predict_proba(test_features)[:, 1]
    predictions = (probabilities >= 0.4).astype(int)
    recall = recall_score(test_labels, predictions, zero_division=0)

    assert recall >= 0.5, (
        f"Suspicious-listing recall at threshold 0.4 is {recall:.4f}, below the "
        "required minimum of 0.5000. Check the model, split, or threshold."
    )
