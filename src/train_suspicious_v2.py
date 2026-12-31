"""Train and compare a suspicious-listing model with a price ratio feature."""

from __future__ import annotations

from pathlib import Path
import pickle

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from train_price import FEATURES as PRICE_MODEL_FEATURES
from train_suspicious import (
    BASE_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    PRICE_FEATURES,
    RANDOM_STATE,
    TARGET,
    build_model,
)


THRESHOLD = 0.2
PRICE_RATIO_FEATURE = "price_ratio"


def add_price_ratio(data: pd.DataFrame, price_model) -> pd.DataFrame:
    """Add sale-price divided by the price-model recommendation."""
    recommended_prices = price_model.predict(data[PRICE_MODEL_FEATURES])
    if (recommended_prices <= 0).any():
        raise ValueError("가격 모델이 0 이하의 추천 가격을 반환했습니다.")
    enriched = data.copy()
    enriched[PRICE_RATIO_FEATURE] = enriched["price"] / recommended_prices
    return enriched


def count_threshold_results(
    labels: pd.Series,
    probabilities,
) -> tuple[int, int, float]:
    """Return found suspicious count, false warning count, and AUC."""
    predictions = probabilities >= THRESHOLD
    found_suspicious = int(((labels == 1) & predictions).sum())
    false_warnings = int(((labels == 0) & predictions).sum())
    auc = float(roc_auc_score(labels, probabilities))
    return found_suspicious, false_warnings, auc


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    reported_path = project_root / "data" / "listings_reported.csv"
    price_model_path = project_root / "models" / "price_model.pkl"
    existing_model_path = project_root / "models" / "suspicious_model.pkl"
    new_model_path = project_root / "models" / "suspicious_model_v2.pkl"

    with price_model_path.open("rb") as model_file:
        price_model = pickle.load(model_file)
    with existing_model_path.open("rb") as model_file:
        existing_model = pickle.load(model_file)
    reported = pd.read_csv(reported_path, encoding="utf-8-sig")
    if not reported[TARGET].isin([0, 1]).all():
        raise ValueError(f"{TARGET} must contain only 0 and 1.")

    enriched = add_price_ratio(reported, price_model)
    excluded_columns = {"listing_id", "title", TARGET}
    base_features = enriched.drop(columns=list(excluded_columns))
    v2_features = base_features.copy()
    v2_features[PRICE_RATIO_FEATURE] = enriched[PRICE_RATIO_FEATURE]
    labels = enriched[TARGET].astype(int)
    train_base, test_base, train_labels, test_labels = train_test_split(
        base_features,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=RANDOM_STATE,
    )
    train_v2, test_v2, _, _ = train_test_split(
        v2_features,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=RANDOM_STATE,
    )

    existing_probabilities = existing_model.predict_proba(test_base)[:, 1]
    v2_numeric_features = BASE_NUMERIC_FEATURES + PRICE_FEATURES + [
        PRICE_RATIO_FEATURE
    ]
    v2_model = build_model(v2_numeric_features)
    v2_model.fit(train_v2, train_labels)
    v2_probabilities = v2_model.predict_proba(test_v2)[:, 1]

    new_model_path.parent.mkdir(parents=True, exist_ok=True)
    with new_model_path.open("wb") as model_file:
        pickle.dump(v2_model, model_file)

    existing_results = count_threshold_results(test_labels, existing_probabilities)
    v2_results = count_threshold_results(test_labels, v2_probabilities)
    print("model,found_suspicious,false_warnings,auc")
    print(f"existing,{existing_results[0]},{existing_results[1]},{existing_results[2]:.6f}")
    print(f"v2,{v2_results[0]},{v2_results[1]},{v2_results[2]:.6f}")


if __name__ == "__main__":
    main()
