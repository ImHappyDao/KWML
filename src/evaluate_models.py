"""Evaluate the saved price and suspicious-listing models."""

from pathlib import Path
import json
import pickle
from math import sqrt

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from train_price import (
    FEATURES as PRICE_FEATURES,
    RANDOM_STATE as PRICE_RANDOM_STATE,
    TARGET as PRICE_TARGET,
    remove_price_outliers,
)
from train_suspicious import (
    BASE_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    PRICE_FEATURES as SUSPICIOUS_PRICE_FEATURES,
    RANDOM_STATE as SUSPICIOUS_RANDOM_STATE,
    TARGET as SUSPICIOUS_TARGET,
)


def evaluate_price(project_root: Path) -> dict:
    data = pd.read_csv(project_root / "data" / "listings.csv", encoding="utf-8-sig")
    data = data.drop(columns=["similar_avg_price"])
    train, holdout = train_test_split(
        data, test_size=0.2, random_state=PRICE_RANDOM_STATE
    )
    _, test = train_test_split(
        holdout, test_size=0.5, random_state=PRICE_RANDOM_STATE
    )

    q1 = train[PRICE_TARGET].quantile(0.25)
    q3 = train[PRICE_TARGET].quantile(0.75)
    iqr = q3 - q1
    bounds = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    train = remove_price_outliers(train, *bounds)
    test = remove_price_outliers(test, *bounds)

    with (project_root / "models" / "price_model.pkl").open("rb") as model_file:
        model = pickle.load(model_file)
    predictions = model.predict(test[PRICE_FEATURES])
    actual = test[PRICE_TARGET]
    category_errors = (
        test[["category", PRICE_TARGET]]
        .assign(absolute_error=(actual - predictions).abs())
        .groupby("category")["absolute_error"]
        .mean()
    )
    return {
        "dataset_rows": int(len(data)),
        "test_rows": int(len(test)),
        "metrics": {
            "MAE": float(mean_absolute_error(actual, predictions)),
            "RMSE": float(sqrt(mean_squared_error(actual, predictions))),
            "R2": float(r2_score(actual, predictions)),
        },
        "category_mae": {
            str(category): float(value) for category, value in category_errors.items()
        },
    }


def evaluate_suspicious(project_root: Path) -> dict:
    data = pd.read_csv(
        project_root / "data" / "listings_reported.csv", encoding="utf-8-sig"
    )
    features = data.drop(columns=["listing_id", "title", SUSPICIOUS_TARGET])
    labels = data[SUSPICIOUS_TARGET].astype(int)
    _, test_features, _, test_labels = train_test_split(
        features,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=SUSPICIOUS_RANDOM_STATE,
    )
    with (project_root / "models" / "suspicious_model.pkl").open("rb") as model_file:
        model = pickle.load(model_file)
    probabilities = model.predict_proba(test_features)[:, 1]
    threshold = 0.4
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(test_labels, predictions, labels=[0, 1]).ravel()
    return {
        "dataset_rows": int(len(data)),
        "test_rows": int(len(test_labels)),
        "positive_rows": int(labels.sum()),
        "threshold": threshold,
        "metrics": {
            "accuracy": float(accuracy_score(test_labels, predictions)),
            "precision": float(precision_score(test_labels, predictions, zero_division=0)),
            "recall": float(recall_score(test_labels, predictions, zero_division=0)),
            "f1": float(f1_score(test_labels, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(test_labels, probabilities)),
        },
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "features": BASE_NUMERIC_FEATURES + SUSPICIOUS_PRICE_FEATURES + CATEGORICAL_FEATURES,
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    report = {"price": evaluate_price(project_root), "suspicious": evaluate_suspicious(project_root)}
    output_path = project_root / "models" / "metrics.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"평가 결과 저장: {output_path}")


if __name__ == "__main__":
    main()
