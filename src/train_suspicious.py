"""Train and evaluate random-forest suspicious-listing classifiers."""

from pathlib import Path
import pickle

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


RANDOM_STATE = 42
TARGET = "is_suspicious"
CATEGORICAL_FEATURES = ["category", "model", "condition", "region"]
BASE_NUMERIC_FEATURES = [
    "months_used",
    "has_box",
    "has_receipt",
    "seller_rating",
    "photo_count",
    "desc_len",
]
PRICE_FEATURES = ["price", "original_price"]
COMPARISON_FEATURES = [
    "price",
    "original_price",
    "photo_count",
    "desc_len",
    "seller_rating",
]
THRESHOLDS = [0.5, 0.4, 0.3, 0.2, 0.1]


def build_model(
    numeric_features: list[str],
    class_weight: str | None = None,
) -> Pipeline:
    """Create a preprocessing and random-forest classification pipeline."""
    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                SimpleImputer(strategy="median"),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=RANDOM_STATE,
                    class_weight=class_weight,
                ),
            ),
        ]
    )


def print_evaluation(
    model_name: str,
    actual: pd.Series,
    predicted: pd.Series,
) -> dict[str, int | float]:
    """Print accuracy, a labeled confusion matrix, and suspicious detections."""
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    true_normal, false_suspicious, missed_suspicious, found_suspicious = (
        matrix.ravel()
    )
    actual_suspicious = int((actual == 1).sum())

    accuracy = accuracy_score(actual, predicted)
    precision = precision_score(actual, predicted, zero_division=0)
    recall = recall_score(actual, predicted, zero_division=0)
    f1 = f1_score(actual, predicted, zero_division=0)
    direct_precision = (
        found_suspicious / (found_suspicious + false_suspicious)
        if found_suspicious + false_suspicious
        else 0.0
    )
    direct_recall = (
        found_suspicious / (found_suspicious + missed_suspicious)
        if found_suspicious + missed_suspicious
        else 0.0
    )
    direct_f1 = (
        2 * direct_precision * direct_recall / (direct_precision + direct_recall)
        if direct_precision + direct_recall
        else 0.0
    )
    print(f"\n{model_name} 시험용 정확도: {accuracy:.4f} ({accuracy:.2%})")
    print(
        f"정밀도: {precision:.4f}, 재현율: {recall:.4f}, F1: {f1:.4f} "
        "(의심 매물=1 기준)"
    )
    print(
        f"정밀도 {precision:.4f} = 의심으로 예측한 {found_suspicious + false_suspicious}건 중 "
        f"실제 의심 {found_suspicious}건을 찾음"
    )
    print(
        f"재현율 {recall:.4f} = 실제 의심 {found_suspicious + missed_suspicious}건 중 "
        f"{found_suspicious}건을 찾음"
    )
    print(
        f"F1 {f1:.4f} = 정밀도와 재현율을 함께 본 균형 점수 "
        f"(TP={found_suspicious}, FP={false_suspicious}, FN={missed_suspicious})"
    )
    metrics_match = (
        abs(precision - direct_precision) < 1e-12
        and abs(recall - direct_recall) < 1e-12
        and abs(f1 - direct_f1) < 1e-12
    )
    print(
        "혼동 행렬 숫자로 직접 계산한 값과 일치: "
        f"{'예' if metrics_match else '아니오'}"
    )
    print("혼동 행렬 (행=실제, 열=예측; 0=정상, 1=의심)")
    print("                 예측 정상(0)  예측 의심(1)")
    print(f"실제 정상(0)       {true_normal:>8}  {false_suspicious:>10}")
    print(f"실제 의심(1)       {missed_suspicious:>8}  {found_suspicious:>10}")
    print(f"TN: 정상 매물을 정상으로 분류한 수 = {true_normal}")
    print(f"FP: 정상 매물을 의심으로 잘못 분류한 수 = {false_suspicious}")
    print(f"FN: 의심 매물을 정상으로 놓친 수 = {missed_suspicious}")
    print(f"TP: 의심 매물을 의심으로 찾아낸 수 = {found_suspicious}")
    print(f"실제 의심 매물 중 찾은 수: {found_suspicious}/{actual_suspicious}건")
    return {
        "모델": model_name,
        "정확도": accuracy,
        "정밀도": precision,
        "재현율": recall,
        "F1": f1,
        "TN": int(true_normal),
        "FP": int(false_suspicious),
        "FN": int(missed_suspicious),
        "TP": int(found_suspicious),
    }


def print_group_means(
    test_features: pd.DataFrame,
    actual: pd.Series,
    predicted: pd.Series,
) -> None:
    """Compare requested feature means for false negatives, true positives, and normals."""
    groups = {
        "놓친 의심 매물 (FN)": actual.eq(1) & predicted.eq(0),
        "찾아낸 의심 매물 (TP)": actual.eq(1) & predicted.eq(1),
        "정상 매물 (실제 0)": actual.eq(0),
    }
    mean_rows = {}

    for group_name, mask in groups.items():
        group_features = test_features.loc[mask, COMPARISON_FEATURES]
        print(f"{group_name} 수: {len(group_features)}건")
        mean_rows[group_name] = group_features.mean()

    means = pd.DataFrame(mean_rows).T
    print("그룹별 평균")
    print(means.to_string(float_format=lambda value: f"{value:,.2f}"))


def get_feature_importances(
    model: Pipeline,
    numeric_features: list[str],
) -> pd.Series:
    """Aggregate one-hot encoded importances by their original input columns."""
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    encoded_importances = pd.Series(
        classifier.feature_importances_,
        index=preprocessor.get_feature_names_out(),
    )
    grouped_importances = {}

    for feature in numeric_features:
        encoded_name = f"numeric__{feature}"
        grouped_importances[feature] = float(encoded_importances[encoded_name])

    for feature in CATEGORICAL_FEATURES:
        prefix = f"categorical__{feature}_"
        grouped_importances[feature] = float(
            encoded_importances[
                encoded_importances.index.str.startswith(prefix)
            ].sum()
        )

    return pd.Series(grouped_importances).sort_values(ascending=False)


def print_threshold_table(
    actual: pd.Series,
    suspicious_probabilities: pd.Series,
) -> None:
    """Print metrics for several thresholds on one trained model's probabilities."""
    rows = []
    for threshold in THRESHOLDS:
        predicted = (suspicious_probabilities >= threshold).astype(int)
        matrix = confusion_matrix(actual, predicted, labels=[0, 1])
        _, false_positive, _, true_positive = matrix.ravel()
        rows.append(
            {
                "임계값": threshold,
                "정밀도": precision_score(actual, predicted, zero_division=0),
                "재현율": recall_score(actual, predicted, zero_division=0),
                "F1": f1_score(actual, predicted, zero_division=0),
                "찾아낸 의심 매물 수": int(true_positive),
                "잘못 경고한 정상 매물 수": int(false_positive),
            }
        )

    table = pd.DataFrame(rows).set_index("임계값")
    print("\n기존 랜덤 포레스트 모델: 임계값별 평가")
    print(table.to_string(float_format=lambda value: f"{value:.4f}"))


def save_roc_curve(
    actual: pd.Series,
    existing_probabilities: pd.Series,
    balanced_probabilities: pd.Series,
    output_path: Path,
) -> None:
    """Save one ROC plot for existing and class-weighted models."""
    existing_fpr, existing_tpr, _ = roc_curve(actual, existing_probabilities)
    balanced_fpr, balanced_tpr, _ = roc_curve(actual, balanced_probabilities)
    existing_auc = roc_auc_score(actual, existing_probabilities)
    balanced_auc = roc_auc_score(actual, balanced_probabilities)

    plt.figure(figsize=(8, 6))
    plt.plot(
        existing_fpr,
        existing_tpr,
        label=f"Existing model (AUC = {existing_auc:.4f})",
    )
    plt.plot(
        balanced_fpr,
        balanced_tpr,
        label=f"Balanced model (AUC = {balanced_auc:.4f})",
    )
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Random guess")

    for threshold, marker, color in ((0.5, "o", "tab:orange"), (0.3, "s", "tab:red")):
        threshold_predictions = (existing_probabilities >= threshold).astype(int)
        threshold_matrix = confusion_matrix(
            actual,
            threshold_predictions,
            labels=[0, 1],
        )
        true_normal, false_suspicious, missed_suspicious, found_suspicious = (
            threshold_matrix.ravel()
        )
        false_positive_rate = false_suspicious / (
            false_suspicious + true_normal
        )
        true_positive_rate = found_suspicious / (
            found_suspicious + missed_suspicious
        )
        plt.scatter(
            false_positive_rate,
            true_positive_rate,
            marker=marker,
            color=color,
            s=70,
            label=f"Existing threshold = {threshold:.1f}",
            zorder=3,
        )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve for Suspicious Listing Detection")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "listings_reported.csv"
    data = pd.read_csv(data_path, encoding="utf-8-sig")

    if TARGET not in data.columns:
        raise ValueError(f"Target column not found: {TARGET}")
    if not data[TARGET].isin([0, 1]).all():
        raise ValueError(f"{TARGET} must contain only 0 and 1.")

    excluded_features = {"listing_id", "title", TARGET}
    features = data.drop(columns=list(excluded_features))
    labels = data[TARGET].astype(int)
    train_features, test_features, train_labels, test_labels = train_test_split(
        features,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=RANDOM_STATE,
    )

    baseline_predictions = pd.Series(0, index=test_labels.index)
    baseline_accuracy = accuracy_score(test_labels, baseline_predictions)
    print(
        "All-normal baseline accuracy: "
        f"{baseline_accuracy:.4f} ({baseline_accuracy:.2%})"
    )
    print_evaluation(
        "모든 매물을 정상으로 예측한 기준선",
        test_labels,
        baseline_predictions,
    )

    comparison_results: list[dict[str, int | float]] = []
    existing_probabilities: pd.Series | None = None
    balanced_probabilities: pd.Series | None = None
    for include_prices in (True, False):
        numeric_features = BASE_NUMERIC_FEATURES.copy()
        model_name = "Random forest with prices"
        if include_prices:
            numeric_features.extend(PRICE_FEATURES)
        else:
            model_name = "Random forest without prices"

        for class_weight, weight_name in (
            (None, "기존 모델"),
            ("balanced", "balanced 모델"),
        ):
            model = build_model(numeric_features, class_weight=class_weight)
            model.fit(train_features, train_labels)
            predictions = model.predict(test_features)
            prediction_series = pd.Series(predictions, index=test_labels.index)
            evaluation = print_evaluation(
                f"{model_name} ({weight_name})",
                test_labels,
                prediction_series,
            )
            comparison_results.append(evaluation)
            print_group_means(test_features, test_labels, prediction_series)

            print("특성 중요도 (원본 컬럼 기준)")
            importances = get_feature_importances(model, numeric_features)
            print(importances.to_string(float_format=lambda value: f"{value:.4f}"))

            if include_prices:
                probabilities = pd.Series(
                    model.predict_proba(test_features)[:, 1],
                    index=test_labels.index,
                )
                if class_weight is None:
                    existing_probabilities = probabilities
                else:
                    balanced_probabilities = probabilities

    comparison = pd.DataFrame(comparison_results).set_index("모델")
    print("\n기존 모델과 balanced 모델 비교")
    print(comparison.to_string(float_format=lambda value: f"{value:.4f}"))

    probability_model = build_model(BASE_NUMERIC_FEATURES + PRICE_FEATURES)
    probability_model.fit(train_features, train_labels)
    suspicious_model_path = project_root / "models" / "suspicious_model.pkl"
    suspicious_model_path.parent.mkdir(parents=True, exist_ok=True)
    with suspicious_model_path.open("wb") as model_file:
        pickle.dump(probability_model, model_file)
    print(f"Suspicious model saved: {suspicious_model_path}")
    suspicious_probabilities = pd.Series(
        probability_model.predict_proba(test_features)[:, 1],
        index=test_labels.index,
    )
    print_threshold_table(test_labels, suspicious_probabilities)

    if existing_probabilities is None or balanced_probabilities is None:
        raise RuntimeError("ROC probabilities were not collected.")
    roc_path = project_root / "docs" / "roc_curve.png"
    save_roc_curve(
        test_labels,
        existing_probabilities,
        balanced_probabilities,
        roc_path,
    )
    print(f"ROC curve saved: {roc_path}")


if __name__ == "__main__":
    main()
