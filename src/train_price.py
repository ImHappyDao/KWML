"""Train and evaluate a price prediction model."""

from pathlib import Path
from math import sqrt
import pickle

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


RANDOM_STATE = 42
TARGET = "price"
NUMERIC_FEATURES = [
    "original_price",
    "months_used",
    "has_box",
    "has_receipt",
    "seller_rating",
    "photo_count",
    "desc_len",
]
CATEGORICAL_FEATURES = ["category", "model", "condition", "region"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def remove_price_outliers(
    frame: pd.DataFrame, lower_bound: float, upper_bound: float
) -> pd.DataFrame:
    """Keep rows whose target is within the training-set IQR bounds."""
    return frame[frame[TARGET].between(lower_bound, upper_bound)].copy()


def calculate_metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """Calculate the requested regression metrics."""
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": sqrt(mean_squared_error(actual, predicted)),
        "R²": r2_score(actual, predicted),
    }


def get_feature_importances(model: Pipeline) -> pd.Series:
    """Aggregate one-hot encoded importances back to the original columns."""
    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["regressor"]
    encoded_names = preprocessor.get_feature_names_out()
    importances = pd.Series(regressor.feature_importances_, index=encoded_names)

    original_names = importances.index.to_series().str.replace(
        r"^(numeric|categorical)__", "", regex=True
    )
    original_names = original_names.where(
        ~original_names.str.startswith(tuple(f"{name}_" for name in CATEGORICAL_FEATURES)),
        original_names.str.extract(
            "^(" + "|".join(CATEGORICAL_FEATURES) + ")_", expand=False
        ),
    )
    return importances.groupby(original_names).sum().sort_values(ascending=False)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "listings.csv"
    data = pd.read_csv(data_path, encoding="utf-8-sig")
    data = data.drop(columns=["similar_avg_price"])
    duplicate_count = int(data["listing_id"].duplicated().sum())
    if duplicate_count:
        raise ValueError(f"Duplicate listing_id values found: {duplicate_count}")

    train, holdout = train_test_split(
        data, test_size=0.2, random_state=RANDOM_STATE
    )
    validation, test = train_test_split(
        holdout, test_size=0.5, random_state=RANDOM_STATE
    )

    q1 = train[TARGET].quantile(0.25)
    q3 = train[TARGET].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    train = remove_price_outliers(train, lower_bound, upper_bound)
    validation = remove_price_outliers(validation, lower_bound, upper_bound)
    test = remove_price_outliers(test, lower_bound, upper_bound)

    numeric_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        [("encoder", OneHotEncoder(handle_unknown="ignore"))]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(random_state=RANDOM_STATE),
            ),
        ]
    )

    model.fit(train[FEATURES], train[TARGET])
    predictions = model.predict(test[FEATURES])
    model_path = project_root / "models" / "price_model.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as model_file:
        pickle.dump(model, model_file)

    with model_path.open("rb") as model_file:
        loaded_model = pickle.load(model_file)
    loaded_predictions = loaded_model.predict(test[FEATURES])
    saved_mae = mean_absolute_error(test[TARGET], predictions)
    loaded_mae = mean_absolute_error(test[TARGET], loaded_predictions)
    if abs(saved_mae - loaded_mae) > 1e-12:
        raise RuntimeError(
            f"Saved model MAE differs: before={saved_mae}, after={loaded_mae}"
        )

    baseline_prediction = [train[TARGET].mean()] * len(test)

    results = pd.DataFrame(
        [
            calculate_metrics(test[TARGET], pd.Series(baseline_prediction)),
            calculate_metrics(test[TARGET], pd.Series(predictions)),
        ],
        index=["기준선 (학습 평균)", "RandomForestRegressor"],
    )

    print(f"데이터 분할: train={len(train)}, validation={len(validation)}, test={len(test)}")
    print(f"가격 IQR 필터: {lower_bound:,.0f} ~ {upper_bound:,.0f}")
    print("\n시험용 데이터 평가 결과")
    print(results.to_string(float_format=lambda value: f"{value:,.4f}"))
    print(f"\n모델 저장: {model_path}")
    print(f"저장 전/후 시험용 MAE: {saved_mae:,.4f} / {loaded_mae:,.4f} (일치)")

    test_results = test[["category", TARGET]].copy()
    test_results["prediction"] = predictions
    category_mae = (
        test_results.assign(
            absolute_error=(test_results[TARGET] - test_results["prediction"]).abs()
        )
        .groupby("category")["absolute_error"]
        .mean()
        .sort_values()
        .rename("MAE")
    )
    print("\n시험용 데이터 카테고리별 MAE")
    print(category_mae.to_frame().to_string(float_format=lambda value: f"{value:,.4f}"))

    print("\n특성 중요도 상위 10개 (원본 컬럼 기준)")
    top_importances = get_feature_importances(model).head(10).rename("중요도")
    print(top_importances.to_frame().to_string(float_format=lambda value: f"{value:.6f}"))


if __name__ == "__main__":
    main()
