"""Streamlit UI for seller assistance and listing review."""

from pathlib import Path
import json
import pickle

import joblib
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parent
PRICE_MODEL_PATH = PROJECT_ROOT / "models" / "price_model.pkl"
PHOTO_MODEL_PATH = PROJECT_ROOT / "models" / "photo_model.pt"
SUSPICIOUS_MODEL_PATH = PROJECT_ROOT / "models" / "suspicious_model.pkl"
CONFIG_PATH = PROJECT_ROOT / "models" / "config.json"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
DATA_PATH = PROJECT_ROOT / "data" / "listings.csv"
FEATURES = [
    "original_price",
    "months_used",
    "has_box",
    "has_receipt",
    "seller_rating",
    "photo_count",
    "desc_len",
    "category",
    "model",
    "condition",
    "region",
]
SUSPICIOUS_FEATURES = [
    "months_used",
    "has_box",
    "has_receipt",
    "seller_rating",
    "photo_count",
    "desc_len",
    "price",
    "original_price",
    "category",
    "model",
    "condition",
    "region",
]


@st.cache_data
def load_config() -> dict:
    """Load thresholds, category names, and price error values."""
    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        return json.load(config_file)


@st.cache_data
def load_metrics() -> dict:
    """Load the metrics generated from the held-out evaluation sets."""
    with METRICS_PATH.open(encoding="utf-8") as metrics_file:
        return json.load(metrics_file)


@st.cache_resource
def load_price_model():
    """Load the trained price pipeline once for the Streamlit process."""
    return joblib.load(PRICE_MODEL_PATH)


@st.cache_resource
def load_photo_model(category_count: int):
    """Load the frozen-backbone photo classifier for inference."""
    import torch
    from torch import nn
    from torchvision.models import mobilenet_v3_small

    checkpoint = torch.load(PHOTO_MODEL_PATH, map_location="cpu")
    model = mobilenet_v3_small(weights=None)
    input_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(input_features, category_count)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


@st.cache_resource
def load_suspicious_model():
    """Load the suspicious-listing pipeline once."""
    with SUSPICIOUS_MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


@st.cache_data
def load_options() -> dict[str, list[str]]:
    data = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    return {
        "category": sorted(data["category"].dropna().unique().tolist()),
        "model": sorted(data["model"].dropna().unique().tolist()),
        "condition": sorted(data["condition"].dropna().unique().tolist()),
        "region": sorted(data["region"].dropna().unique().tolist()),
    }


def predict_photo_category(image: Image.Image, model):
    """Return the predicted category, probability, and all probabilities."""
    import torch
    from torchvision.models import MobileNet_V3_Small_Weights

    transform = MobileNet_V3_Small_Weights.DEFAULT.transforms()
    image_tensor = transform(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        probabilities = torch.softmax(model(image_tensor), dim=1)[0]
    predicted_index = int(probabilities.argmax().item())
    return (
        predicted_index,
        float(probabilities[predicted_index].item()),
        probabilities.tolist(),
    )


def render_seller_tab(options: dict[str, list[str]], config: dict) -> None:
    """Render the seller registration assistant."""
    st.subheader("판매자 : 등록 도우미")
    categories = config["photo_category_names"]
    photo_file = st.file_uploader(
        "사진 업로드",
        type=["jpg", "png"],
        key="seller_photo",
    )
    predicted_index = None
    predicted_probability = None
    photo_probabilities = None
    if photo_file is not None:
        if not PHOTO_MODEL_PATH.exists():
            st.error(f"사진 분류 모델을 찾을 수 없습니다: {PHOTO_MODEL_PATH}")
        else:
            try:
                image = Image.open(photo_file)
                image.load()
                image = image.convert("RGB")
            except (UnidentifiedImageError, OSError):
                st.error("사진 파일(jpg, png)만 올릴 수 있습니다")
                return
            st.image(
                image,
                caption=photo_file.name,
                width=260,
                alt="업로드한 상품 사진",
            )
            photo_model = load_photo_model(len(categories))
            predicted_index, predicted_probability, photo_probabilities = (
                predict_photo_category(image, photo_model)
            )
            threshold = config["photo_category_auto_input_threshold"]
            if predicted_probability >= threshold:
                st.success(
                    f"사진 카테고리 자동 선택: {categories[predicted_index]} "
                    f"(기준 이상)"
                )
            else:
                st.info("사진 분류 확률이 기준 미만입니다. 상위 두 카테고리 중에서 선택하세요.")

    category_options = options["category"]
    category_index = 0
    category_disabled = False
    if predicted_index is not None and predicted_probability is not None:
        predicted_category = categories[predicted_index]
        if predicted_probability >= config["photo_category_auto_input_threshold"]:
            category_index = category_options.index(predicted_category)
            category_disabled = True
        else:
            top_indices = sorted(
                range(len(photo_probabilities)),
                key=lambda index: photo_probabilities[index],
                reverse=True,
            )[:2]
            category_options = [categories[index] for index in top_indices]

    with st.form("price_recommendation_form"):
        category = st.selectbox(
            "카테고리",
            category_options,
            index=category_index if category_index < len(category_options) else 0,
            disabled=category_disabled,
        )
        product_model = st.selectbox("모델명", options["model"])
        condition = st.selectbox("상태", options["condition"])
        region_choice = st.selectbox("지역 (선택)", ["선택 안 함", *options["region"]])
        original_price = st.number_input("새 제품 가격", min_value=0, value=100000, step=1000)
        months_used = st.number_input("사용 개월", min_value=0, value=12, step=1)
        submitted = st.form_submit_button("가격 추천")

    if submitted:
        input_data = pd.DataFrame(
            [
                {
                    "original_price": original_price,
                    "months_used": months_used,
                    "has_box": 0,
                    "has_receipt": 0,
                    "seller_rating": float("nan"),
                    "photo_count": 3,
                    "desc_len": 79,
                    "category": category,
                    "model": product_model,
                    "condition": condition,
                    "region": "" if region_choice == "선택 안 함" else region_choice,
                }
            ],
            columns=FEATURES,
        )
        price_model = load_price_model()
        prediction = float(price_model.predict(input_data)[0])
        category_mae = config["category_mae"][category]
        lower_bound = max(0, prediction - category_mae)
        upper_bound = prediction + category_mae

        st.subheader("추천 결과")
        st.metric("예측 가격", f"{prediction:,.0f}원")
        st.info(f"추천 가격 범위: {lower_bound:,.0f}원 ~ {upper_bound:,.0f}원")
        st.caption(f"범위는 {category} 카테고리의 시험용 MAE ±{category_mae:,.0f}원을 적용했습니다.")


def render_operator_tab(config: dict) -> None:
    """Render the operator suspicious-listing review screen."""
    st.subheader("운영자 : 매물 검토")
    csv_file = st.file_uploader("매물 목록 (CSV 파일)", type=["csv"], key="operator_csv")
    if csv_file is None:
        return
    if not SUSPICIOUS_MODEL_PATH.exists():
        st.error(f"의심 매물 모델을 찾을 수 없습니다: {SUSPICIOUS_MODEL_PATH}")
        return

    data = pd.read_csv(csv_file, encoding="utf-8-sig")
    missing_columns = sorted(set(SUSPICIOUS_FEATURES) - set(data.columns))
    if missing_columns:
        st.error(f"필요한 컬럼이 없습니다: {', '.join(missing_columns)}")
        return

    suspicious_model = load_suspicious_model()
    probabilities = suspicious_model.predict_proba(data[SUSPICIOUS_FEATURES])[:, 1]
    warning_threshold = config["suspicious_listing_thresholds"]["warning"]
    review_min = config["suspicious_listing_thresholds"]["review_min_inclusive"]
    review_max = config["suspicious_listing_thresholds"]["review_max_exclusive"]
    results = data.drop(columns=["is_suspicious"], errors="ignore").copy()
    results["의심 확률"] = probabilities
    results["처리"] = "일반"
    results.loc[probabilities >= warning_threshold, "처리"] = "경고"
    results.loc[
        (probabilities >= review_min) & (probabilities < review_max), "처리"
    ] = "검토 필요"

    summary_columns = st.columns(3)
    for column, status in zip(summary_columns, ["경고", "검토 필요", "정상"]):
        column.metric(f"{status} 매물 수", int((results["처리"] == status).sum()))

    table_columns = [column for column in results.columns if column != "처리"]
    if "listing_id" in table_columns:
        table_columns.remove("listing_id")
        table_columns.insert(0, "listing_id")
    if "의심 확률" in table_columns:
        table_columns.remove("의심 확률")
        table_columns.insert(1 if "listing_id" in table_columns else 0, "의심 확률")

    for status in ["경고", "검토 필요", "정상"]:
        st.markdown(f"#### {status}")
        status_rows = results.loc[results["처리"] == status, table_columns]
        st.dataframe(
            status_rows,
            width="stretch",
            hide_index=True,
            alt=f"{status} 상태로 분류된 매물 목록",
        )


def render_performance_tab(metrics: dict) -> None:
    """Render held-out test-set metrics for both saved models."""
    st.subheader("모델 성능 평가")
    st.caption("각 데이터셋에서 학습에 사용하지 않은 시험용 데이터로 계산한 결과입니다.")

    price_metrics = metrics["price"]["metrics"]
    suspicious_metrics = metrics["suspicious"]["metrics"]
    st.markdown("#### 적정 가격 추천 모델")
    price_columns = st.columns(3)
    price_columns[0].metric("MAE", f"{price_metrics['MAE']:,.0f}원")
    price_columns[1].metric("RMSE", f"{price_metrics['RMSE']:,.0f}원")
    price_columns[2].metric("R²", f"{price_metrics['R2']:.3f}")
    st.caption(
        f"시험용 {metrics['price']['test_rows']:,}건 / 전체 {metrics['price']['dataset_rows']:,}건"
    )
    category_mae = pd.DataFrame.from_dict(
        metrics["price"]["category_mae"], orient="index", columns=["MAE"]
    ).sort_values("MAE")
    st.dataframe(
        category_mae,
        width="stretch",
        column_config={"MAE": st.column_config.NumberColumn("카테고리별 MAE (원)", format="%d")},
        alt="카테고리별 가격 예측 평균 절대 오차",
    )

    st.markdown("#### 사기 의심 매물 탐지 모델")
    suspicious_columns = st.columns(5)
    for column, label, key, fmt in zip(
        suspicious_columns,
        ["정확도", "정밀도", "재현율", "F1", "ROC-AUC"],
        ["accuracy", "precision", "recall", "f1", "roc_auc"],
        [".1%", ".1%", ".1%", ".1%", ".3f"],
    ):
        value = suspicious_metrics[key]
        column.metric(label, format(value, fmt))
    confusion = pd.DataFrame(
        [metrics["suspicious"]["confusion_matrix"]], index=["시험용 결과"]
    )
    st.dataframe(
        confusion,
        width="stretch",
        alt="사기 의심 매물 탐지 혼동 행렬 요약",
    )
    st.caption(
        f"판정 임계값: {metrics['suspicious']['threshold']:.1f} / "
        f"시험용 {metrics['suspicious']['test_rows']:,}건 / 의심 라벨 {metrics['suspicious']['positive_rows']:,}건"
    )


st.set_page_config(page_title="등록 도우미 · 매물 검토", page_icon="💰")
st.title("중고 상품 등록 도우미 · 매물 검토")

required_paths = [PRICE_MODEL_PATH, DATA_PATH, CONFIG_PATH, METRICS_PATH]
missing_paths = [path for path in required_paths if not path.exists()]
if missing_paths:
    for path in missing_paths:
        st.error(f"필수 파일을 찾을 수 없습니다: {path}")
    st.stop()

config = load_config()
metrics = load_metrics()
options = load_options()
seller_tab, operator_tab, performance_tab = st.tabs(
    ["판매자 : 등록 도우미", "운영자 : 매물 검토", "모델 성능"]
)

with seller_tab:
    render_seller_tab(options, config)

with operator_tab:
    render_operator_tab(config)

with performance_tab:
    render_performance_tab(metrics)
