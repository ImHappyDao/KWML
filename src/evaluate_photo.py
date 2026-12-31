"""Evaluate the trained photo classifier on the fixed test split."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from torchvision.models import MobileNet_V3_Small_Weights

from train_photo import (
    CLASS_NAMES,
    PhotoDataset,
    build_model,
    collect_records,
    split_records,
)


def configure_korean_font() -> None:
    """Use an installed Korean font for labels in saved figures."""
    preferred_names = ["Malgun Gothic", "Noto Sans KR", "Gulim", "Batang"]
    available_names = {font.name for font in fm.fontManager.ttflist}
    korean_font = next(
        (name for name in preferred_names if name in available_names), None
    )
    if korean_font is None:
        raise RuntimeError("한글을 지원하는 Matplotlib 글꼴을 찾을 수 없습니다.")
    plt.rcParams["font.family"] = korean_font
    plt.rcParams["axes.unicode_minus"] = False


def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
) -> tuple[list[int], list[int], list[float], list[Path]]:
    """Return labels, predictions, predicted probabilities, and image paths."""
    model.eval()
    actual: list[int] = []
    predicted: list[int] = []
    probabilities: list[float] = []
    paths: list[Path] = []
    with torch.inference_mode():
        for images, labels in loader:
            outputs = model(images)
            output_probabilities = torch.softmax(outputs, dim=1)
            batch_probabilities, batch_predictions = output_probabilities.max(dim=1)
            actual.extend(labels.tolist())
            predicted.extend(batch_predictions.tolist())
            probabilities.extend(batch_probabilities.tolist())
            start = len(paths)
            paths.extend(loader.dataset.records[start : start + len(labels)])
    return actual, predicted, probabilities, [path for path, _ in paths]


def save_confusion_matrix(
    matrix: list[list[int]],
    output_path: Path,
) -> None:
    """Save a labeled 5 by 5 confusion matrix image."""
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, label="사진 수")
    axis.set(
        xticks=range(len(CLASS_NAMES)),
        yticks=range(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="예측 카테고리",
        ylabel="실제 카테고리",
        title="사진 카테고리 5 × 5 혼동 행렬",
    )
    threshold = max(max(row) for row in matrix) / 2 if matrix else 0
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            axis.text(
                column_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def save_misclassified_grid(
    misclassified: list[tuple[Path, int, int, float]],
    output_path: Path,
) -> None:
    """Save all incorrect predictions in a readable image grid."""
    if not misclassified:
        print("틀린 사진이 없습니다.")
        return

    columns = 5
    rows = (len(misclassified) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(18, rows * 3.4), squeeze=False)
    for index, (path, actual, predicted, probability) in enumerate(misclassified):
        axis = axes[index // columns][index % columns]
        with Image.open(path) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_title(
            f"정답: {CLASS_NAMES[actual]}\n"
            f"예측: {CLASS_NAMES[predicted]} ({probability:.2%})",
            fontsize=10,
        )
        axis.axis("off")
    for index in range(len(misclassified), rows * columns):
        axes[index // columns][index % columns].axis("off")
    figure.suptitle(f"오분류 사진 ({len(misclassified)}장)", fontsize=16)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    image_root = project_root / "data" / "images"
    model_path = project_root / "models" / "photo_model.pt"
    confusion_path = project_root / "docs" / "photo_confusion_matrix.png"
    misclassified_path = project_root / "docs" / "photo_misclassified.png"
    configure_korean_font()

    if not model_path.is_file():
        raise FileNotFoundError(f"모델 파일이 없습니다: {model_path}")

    records = collect_records(image_root)
    _, _, test_records = split_records(records)
    weights = MobileNet_V3_Small_Weights.DEFAULT
    test_dataset = PhotoDataset(test_records, weights.transforms())
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

    checkpoint = torch.load(model_path, map_location="cpu")
    checkpoint_classes = checkpoint.get("class_names", CLASS_NAMES)
    if checkpoint_classes != CLASS_NAMES:
        raise ValueError("모델의 카테고리 순서가 평가 코드와 다릅니다.")
    model = build_model()
    model.load_state_dict(checkpoint["model_state_dict"])

    actual, predicted, probabilities, paths = evaluate_model(model, test_loader)
    matrix = confusion_matrix(actual, predicted, labels=range(len(CLASS_NAMES)))
    save_confusion_matrix(matrix.tolist(), confusion_path)

    accuracy_rows = []
    for index, category in enumerate(CLASS_NAMES):
        total = int(matrix[index].sum())
        correct = int(matrix[index, index])
        accuracy_rows.append(
            {
                "카테고리": category,
                "정답 사진 수": total,
                "맞힌 사진 수": correct,
                "정확도": correct / total if total else 0.0,
            }
        )
    accuracy_table = pd.DataFrame(accuracy_rows).set_index("카테고리")
    print("카테고리별 정확도")
    print(accuracy_table.to_string(formatters={"정확도": "{:.2%}".format}))

    misclassified = [
        (path, actual_label, predicted_label, probability)
        for path, actual_label, predicted_label, probability in zip(
            paths, actual, predicted, probabilities
        )
        if actual_label != predicted_label
    ]
    save_misclassified_grid(misclassified, misclassified_path)

    pair_counts: defaultdict[tuple[int, int], int] = defaultdict(int)
    for actual_label, predicted_label in zip(actual, predicted):
        if actual_label != predicted_label:
            pair = tuple(sorted((actual_label, predicted_label)))
            pair_counts[pair] += 1
    if pair_counts:
        most_confused_pair, pair_count = max(
            pair_counts.items(), key=lambda item: (item[1], item[0])
        )
        first, second = most_confused_pair
        print(
            f"가장 많이 헷갈린 카테고리 쌍: {CLASS_NAMES[first]} ↔ "
            f"{CLASS_NAMES[second]} ({pair_count}장)"
        )
    else:
        print("가장 많이 헷갈린 카테고리 쌍: 없음")

    print(f"혼동 행렬 저장: {confusion_path}")
    print(f"오분류 격자 저장: {misclassified_path}")


if __name__ == "__main__":
    main()
