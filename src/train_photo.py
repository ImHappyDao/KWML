"""Compare frozen MobileNetV3-Small training with and without augmentation."""

from __future__ import annotations

import random
import time
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torchvision.transforms import (
    ColorJitter,
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomResizedCrop,
    Resize,
    ToTensor,
)


RANDOM_STATE = 42
EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 0.001
IMAGE_SIZE = 224
CLASS_NAMES = ["가방", "노트북", "신발", "의류", "휴대폰"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def configure_korean_font() -> None:
    """Use an installed Korean font for the comparison plot."""
    preferred_names = ["Malgun Gothic", "Noto Sans KR", "Gulim", "Batang"]
    available_names = {font.name for font in fm.fontManager.ttflist}
    korean_font = next(
        (name for name in preferred_names if name in available_names), None
    )
    if korean_font is None:
        raise RuntimeError("한글을 지원하는 Matplotlib 글꼴을 찾을 수 없습니다.")
    plt.rcParams["font.family"] = korean_font
    plt.rcParams["axes.unicode_minus"] = False


class PhotoDataset(Dataset[tuple[torch.Tensor, int]]):
    """Load category-labeled images with the supplied transform."""

    def __init__(
        self,
        records: list[tuple[Path, int]],
        transform: Compose,
    ) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image_path, label = self.records[index]
        with Image.open(image_path) as image:
            image_tensor = self.transform(image.convert("RGB"))
        return image_tensor, label


def set_random_seeds() -> None:
    """Set seeds used by Python, NumPy, and PyTorch."""
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)


def collect_records(image_root: Path) -> list[tuple[Path, int]]:
    """Collect image paths and labels in a fixed class order."""
    records = []
    for label, class_name in enumerate(CLASS_NAMES):
        class_dir = image_root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"카테고리 폴더가 없습니다: {class_dir}")
        class_paths = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not class_paths:
            raise ValueError(f"사진이 없습니다: {class_dir}")
        records.extend((path, label) for path in class_paths)
    return records


def split_records(
    records: list[tuple[Path, int]],
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Split records into stratified 70%, 15%, and 15% subsets."""
    paths = [record[0] for record in records]
    labels = [record[1] for record in records]
    train_paths, holdout_paths, train_labels, holdout_labels = train_test_split(
        paths,
        labels,
        test_size=0.30,
        stratify=labels,
        random_state=RANDOM_STATE,
    )
    validation_paths, test_paths, validation_labels, test_labels = train_test_split(
        holdout_paths,
        holdout_labels,
        test_size=0.50,
        stratify=holdout_labels,
        random_state=RANDOM_STATE,
    )
    return (
        list(zip(train_paths, train_labels)),
        list(zip(validation_paths, validation_labels)),
        list(zip(test_paths, test_labels)),
    )


def make_transform(augmented: bool) -> Compose:
    """Create train or evaluation preprocessing, with optional train augmentation."""
    weights = MobileNet_V3_Small_Weights.DEFAULT
    normalization = Normalize(mean=weights.transforms().mean, std=weights.transforms().std)
    if augmented:
        return Compose(
            [
                RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
                RandomHorizontalFlip(),
                ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                ToTensor(),
                normalization,
            ]
        )
    return Compose([Resize((IMAGE_SIZE, IMAGE_SIZE)), ToTensor(), normalization])


def build_model() -> nn.Module:
    """Load MobileNetV3-Small and make only its final layer trainable."""
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    for parameter in model.parameters():
        parameter.requires_grad = False
    classifier_input_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(classifier_input_features, len(CLASS_NAMES))
    return model


def run_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    loss_function: nn.Module,
    optimizer: torch.optim.Optimizer | None,
) -> tuple[float, float]:
    """Run one training or evaluation epoch and return loss and accuracy."""
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    correct = 0
    sample_count = 0
    for images, labels in loader:
        if is_training:
            optimizer.zero_grad()
        with torch.set_grad_enabled(is_training):
            outputs = model(images)
            loss = loss_function(outputs, labels)
            if is_training:
                loss.backward()
                optimizer.step()
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        sample_count += batch_size
    return total_loss / sample_count, correct / sample_count


def make_loaders(
    train_records: list[tuple[Path, int]],
    validation_records: list[tuple[Path, int]],
    test_records: list[tuple[Path, int]],
    augmented: bool,
) -> tuple[
    DataLoader[tuple[torch.Tensor, int]],
    DataLoader[tuple[torch.Tensor, int]],
    DataLoader[tuple[torch.Tensor, int]],
]:
    """Create loaders; augmentation is applied only to the training dataset."""
    train_loader = DataLoader(
        PhotoDataset(train_records, make_transform(augmented)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(RANDOM_STATE),
        num_workers=0,
    )
    evaluation_transform = make_transform(False)
    validation_loader = DataLoader(
        PhotoDataset(validation_records, evaluation_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        PhotoDataset(test_records, evaluation_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    return train_loader, validation_loader, test_loader


def train_variant(
    name: str,
    train_records: list[tuple[Path, int]],
    validation_records: list[tuple[Path, int]],
    test_records: list[tuple[Path, int]],
    augmented: bool,
) -> tuple[nn.Module, dict[str, list[float]], float, float]:
    """Train one variant and return its model, history, test loss, and accuracy."""
    set_random_seeds()
    train_loader, validation_loader, test_loader = make_loaders(
        train_records, validation_records, test_records, augmented
    )
    model = build_model()
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.Adam(trainable_parameters, lr=LEARNING_RATE)
    loss_function = nn.CrossEntropyLoss()
    history = {
        "train_loss": [],
        "validation_loss": [],
        "train_accuracy": [],
        "validation_accuracy": [],
    }
    training_start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.perf_counter()
        train_loss, train_accuracy = run_epoch(
            model, train_loader, loss_function, optimizer
        )
        validation_loss, validation_accuracy = run_epoch(
            model, validation_loader, loss_function, None
        )
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_accuracy"].append(validation_accuracy)
        epoch_seconds = time.perf_counter() - epoch_start
        print(
            f"[{name}] 에폭 {epoch:02d}/{EPOCHS} | "
            f"train loss={train_loss:.4f}, accuracy={train_accuracy:.4f} | "
            f"validation loss={validation_loss:.4f}, accuracy={validation_accuracy:.4f} | "
            f"시간={epoch_seconds:.2f}초"
        )
    total_seconds = time.perf_counter() - training_start
    test_loss, test_accuracy = run_epoch(model, test_loader, loss_function, None)
    print(f"[{name}] 전체 학습 시간: {total_seconds:.2f}초")
    print(f"[{name}] 시험용 정확도: {test_accuracy:.4f} ({test_accuracy:.2%})")
    return model, history, test_loss, test_accuracy


def load_existing_accuracy(
    model_path: Path,
    test_records: list[tuple[Path, int]],
) -> float:
    """Evaluate the existing baseline model without modifying its file."""
    checkpoint = torch.load(model_path, map_location="cpu")
    model = build_model()
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loader = DataLoader(
        PhotoDataset(test_records, make_transform(False)),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    _, accuracy = run_epoch(model, test_loader, nn.CrossEntropyLoss(), None)
    return accuracy


def save_comparison_curve(
    baseline_history: dict[str, list[float]],
    augmented_history: dict[str, list[float]],
    output_path: Path,
) -> None:
    """Save loss and accuracy curves for both training variants."""
    epochs = range(1, EPOCHS + 1)
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    for history, label, style in (
        (baseline_history, "기존 모델", "-"),
        (augmented_history, "증강 모델", "--"),
    ):
        axes[0].plot(epochs, history["train_loss"], style, label=f"{label} 학습")
        axes[0].plot(epochs, history["validation_loss"], style, label=f"{label} 검증")
        axes[1].plot(epochs, history["train_accuracy"], style, label=f"{label} 학습")
        axes[1].plot(epochs, history["validation_accuracy"], style, label=f"{label} 검증")
    axes[0].set_title("손실 비교")
    axes[1].set_title("정확도 비교")
    for axis in axes:
        axis.set_xlabel("에폭")
        axis.legend()
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("손실")
    axes[1].set_ylabel("정확도")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    image_root = project_root / "data" / "images"
    existing_model_path = project_root / "models" / "photo_model.pt"
    augmented_model_path = project_root / "models" / "photo_model_augmented.pt"
    curve_path = project_root / "docs" / "learning_curve_comparison.png"
    configure_korean_font()
    set_random_seeds()

    if not existing_model_path.is_file():
        raise FileNotFoundError(f"기존 모델 파일이 없습니다: {existing_model_path}")
    records = collect_records(image_root)
    train_records, validation_records, test_records = split_records(records)
    print(
        f"데이터 분할: train={len(train_records)}, "
        f"validation={len(validation_records)}, test={len(test_records)}"
    )

    existing_accuracy = load_existing_accuracy(existing_model_path, test_records)
    _, baseline_history, _, baseline_training_accuracy = train_variant(
        "기존 설정 비교용", train_records, validation_records, test_records, False
    )
    augmented_model, augmented_history, _, augmented_accuracy = train_variant(
        "증강 모델", train_records, validation_records, test_records, True
    )
    total_model = augmented_model
    augmented_model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": "mobilenet_v3_small",
            "class_names": CLASS_NAMES,
            "model_state_dict": total_model.state_dict(),
            "random_state": RANDOM_STATE,
            "augmentation": [
                "RandomResizedCrop",
                "RandomHorizontalFlip",
                "ColorJitter",
            ],
        },
        augmented_model_path,
    )
    save_comparison_curve(baseline_history, augmented_history, curve_path)

    print(f"기존 모델 시험용 정확도: {existing_accuracy:.4f} ({existing_accuracy:.2%})")
    print(
        f"두 모델 차이(증강 - 기존): "
        f"{augmented_accuracy - existing_accuracy:+.4f} "
        f"({(augmented_accuracy - existing_accuracy) * 100:+.2f}%p)"
    )
    print(
        f"참고: 비교용 기존 설정 재학습 시험용 정확도="
        f"{baseline_training_accuracy:.4f} ({baseline_training_accuracy:.2%})"
    )
    print(f"증강 모델 저장: {augmented_model_path}")
    print(f"비교 학습 곡선 저장: {curve_path}")


if __name__ == "__main__":
    main()
