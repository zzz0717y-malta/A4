#!/usr/bin/env python3
"""Least squares, KNN, and linear classifier demos for CIFAR-like images.

This file is intentionally self contained: only NumPy and Matplotlib are used
for the learning algorithms. CIFAR-10 can be loaded from the official Python
batch files, downloaded on request, or replaced by a deterministic synthetic
image dataset when the real data is not available.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import tarfile
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_LABELS = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


@dataclass
class ImageDataset:
    name: str
    train_images: np.ndarray
    train_labels: np.ndarray
    test_images: np.ndarray
    test_labels: np.ndarray
    label_names: list[str]


@dataclass
class LinearHistory:
    losses: list[float]
    train_acc: list[float]
    test_acc: list[float]
    checkpoints: list[int]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def unpickle(path: Path) -> dict:
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def find_cifar_root(data_dir: Path) -> Path | None:
    candidates = [data_dir / "cifar-10-batches-py", data_dir]
    for candidate in candidates:
        if all((candidate / f"data_batch_{idx}").exists() for idx in range(1, 6)):
            if (candidate / "test_batch").exists():
                return candidate
    return None


def download_and_extract_cifar(data_dir: Path) -> None:
    ensure_dir(data_dir)
    archive_path = data_dir / "cifar-10-python.tar.gz"
    if not archive_path.exists():
        print(f"Downloading CIFAR-10 from {CIFAR_URL}")
        urllib.request.urlretrieve(CIFAR_URL, archive_path)
    with tarfile.open(archive_path, "r:gz") as archive:
        archive.extractall(data_dir)


def stratified_subset(
    images: np.ndarray,
    labels: np.ndarray,
    max_count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if max_count <= 0 or max_count >= len(labels):
        order = rng.permutation(len(labels))
        return images[order], labels[order]

    class_ids = np.unique(labels)
    base = max_count // len(class_ids)
    extra = max_count % len(class_ids)
    chosen: list[np.ndarray] = []

    for rank, class_id in enumerate(class_ids):
        pool = np.flatnonzero(labels == class_id)
        rng.shuffle(pool)
        take = min(len(pool), base + (1 if rank < extra else 0))
        chosen.append(pool[:take])

    idx = np.concatenate(chosen)
    idx = idx[rng.permutation(len(idx))]
    return images[idx], labels[idx]


def load_cifar10(
    data_dir: Path,
    max_train: int,
    max_test: int,
    seed: int,
    download: bool = False,
) -> ImageDataset:
    root = find_cifar_root(data_dir)
    if root is None and download:
        download_and_extract_cifar(data_dir)
        root = find_cifar_root(data_dir)
    if root is None:
        raise FileNotFoundError(
            "CIFAR-10 Python batches were not found. Put cifar-10-batches-py "
            f"under {data_dir} or rerun with --download-cifar."
        )

    train_data: list[np.ndarray] = []
    train_labels: list[int] = []
    for idx in range(1, 6):
        batch = unpickle(root / f"data_batch_{idx}")
        train_data.append(batch["data"])
        train_labels.extend(batch["labels"])

    train_flat = np.vstack(train_data)
    train_images = train_flat.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    train_labels_arr = np.asarray(train_labels, dtype=np.int64)

    test_batch = unpickle(root / "test_batch")
    test_images = test_batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    test_labels = np.asarray(test_batch["labels"], dtype=np.int64)

    rng = np.random.default_rng(seed)
    train_images, train_labels_arr = stratified_subset(
        train_images, train_labels_arr, max_train, rng
    )
    test_images, test_labels = stratified_subset(test_images, test_labels, max_test, rng)

    return ImageDataset(
        name="CIFAR-10",
        train_images=train_images.astype(np.uint8),
        train_labels=train_labels_arr,
        test_images=test_images.astype(np.uint8),
        test_labels=test_labels,
        label_names=CIFAR_LABELS,
    )


def draw_disk(
    image: np.ndarray,
    center_x: int,
    center_y: int,
    radius: int,
    color: tuple[int, int, int],
) -> None:
    yy, xx = np.ogrid[: image.shape[0], : image.shape[1]]
    mask = (xx - center_x) ** 2 + (yy - center_y) ** 2 <= radius**2
    image[mask] = color


def draw_rect(
    image: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
) -> None:
    image[max(0, y0) : min(image.shape[0], y1), max(0, x0) : min(image.shape[1], x1)] = color


def draw_line(
    image: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    thickness: int,
    color: tuple[int, int, int],
) -> None:
    yy, xx = np.mgrid[: image.shape[0], : image.shape[1]]
    dx = x1 - x0
    dy = y1 - y0
    denom = max(dx * dx + dy * dy, 1)
    t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / denom, 0.0, 1.0)
    proj_x = x0 + t * dx
    proj_y = y0 + t * dy
    mask = (xx - proj_x) ** 2 + (yy - proj_y) ** 2 <= thickness**2
    image[mask] = color


def synthetic_image(label: int, rng: np.random.Generator) -> np.ndarray:
    palettes = [
        (118, 183, 237),
        (92, 92, 92),
        (96, 156, 91),
        (190, 155, 119),
        (74, 132, 72),
        (133, 177, 214),
        (67, 151, 155),
        (94, 154, 87),
        (59, 126, 186),
        (86, 88, 92),
    ]
    image = np.full((32, 32, 3), palettes[label], dtype=np.float32)
    image += rng.normal(0, 16, size=image.shape)
    shift_x = int(rng.integers(-3, 4))
    shift_y = int(rng.integers(-2, 3))

    if label == 0:
        draw_rect(image, 7 + shift_x, 14 + shift_y, 25 + shift_x, 18 + shift_y, (235, 238, 240))
        draw_line(image, 13 + shift_x, 9 + shift_y, 19 + shift_x, 23 + shift_y, 2, (220, 225, 228))
        draw_disk(image, 24 + shift_x, 16 + shift_y, 2, (210, 60, 70))
    elif label == 1:
        draw_rect(image, 5 + shift_x, 16 + shift_y, 27 + shift_x, 23 + shift_y, (194, 48, 48))
        draw_rect(image, 10 + shift_x, 11 + shift_y, 21 + shift_x, 17 + shift_y, (225, 80, 74))
        draw_disk(image, 10 + shift_x, 23 + shift_y, 3, (22, 22, 22))
        draw_disk(image, 23 + shift_x, 23 + shift_y, 3, (22, 22, 22))
    elif label == 2:
        draw_disk(image, 16 + shift_x, 17 + shift_y, 8, (226, 186, 58))
        draw_line(image, 10 + shift_x, 15 + shift_y, 4 + shift_x, 10 + shift_y, 2, (210, 155, 50))
        draw_disk(image, 19 + shift_x, 13 + shift_y, 2, (20, 20, 20))
    elif label == 3:
        draw_disk(image, 16 + shift_x, 17 + shift_y, 8, (218, 123, 65))
        draw_line(image, 10 + shift_x, 10 + shift_y, 8 + shift_x, 4 + shift_y, 2, (210, 95, 55))
        draw_line(image, 22 + shift_x, 10 + shift_y, 24 + shift_x, 4 + shift_y, 2, (210, 95, 55))
        draw_line(image, 12 + shift_x, 20 + shift_y, 7 + shift_x, 22 + shift_y, 1, (80, 50, 40))
        draw_line(image, 20 + shift_x, 20 + shift_y, 25 + shift_x, 22 + shift_y, 1, (80, 50, 40))
    elif label == 4:
        draw_rect(image, 9 + shift_x, 14 + shift_y, 24 + shift_x, 21 + shift_y, (139, 91, 52))
        draw_line(image, 12 + shift_x, 14 + shift_y, 8 + shift_x, 8 + shift_y, 1, (90, 55, 35))
        draw_line(image, 20 + shift_x, 14 + shift_y, 24 + shift_x, 8 + shift_y, 1, (90, 55, 35))
        draw_line(image, 12 + shift_x, 21 + shift_y, 10 + shift_x, 28 + shift_y, 1, (95, 58, 35))
        draw_line(image, 21 + shift_x, 21 + shift_y, 23 + shift_x, 28 + shift_y, 1, (95, 58, 35))
    elif label == 5:
        draw_disk(image, 16 + shift_x, 17 + shift_y, 8, (151, 100, 64))
        draw_disk(image, 9 + shift_x, 12 + shift_y, 3, (92, 58, 39))
        draw_disk(image, 23 + shift_x, 12 + shift_y, 3, (92, 58, 39))
        draw_disk(image, 13 + shift_x, 15 + shift_y, 1, (20, 20, 20))
        draw_disk(image, 19 + shift_x, 15 + shift_y, 1, (20, 20, 20))
        draw_rect(image, 14 + shift_x, 20 + shift_y, 18 + shift_x, 23 + shift_y, (80, 45, 35))
    elif label == 6:
        draw_disk(image, 16 + shift_x, 18 + shift_y, 9, (64, 185, 74))
        draw_disk(image, 11 + shift_x, 10 + shift_y, 3, (223, 244, 210))
        draw_disk(image, 21 + shift_x, 10 + shift_y, 3, (223, 244, 210))
        draw_disk(image, 11 + shift_x, 10 + shift_y, 1, (20, 20, 20))
        draw_disk(image, 21 + shift_x, 10 + shift_y, 1, (20, 20, 20))
        draw_line(image, 11 + shift_x, 22 + shift_y, 21 + shift_x, 22 + shift_y, 1, (30, 105, 40))
    elif label == 7:
        draw_rect(image, 8 + shift_x, 14 + shift_y, 24 + shift_x, 21 + shift_y, (125, 78, 44))
        draw_rect(image, 21 + shift_x, 10 + shift_y, 25 + shift_x, 17 + shift_y, (125, 78, 44))
        for x in (10, 14, 20, 23):
            draw_line(image, x + shift_x, 21 + shift_y, x - 1 + shift_x, 29 + shift_y, 1, (80, 48, 30))
    elif label == 8:
        draw_rect(image, 7 + shift_x, 17 + shift_y, 25 + shift_x, 23 + shift_y, (116, 71, 45))
        draw_line(image, 7 + shift_x, 17 + shift_y, 4 + shift_x, 13 + shift_y, 2, (240, 240, 240))
        draw_line(image, 25 + shift_x, 17 + shift_y, 28 + shift_x, 13 + shift_y, 2, (240, 240, 240))
        draw_rect(image, 13 + shift_x, 9 + shift_y, 18 + shift_x, 17 + shift_y, (238, 238, 230))
    else:
        draw_rect(image, 5 + shift_x, 14 + shift_y, 20 + shift_x, 23 + shift_y, (232, 188, 55))
        draw_rect(image, 20 + shift_x, 17 + shift_y, 28 + shift_x, 23 + shift_y, (222, 136, 41))
        draw_disk(image, 10 + shift_x, 24 + shift_y, 3, (20, 20, 20))
        draw_disk(image, 24 + shift_x, 24 + shift_y, 3, (20, 20, 20))

    return np.clip(image, 0, 255).astype(np.uint8)


def make_synthetic_dataset(max_train: int, max_test: int, seed: int) -> ImageDataset:
    rng = np.random.default_rng(seed)
    train_count = max(max_train, 10)
    test_count = max(max_test, 10)

    def build(count: int) -> tuple[np.ndarray, np.ndarray]:
        labels = np.arange(count, dtype=np.int64) % 10
        labels = labels[rng.permutation(count)]
        images = np.stack([synthetic_image(int(label), rng) for label in labels])
        return images, labels

    train_images, train_labels = build(train_count)
    test_images, test_labels = build(test_count)
    return ImageDataset(
        name="Synthetic CIFAR-like",
        train_images=train_images,
        train_labels=train_labels,
        test_images=test_images,
        test_labels=test_labels,
        label_names=CIFAR_LABELS,
    )


def flatten_images(images: np.ndarray) -> np.ndarray:
    return images.astype(np.float32).reshape(len(images), -1) / 255.0


def center_features(train_x: np.ndarray, test_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = train_x.mean(axis=0, keepdims=True)
    return train_x - mean, test_x - mean, mean


def accuracy_from_predictions(pred: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(pred == labels))


def knn_predict(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    k: int,
    batch_size: int = 128,
    num_classes: int = 10,
) -> np.ndarray:
    k_eff = min(k, len(train_y))
    train_norm = np.sum(train_x * train_x, axis=1)
    predictions = np.empty(len(test_x), dtype=np.int64)

    for start in range(0, len(test_x), batch_size):
        end = min(start + batch_size, len(test_x))
        batch = test_x[start:end]
        distances = (
            np.sum(batch * batch, axis=1, keepdims=True)
            + train_norm[None, :]
            - 2.0 * batch @ train_x.T
        )
        nearest = np.argpartition(distances, kth=k_eff - 1, axis=1)[:, :k_eff]
        nearest_labels = train_y[nearest]
        for row_idx, labels in enumerate(nearest_labels):
            counts = np.bincount(labels, minlength=num_classes)
            predictions[start + row_idx] = int(np.argmax(counts))

    return predictions


def softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / exp_scores.sum(axis=1, keepdims=True)


def softmax_loss_and_grad(
    weights: np.ndarray,
    bias: np.ndarray,
    x_batch: np.ndarray,
    y_batch: np.ndarray,
    reg: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    scores = x_batch @ weights + bias
    probs = softmax(scores)
    n_samples = len(y_batch)
    data_loss = -np.log(probs[np.arange(n_samples), y_batch] + 1e-12).mean()
    reg_loss = 0.5 * reg * float(np.sum(weights * weights))
    dscores = probs
    dscores[np.arange(n_samples), y_batch] -= 1.0
    dscores /= n_samples
    grad_w = x_batch.T @ dscores + reg * weights
    grad_b = dscores.sum(axis=0)
    return data_loss + reg_loss, grad_w, grad_b


def linear_predict(weights: np.ndarray, bias: np.ndarray, x_data: np.ndarray) -> np.ndarray:
    return np.argmax(x_data @ weights + bias, axis=1)


def linear_accuracy(weights: np.ndarray, bias: np.ndarray, x_data: np.ndarray, labels: np.ndarray) -> float:
    return accuracy_from_predictions(linear_predict(weights, bias, x_data), labels)


def train_softmax_classifier(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    num_classes: int,
    steps: int,
    batch_size: int,
    learning_rate: float,
    reg: float,
    seed: int,
    use_momentum: bool = True,
) -> tuple[np.ndarray, np.ndarray, LinearHistory]:
    rng = np.random.default_rng(seed)
    weights = 0.001 * rng.standard_normal((train_x.shape[1], num_classes), dtype=np.float32)
    bias = np.zeros(num_classes, dtype=np.float32)
    velocity_w = np.zeros_like(weights)
    velocity_b = np.zeros_like(bias)
    momentum = 0.9
    losses: list[float] = []
    train_acc: list[float] = []
    test_acc: list[float] = []
    checkpoints: list[int] = []

    report_every = max(1, steps // 20)
    for step in range(1, steps + 1):
        batch_idx = rng.integers(0, len(train_y), size=batch_size)
        x_batch = train_x[batch_idx]
        y_batch = train_y[batch_idx]
        loss, grad_w, grad_b = softmax_loss_and_grad(weights, bias, x_batch, y_batch, reg)

        if use_momentum:
            velocity_w = momentum * velocity_w - learning_rate * grad_w
            velocity_b = momentum * velocity_b - learning_rate * grad_b
            weights += velocity_w
            bias += velocity_b
        else:
            weights -= learning_rate * grad_w
            bias -= learning_rate * grad_b

        if step == 1 or step % report_every == 0 or step == steps:
            checkpoints.append(step)
            losses.append(float(loss))
            train_acc.append(linear_accuracy(weights, bias, train_x, train_y))
            test_acc.append(linear_accuracy(weights, bias, test_x, test_y))
            print(
                f"step {step:4d}/{steps}: loss={loss:.4f}, "
                f"train_acc={train_acc[-1]:.3f}, test_acc={test_acc[-1]:.3f}"
            )

    return weights, bias, LinearHistory(losses, train_acc, test_acc, checkpoints)


def run_least_squares_demo(output_dir: Path, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    x = np.linspace(-3.0, 3.0, 80)
    true_slope = 2.7
    true_intercept = -0.8
    y = true_slope * x + true_intercept + rng.normal(0.0, 1.0, size=len(x))
    design = np.column_stack([x, np.ones_like(x)])
    theta_closed = np.linalg.pinv(design) @ y

    theta = np.array([-1.5, 2.0], dtype=np.float64)
    lr = 0.035
    losses: list[float] = []
    path: list[np.ndarray] = []
    for _ in range(180):
        pred = design @ theta
        err = pred - y
        losses.append(float(np.mean(err * err)))
        path.append(theta.copy())
        grad = (2.0 / len(x)) * design.T @ err
        theta -= lr * grad

    path_arr = np.vstack(path)
    x_line = np.array([x.min(), x.max()])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].scatter(x, y, s=22, alpha=0.75, label="samples")
    axes[0].plot(x_line, true_slope * x_line + true_intercept, "k--", label="true line")
    axes[0].plot(x_line, theta_closed[0] * x_line + theta_closed[1], label="closed form")
    axes[0].plot(x_line, theta[0] * x_line + theta[1], label="gradient descent")
    axes[0].set_title("Least Squares Fit")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].legend(fontsize=8)

    axes[1].plot(losses, color="#2b6cb0")
    axes[1].set_title("MSE During Gradient Descent")
    axes[1].set_xlabel("iteration")
    axes[1].set_ylabel("MSE")

    axes[2].plot(path_arr[:, 0], path_arr[:, 1], marker="o", markersize=2, linewidth=1)
    axes[2].scatter(theta_closed[0], theta_closed[1], c="red", label="closed form")
    axes[2].set_title("Parameter Path")
    axes[2].set_xlabel("slope")
    axes[2].set_ylabel("intercept")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    out_path = output_dir / "least_squares_regression.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    return {
        "true_slope": true_slope,
        "true_intercept": true_intercept,
        "closed_form_slope": float(theta_closed[0]),
        "closed_form_intercept": float(theta_closed[1]),
        "gd_slope": float(theta[0]),
        "gd_intercept": float(theta[1]),
        "figure": str(out_path),
    }


def plot_knn_comparison(
    dataset: ImageDataset,
    train_x: np.ndarray,
    test_x: np.ndarray,
    k_values: list[int],
    output_dir: Path,
) -> dict:
    predictions: dict[int, np.ndarray] = {}
    accuracies: dict[str, float] = {}
    for k in k_values:
        pred = knn_predict(train_x, dataset.train_labels, test_x, k=k, num_classes=len(dataset.label_names))
        predictions[k] = pred
        accuracies[str(k)] = accuracy_from_predictions(pred, dataset.test_labels)
        print(f"KNN k={k}: accuracy={accuracies[str(k)]:.3f}")

    rng = np.random.default_rng(7)
    sample_count = min(8, len(dataset.test_labels))
    sample_idx = rng.choice(len(dataset.test_labels), size=sample_count, replace=False)
    cols = 1 + len(k_values)
    fig = plt.figure(figsize=(2.2 * cols, 2.2 * (sample_count + 1)))
    grid = fig.add_gridspec(sample_count + 1, cols, height_ratios=[1.0] + [1.6] * sample_count)

    ax_bar = fig.add_subplot(grid[0, :])
    ax_bar.bar([str(k) for k in k_values], [accuracies[str(k)] for k in k_values], color="#4477aa")
    ax_bar.set_ylim(0, 1.0)
    ax_bar.set_title(f"KNN Accuracy on {dataset.name}")
    ax_bar.set_xlabel("K")
    ax_bar.set_ylabel("accuracy")

    for row, idx in enumerate(sample_idx, start=1):
        ax = fig.add_subplot(grid[row, 0])
        ax.imshow(dataset.test_images[idx])
        ax.set_title(f"true: {dataset.label_names[int(dataset.test_labels[idx])]}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for col, k in enumerate(k_values, start=1):
            pred_label = int(predictions[k][idx])
            correct = pred_label == int(dataset.test_labels[idx])
            ax = fig.add_subplot(grid[row, col])
            ax.imshow(dataset.test_images[idx])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"k={k}\n{dataset.label_names[pred_label]}", fontsize=8)
            for spine in ax.spines.values():
                spine.set_edgecolor("#2f855a" if correct else "#c53030")
                spine.set_linewidth(2.5)

    fig.tight_layout()
    out_path = output_dir / "knn_k_comparison.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return {"accuracies": accuracies, "figure": str(out_path)}


def plot_linear_training(history: LinearHistory, output_dir: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.checkpoints, history.losses, marker="o", color="#2b6cb0")
    axes[0].set_title("Softmax Linear Classifier Loss")
    axes[0].set_xlabel("SGD step")
    axes[0].set_ylabel("loss")
    axes[1].plot(history.checkpoints, history.train_acc, marker="o", label="train")
    axes[1].plot(history.checkpoints, history.test_acc, marker="o", label="test")
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("Linear Classifier Accuracy")
    axes[1].set_xlabel("SGD step")
    axes[1].set_ylabel("accuracy")
    axes[1].legend()
    fig.tight_layout()
    out_path = output_dir / "linear_training_curves.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)


def plot_linear_templates(
    weights: np.ndarray,
    label_names: list[str],
    output_dir: Path,
) -> str:
    templates = weights.reshape(32, 32, 3, len(label_names))
    fig, axes = plt.subplots(2, 5, figsize=(11, 5))
    for class_id, ax in enumerate(axes.ravel()):
        image = templates[:, :, :, class_id]
        lo, hi = np.percentile(image, [1, 99])
        image = np.clip((image - lo) / (hi - lo + 1e-8), 0.0, 1.0)
        ax.imshow(image)
        ax.set_title(label_names[class_id], fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Templates Learned by the CIFAR Linear Classifier", y=1.02)
    fig.tight_layout()
    out_path = output_dir / "linear_classifier_templates.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_optimizer_comparison(output_dir: Path, seed: int) -> dict:
    rng = np.random.default_rng(seed)

    def objective(point: np.ndarray) -> float:
        return float(0.5 * (point[0] ** 2 + 18.0 * point[1] ** 2))

    def gradient(point: np.ndarray) -> np.ndarray:
        return np.array([point[0], 18.0 * point[1]], dtype=np.float64)

    start = np.array([4.5, -3.2], dtype=np.float64)
    steps = 60
    sgd = start.copy()
    momentum = start.copy()
    velocity = np.zeros(2, dtype=np.float64)
    sgd_path = [sgd.copy()]
    momentum_path = [momentum.copy()]
    sgd_losses = [objective(sgd)]
    momentum_losses = [objective(momentum)]

    for _ in range(steps):
        noisy_grad = gradient(sgd) + rng.normal(0.0, [0.7, 2.2], size=2)
        sgd -= 0.075 * noisy_grad
        sgd_path.append(sgd.copy())
        sgd_losses.append(objective(sgd))

        grad = gradient(momentum)
        velocity = 0.84 * velocity - 0.045 * grad
        momentum += velocity
        momentum_path.append(momentum.copy())
        momentum_losses.append(objective(momentum))

    sgd_path_arr = np.vstack(sgd_path)
    momentum_path_arr = np.vstack(momentum_path)
    xs = np.linspace(-5, 5, 240)
    ys = np.linspace(-4, 4, 240)
    xx, yy = np.meshgrid(xs, ys)
    zz = 0.5 * (xx**2 + 18.0 * yy**2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].contour(xx, yy, zz, levels=28, cmap="Greys", linewidths=0.8)
    axes[0].plot(sgd_path_arr[:, 0], sgd_path_arr[:, 1], "-o", markersize=2.5, label="SGD")
    axes[0].plot(
        momentum_path_arr[:, 0],
        momentum_path_arr[:, 1],
        "-o",
        markersize=2.5,
        label="Momentum",
    )
    axes[0].scatter([0], [0], c="black", s=35, marker="x", label="minimum")
    axes[0].set_title("Gradient Descent Trajectories")
    axes[0].set_xlabel("w1")
    axes[0].set_ylabel("w2")
    axes[0].legend()

    axes[1].semilogy(sgd_losses, label="SGD")
    axes[1].semilogy(momentum_losses, label="Momentum")
    axes[1].set_title("Objective Value")
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("loss")
    axes[1].legend()

    fig.tight_layout()
    out_path = output_dir / "sgd_momentum_comparison.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    return {
        "figure": str(out_path),
        "sgd_final_loss": float(sgd_losses[-1]),
        "momentum_final_loss": float(momentum_losses[-1]),
    }


def loss_demo_values() -> dict[str, np.ndarray]:
    scores = np.array(
        [
            [3.2, 1.0, -0.7, 0.4],
            [0.1, 1.3, 2.2, -1.0],
            [-0.6, 2.5, 0.3, 1.2],
        ],
        dtype=np.float64,
    )
    labels = np.array([0, 2, 1], dtype=np.int64)
    probs = softmax(scores)
    ce = -np.log(probs[np.arange(len(labels)), labels] + 1e-12)

    correct_scores = scores[np.arange(len(labels)), labels][:, None]
    margins = np.maximum(0.0, scores - correct_scores + 1.0)
    margins[np.arange(len(labels)), labels] = 0.0
    svm = margins.sum(axis=1)

    one_hot = np.zeros_like(scores)
    one_hot[np.arange(len(labels)), labels] = 1.0
    mse = np.mean((probs - one_hot) ** 2, axis=1)

    return {
        "scores": scores,
        "labels": labels,
        "probabilities": probs,
        "cross_entropy": ce,
        "hinge_margins": margins,
        "svm_hinge": svm,
        "mse_on_probabilities": mse,
    }


def plot_loss_calculation_demo(output_dir: Path) -> dict:
    values = loss_demo_values()
    scores = values["scores"]
    labels = values["labels"]
    probs = values["probabilities"]
    margins = values["hinge_margins"]
    ce = values["cross_entropy"]
    svm = values["svm_hinge"]
    mse = values["mse_on_probabilities"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    image0 = axes[0, 0].imshow(scores, cmap="coolwarm")
    axes[0, 0].set_title("Raw Class Scores")
    axes[0, 0].set_xlabel("class")
    axes[0, 0].set_ylabel("sample")
    for row, label in enumerate(labels):
        axes[0, 0].text(label, row, "T", ha="center", va="center", color="black", weight="bold")
    fig.colorbar(image0, ax=axes[0, 0], fraction=0.046, pad=0.04)

    image1 = axes[0, 1].imshow(probs, cmap="viridis", vmin=0, vmax=1)
    axes[0, 1].set_title("Softmax Probabilities")
    axes[0, 1].set_xlabel("class")
    axes[0, 1].set_ylabel("sample")
    fig.colorbar(image1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    image2 = axes[1, 0].imshow(margins, cmap="magma")
    axes[1, 0].set_title("SVM Hinge Margins")
    axes[1, 0].set_xlabel("class")
    axes[1, 0].set_ylabel("sample")
    fig.colorbar(image2, ax=axes[1, 0], fraction=0.046, pad=0.04)

    x = np.arange(len(labels))
    width = 0.25
    axes[1, 1].bar(x - width, ce, width=width, label="cross entropy")
    axes[1, 1].bar(x, svm, width=width, label="SVM hinge")
    axes[1, 1].bar(x + width, mse, width=width, label="MSE(probs)")
    axes[1, 1].set_title("Per-sample Loss Values")
    axes[1, 1].set_xlabel("sample")
    axes[1, 1].set_ylabel("loss")
    axes[1, 1].legend(fontsize=8)

    fig.tight_layout()
    out_path = output_dir / "loss_calculation_demo.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    return {
        "figure": str(out_path),
        "cross_entropy": ce.round(6).tolist(),
        "svm_hinge": svm.round(6).tolist(),
        "mse_on_probabilities": mse.round(6).tolist(),
    }


def save_dataset_contact_sheet(dataset: ImageDataset, output_dir: Path) -> str:
    fig, axes = plt.subplots(10, 8, figsize=(8, 10))
    for class_id in range(10):
        idx = np.flatnonzero(dataset.train_labels == class_id)[:8]
        for col in range(8):
            ax = axes[class_id, col]
            ax.set_xticks([])
            ax.set_yticks([])
            if col < len(idx):
                ax.imshow(dataset.train_images[idx[col]])
            if col == 0:
                ax.set_ylabel(dataset.label_names[class_id], fontsize=8)
    fig.suptitle(f"{dataset.name} Training Samples", y=0.995)
    fig.tight_layout()
    out_path = output_dir / "image_data_contact_sheet.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)


def parse_k_values(raw: str) -> list[int]:
    values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("at least one K value is required")
    if any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("K values must be positive")
    return values


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run least squares, KNN, and CIFAR linear classifier demos."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--download-cifar", action="store_true")
    parser.add_argument("--synthetic", action="store_true", help="force synthetic CIFAR-like data")
    parser.add_argument(
        "--no-synthetic-fallback",
        action="store_true",
        help="fail instead of using synthetic data when CIFAR is missing",
    )
    parser.add_argument("--max-train", type=int, default=4000)
    parser.add_argument("--max-test", type=int, default=800)
    parser.add_argument("--knn-k", type=parse_k_values, default=parse_k_values("1,3,5,7,9"))
    parser.add_argument("--linear-steps", type=int, default=900)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.35)
    parser.add_argument("--reg", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def load_or_make_dataset(args: argparse.Namespace) -> ImageDataset:
    if args.synthetic:
        return make_synthetic_dataset(args.max_train, args.max_test, args.seed)

    try:
        return load_cifar10(
            data_dir=args.data_dir,
            max_train=args.max_train,
            max_test=args.max_test,
            seed=args.seed,
            download=args.download_cifar,
        )
    except (FileNotFoundError, OSError, tarfile.TarError) as exc:
        if args.no_synthetic_fallback:
            raise
        print(str(exc))
        print("Using a deterministic synthetic CIFAR-like image dataset instead.")
        return make_synthetic_dataset(args.max_train, args.max_test, args.seed)


def run_all(args: argparse.Namespace) -> dict:
    ensure_dir(args.output_dir)
    start_time = time.time()
    summary: dict[str, object] = {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "output_dir": str(args.output_dir),
    }

    print("Running least squares linear regression demo...")
    summary["least_squares"] = run_least_squares_demo(args.output_dir, args.seed)

    print("Loading image dataset...")
    dataset = load_or_make_dataset(args)
    summary["dataset"] = {
        "name": dataset.name,
        "train_count": int(len(dataset.train_labels)),
        "test_count": int(len(dataset.test_labels)),
        "labels": dataset.label_names,
    }
    summary["contact_sheet"] = save_dataset_contact_sheet(dataset, args.output_dir)

    train_flat = flatten_images(dataset.train_images)
    test_flat = flatten_images(dataset.test_images)
    train_x, test_x, _ = center_features(train_flat, test_flat)

    print("Running KNN for different K values...")
    summary["knn"] = plot_knn_comparison(dataset, train_x, test_x, args.knn_k, args.output_dir)

    print("Training softmax linear classifier...")
    weights, bias, history = train_softmax_classifier(
        train_x=train_x,
        train_y=dataset.train_labels,
        test_x=test_x,
        test_y=dataset.test_labels,
        num_classes=len(dataset.label_names),
        steps=args.linear_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        reg=args.reg,
        seed=args.seed,
        use_momentum=True,
    )
    summary["linear_classifier"] = {
        "final_train_accuracy": history.train_acc[-1],
        "final_test_accuracy": history.test_acc[-1],
        "training_curves": plot_linear_training(history, args.output_dir),
        "template_figure": plot_linear_templates(weights, dataset.label_names, args.output_dir),
    }

    print("Drawing SGD versus momentum comparison...")
    summary["optimizer"] = plot_optimizer_comparison(args.output_dir, args.seed)

    print("Drawing loss calculation demo...")
    summary["loss_demo"] = plot_loss_calculation_demo(args.output_dir)
    summary["elapsed_seconds"] = round(time.time() - start_time, 3)

    save_json(args.output_dir / "summary.json", summary)
    return summary


def is_streamlit_runtime() -> bool:
    try:
        import streamlit as st

        runtime = getattr(st, "runtime", None)
        if runtime is not None and runtime.exists():
            return True
    except Exception:
        pass

    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        if get_script_run_ctx() is not None:
            return True
    except Exception:
        pass

    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx

        if get_script_run_ctx() is not None:
            return True
    except Exception:
        pass

    return any(key.startswith("STREAMLIT") for key in os.environ) and any(
        "streamlit" in arg.lower() for arg in sys.argv
    )


def streamlit_args(
    *,
    data_dir: Path,
    output_dir: Path,
    synthetic: bool,
    download_cifar: bool,
    max_train: int,
    max_test: int,
    k_values: list[int],
    linear_steps: int,
    batch_size: int,
    learning_rate: float,
    reg: float,
    seed: int,
) -> argparse.Namespace:
    return argparse.Namespace(
        data_dir=data_dir,
        output_dir=output_dir,
        download_cifar=download_cifar,
        synthetic=synthetic,
        no_synthetic_fallback=False,
        max_train=max_train,
        max_test=max_test,
        knn_k=k_values,
        linear_steps=linear_steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        reg=reg,
        seed=seed,
    )


def run_streamlit_app() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="CIFAR Linear Classifier Demo",
        page_icon="📊",
        layout="wide",
    )
    st.title("CIFAR 图像分类与优化可视化示例")
    st.caption(
        "Least Squares、KNN、线性分类器模板图像、SGD/Momentum 和不同 loss 计算过程。"
    )

    with st.sidebar:
        st.header("实验设置")
        source = st.radio(
            "数据来源",
            ["合成 CIFAR-like 数据", "尝试读取 data/cifar-10-batches-py"],
            index=0,
        )
        max_train = st.slider("训练样本数", 200, 3000, 500, step=100)
        max_test = st.slider("测试样本数", 50, 600, 120, step=50)
        linear_steps = st.slider("线性分类器训练步数", 100, 1000, 250, step=50)
        batch_size = st.slider("batch size", 50, 400, 128, step=10)
        learning_rate = st.slider("learning rate", 0.05, 0.60, 0.35, step=0.05)
        reg = st.select_slider("L2 正则", options=[0.0, 1e-5, 1e-4, 1e-3], value=1e-4)
        seed = st.number_input("随机种子", min_value=0, max_value=9999, value=42, step=1)
        k_text = st.text_input("KNN 的 K 值", value="1,3,5,7")
        download_cifar = st.checkbox("缺失时尝试下载 CIFAR-10", value=False)
        run_clicked = st.button("运行 / 更新图表", type="primary")

    try:
        k_values = parse_k_values(k_text)
    except argparse.ArgumentTypeError as exc:
        st.error(f"K 值设置有误：{exc}")
        return

    output_dir = Path(tempfile.gettempdir()) / "cifar_streamlit_outputs"
    args = streamlit_args(
        data_dir=Path("data"),
        output_dir=output_dir,
        synthetic=source.startswith("合成"),
        download_cifar=download_cifar,
        max_train=max_train,
        max_test=max_test,
        k_values=k_values,
        linear_steps=linear_steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        reg=reg,
        seed=int(seed),
    )

    should_run = run_clicked or "summary" not in st.session_state
    if should_run:
        with st.spinner("正在训练并生成图表..."):
            st.session_state.summary = run_all(args)

    summary = st.session_state.summary
    dataset = summary["dataset"]
    linear = summary["linear_classifier"]
    knn = summary["knn"]

    metric_cols = st.columns(4)
    metric_cols[0].metric("数据集", dataset["name"])
    metric_cols[1].metric("训练 / 测试", f"{dataset['train_count']} / {dataset['test_count']}")
    metric_cols[2].metric("线性分类器测试准确率", f"{linear['final_test_accuracy']:.3f}")
    best_k = max(knn["accuracies"], key=knn["accuracies"].get)
    metric_cols[3].metric("KNN 最佳 K", f"{best_k} ({knn['accuracies'][best_k]:.3f})")

    tabs = st.tabs(["回归", "KNN", "线性分类器", "优化器", "Loss", "数据样例"])
    with tabs[0]:
        st.image(summary["least_squares"]["figure"], use_container_width=True)
    with tabs[1]:
        st.image(knn["figure"], use_container_width=True)
        st.json(knn["accuracies"])
    with tabs[2]:
        col_a, col_b = st.columns(2)
        col_a.image(linear["training_curves"], caption="训练曲线", use_container_width=True)
        col_b.image(linear["template_figure"], caption="线性分类器模板图像", use_container_width=True)
    with tabs[3]:
        st.image(summary["optimizer"]["figure"], use_container_width=True)
        st.json(
            {
                "SGD final loss": summary["optimizer"]["sgd_final_loss"],
                "Momentum final loss": summary["optimizer"]["momentum_final_loss"],
            }
        )
    with tabs[4]:
        st.image(summary["loss_demo"]["figure"], use_container_width=True)
        st.json(
            {
                "cross_entropy": summary["loss_demo"]["cross_entropy"],
                "svm_hinge": summary["loss_demo"]["svm_hinge"],
                "mse_on_probabilities": summary["loss_demo"]["mse_on_probabilities"],
            }
        )
    with tabs[5]:
        st.image(summary["contact_sheet"], use_container_width=True)

    with st.expander("本地命令行运行方式"):
        st.code(
            "pip install -r requirements.txt\n"
            "python src/cifar_classification_demo.py --synthetic --max-train 800 --max-test 200 --linear-steps 300",
            language="powershell",
        )


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = run_all(args)
    print("\nDone. Generated files:")
    for key, value in summary.items():
        if isinstance(value, dict) and "figure" in value:
            print(f"- {key}: {value['figure']}")
    print(f"- summary: {args.output_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    if is_streamlit_runtime():
        run_streamlit_app()
    else:
        raise SystemExit(main())
