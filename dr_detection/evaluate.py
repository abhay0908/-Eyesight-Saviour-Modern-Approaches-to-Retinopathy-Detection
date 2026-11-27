"""Evaluation: accuracy, quadratic-weighted kappa, per-class report, confusion matrix."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix


def predict_dataset(model: tf.keras.Model, ds: tf.data.Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_true, y_prob = [], []
    for images, labels in ds:
        y_prob.append(model.predict(images, verbose=0))
        y_true.append(labels.numpy())
    y_prob = np.concatenate(y_prob)
    y_true = np.concatenate(y_true).argmax(axis=1)
    return y_true, y_prob.argmax(axis=1), y_prob


def plot_confusion_matrix(cm: np.ndarray, names: list[str], path: Path) -> None:
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names, cbar=False)
    plt.xlabel("Predicted grade")
    plt.ylabel("True grade")
    plt.title("Confusion matrix")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def evaluate_model(model: tf.keras.Model, ds: tf.data.Dataset, names: list[str], out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y_true, y_pred, _ = predict_dataset(model, ds)
    labels = list(range(len(names)))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plot_confusion_matrix(cm, names, out_dir / "confusion_matrix.png")

    report = classification_report(y_true, y_pred, labels=labels, target_names=names, output_dict=True, zero_division=0)
    (out_dir / "classification_report.txt").write_text(
        classification_report(y_true, y_pred, labels=labels, target_names=names, zero_division=0)
    )
    return {
        "n_samples": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        # Quadratic-weighted kappa is the standard metric for DR grading because
        # confusing grade 0 with grade 4 is far worse than grade 2 with grade 3.
        "quadratic_weighted_kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")) if len(set(y_true)) > 1 else None,
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "per_class_f1": {n: float(report[n]["f1-score"]) for n in names},
    }
