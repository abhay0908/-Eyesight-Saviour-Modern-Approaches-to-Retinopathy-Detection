"""Predict DR grade for a single image or every image in a folder.

Usage:
    python -m dr_detection.predict --model outputs/efficientnet_dr.keras path/to/image.jpg
    python -m dr_detection.predict --model outputs/efficientnet_dr.keras path/to/folder --csv results.csv

If the folder is organised into class sub-folders, accuracy is reported too.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from .data import list_images, load_image, load_labels


def predict_image(model: tf.keras.Model, path: Path, names: list[str], img_size: int) -> dict:
    probs = model.predict(load_image(path, img_size), verbose=0)[0]
    idx = int(np.argmax(probs))
    row = {"image": str(path), "predicted_class": names[idx], "confidence": float(probs[idx])}
    row.update({f"p_{n}": float(p) for n, p in zip(names, probs)})
    return row


def predict_folder(model: tf.keras.Model, folder: Path, names: list[str], img_size: int) -> pd.DataFrame:
    folder = Path(folder)
    subdirs = sorted(d for d in folder.iterdir() if d.is_dir())
    rows = []
    if subdirs:  # class-organised folder: keep the true label for accuracy
        for i, sub in enumerate(subdirs):
            true_name = names[i] if len(subdirs) == len(names) else sub.name
            for img in list_images(sub):
                rows.append({**predict_image(model, img, names, img_size), "true_class": true_name})
    else:
        rows = [predict_image(model, img, names, img_size) for img in list_images(folder)]
    return pd.DataFrame(rows)


def plot_distribution(df: pd.DataFrame, names: list[str], path: Path) -> None:
    counts = df["predicted_class"].value_counts().reindex(names, fill_value=0)
    plt.figure(figsize=(8, 4.5))
    plt.bar(counts.index, counts.values, color="#4c72b0")
    plt.ylabel("Images")
    plt.title("Predicted grade distribution")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path", help="image file or folder of images")
    p.add_argument("--model", default="outputs/efficientnet_dr.keras")
    p.add_argument("--labels", default=None, help="class_names.json (defaults to next to the model)")
    p.add_argument("--csv", default=None, help="where to write per-image results")
    p.add_argument("--chart", default=None, help="where to save the distribution bar chart")
    a = p.parse_args(argv)

    model = tf.keras.models.load_model(a.model)
    img_size = model.input_shape[1]
    labels_path = Path(a.labels) if a.labels else Path(a.model).parent / "class_names.json"
    names = load_labels(labels_path)

    target = Path(a.path)
    if target.is_file():
        row = predict_image(model, target, names, img_size)
        print(f"{target.name}: {row['predicted_class']} (confidence {row['confidence']:.2%})")
        return

    df = predict_folder(model, target, names, img_size)
    if df.empty:
        print(f"No images found under {target}")
        return
    print(df["predicted_class"].value_counts().to_string())
    if "true_class" in df:
        acc = (df["true_class"] == df["predicted_class"]).mean()
        print(f"\nAccuracy on {len(df)} labelled images: {acc:.2%}")
    if a.csv:
        df.to_csv(a.csv, index=False)
        print(f"Wrote {a.csv}")
    if a.chart:
        plot_distribution(df, names, Path(a.chart))
        print(f"Wrote {a.chart}")


if __name__ == "__main__":
    main()
