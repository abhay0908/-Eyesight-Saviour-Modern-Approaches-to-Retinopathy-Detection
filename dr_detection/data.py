"""Dataset loading, augmentation and class weighting."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf

from .config import GRADE_NAMES, Config

AUTOTUNE = tf.data.AUTOTUNE
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)


def count_per_class(folder: Path) -> dict[str, int]:
    """Number of images in each class sub-folder, in Keras (alphabetical) order."""
    folder = Path(folder)
    classes = sorted(d.name for d in folder.iterdir() if d.is_dir())
    return {c: len(list_images(folder / c)) for c in classes}


def load_split(folder: Path, cfg: Config, shuffle: bool) -> tf.data.Dataset:
    """Load an image folder as a batched dataset of (image, one-hot label).

    Images are kept in the 0-255 range: `tf.keras.applications.EfficientNetB0`
    normalises internally, so no extra rescaling is applied. The original
    notebook rescaled by 1/255 at train time but not at inference time, which
    is one reason its predictions were unreliable.
    """
    return tf.keras.utils.image_dataset_from_directory(
        folder,
        labels="inferred",
        label_mode="categorical",
        image_size=(cfg.img_size, cfg.img_size),
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        seed=cfg.seed,
    )


def build_augmentation() -> tf.keras.Sequential:
    """Augmentations that are safe for fundus photographs.

    Flips and rotations do not change the DR grade; brightness/contrast jitter
    helps with differing camera exposure across clinics.
    """
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.1, fill_mode="constant"),
            tf.keras.layers.RandomZoom(0.1, fill_mode="constant"),
            tf.keras.layers.RandomContrast(0.15),
            tf.keras.layers.RandomBrightness(0.1, value_range=(0, 255)),
        ],
        name="augmentation",
    )


def compute_class_weights(counts: dict[str, int]) -> dict[int, float]:
    """Inverse-frequency weights so rare grades are not ignored.

    DR datasets are heavily skewed toward "No DR"; without weighting the model
    learns to predict the majority class.
    """
    total = sum(counts.values())
    n_classes = len(counts)
    return {
        i: total / (n_classes * max(n, 1)) for i, (_, n) in enumerate(counts.items())
    }


def prepare_datasets(cfg: Config) -> tuple[tf.data.Dataset, tf.data.Dataset, list[str], dict[int, float] | None]:
    train_ds = load_split(cfg.train_dir, cfg, shuffle=True)
    val_ds = load_split(cfg.val_dir, cfg, shuffle=False)
    dir_names = list(train_ds.class_names)

    counts = count_per_class(cfg.train_dir)
    class_weights = compute_class_weights(counts) if cfg.use_class_weights else None

    train_ds = train_ds.cache().shuffle(1000, seed=cfg.seed).prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)
    return train_ds, val_ds, dir_names, class_weights


def resolve_display_names(dir_names: list[str], cfg: Config) -> list[str]:
    """Map dataset folder names (class1..class5, 0..4, ...) to grade names."""
    if len(dir_names) == len(cfg.class_names):
        return list(cfg.class_names)
    return list(dir_names)


def save_labels(path: Path, dir_names: list[str], display_names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"dir_names": dir_names, "display_names": display_names}, indent=2))


def load_labels(path: Path) -> list[str]:
    if Path(path).exists():
        return json.loads(Path(path).read_text())["display_names"]
    return list(GRADE_NAMES)


def load_image(path: Path, img_size: int) -> np.ndarray:
    """Load one image as a float32 array in 0-255 with a batch axis.

    Bilinear resizing matches both the training pipeline
    (`image_dataset_from_directory`) and the browser app, so CLI, notebook and
    web predictions agree. Keras' default here is nearest-neighbour.
    """
    img = tf.keras.utils.load_img(path, target_size=(img_size, img_size), interpolation="bilinear")
    arr = tf.keras.utils.img_to_array(img)
    return np.expand_dims(arr, axis=0)
