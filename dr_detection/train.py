"""Two-phase training: frozen-backbone head training, then gentle fine-tuning.

Usage:
    python -m dr_detection.train --data-dir data --output-dir outputs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tensorflow as tf

from .config import Config
from .data import prepare_datasets, resolve_display_names, save_labels
from .evaluate import evaluate_model
from .model import build_model, compile_model, unfreeze_top


def _callbacks(cfg: Config, tag: str) -> list[tf.keras.callbacks.Callback]:
    return [
        tf.keras.callbacks.ModelCheckpoint(
            cfg.model_path, monitor="val_accuracy", save_best_only=True, verbose=0
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=cfg.early_stopping_patience, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
        tf.keras.callbacks.CSVLogger(cfg.output_dir / f"history_{tag}.csv"),
    ]


def train(cfg: Config) -> tf.keras.Model:
    tf.keras.utils.set_random_seed(cfg.seed)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, dir_names, class_weights = prepare_datasets(cfg)
    display_names = resolve_display_names(dir_names, cfg)
    save_labels(cfg.labels_path, dir_names, display_names)
    print(f"Classes ({len(dir_names)}): {dict(zip(dir_names, display_names))}")
    if class_weights:
        print("Class weights:", {k: round(v, 3) for k, v in class_weights.items()})

    model, backbone = build_model(cfg, num_classes=len(dir_names))

    # Phase 1: train only the head.
    compile_model(model, cfg.head_lr, cfg.label_smoothing)
    print(f"\n=== Phase 1: training head for up to {cfg.head_epochs} epochs ===")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.head_epochs,
        class_weight=class_weights,
        callbacks=_callbacks(cfg, "head"),
        shuffle=False,  # the tf.data pipeline already shuffles
        verbose=2,
    )

    # Phase 2: fine-tune the top of the backbone.
    if cfg.finetune_epochs > 0:
        n = unfreeze_top(backbone, cfg.finetune_layers)
        compile_model(model, cfg.finetune_lr, cfg.label_smoothing)
        print(f"\n=== Phase 2: fine-tuning {n} backbone layers for up to {cfg.finetune_epochs} epochs ===")
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=cfg.finetune_epochs,
            class_weight=class_weights,
            callbacks=_callbacks(cfg, "finetune"),
            verbose=2,
        )

    model.save(cfg.model_path)
    print(f"\nSaved model to {cfg.model_path}")

    metrics = evaluate_model(model, val_ds, display_names, cfg.output_dir)
    (cfg.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return model


def parse_args(argv: list[str] | None = None) -> Config:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data", help="folder containing train/ and validation/")
    p.add_argument("--train-dir", default=None)
    p.add_argument("--val-dir", default=None)
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--head-epochs", type=int, default=5)
    p.add_argument("--finetune-epochs", type=int, default=10)
    p.add_argument("--finetune-layers", type=int, default=40)
    p.add_argument("--no-class-weights", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    return Config(
        data_dir=Path(a.data_dir),
        train_dir=a.train_dir,
        val_dir=a.val_dir,
        output_dir=Path(a.output_dir),
        img_size=a.img_size,
        batch_size=a.batch_size,
        head_epochs=a.head_epochs,
        finetune_epochs=a.finetune_epochs,
        finetune_layers=a.finetune_layers,
        use_class_weights=not a.no_class_weights,
        seed=a.seed,
    )


if __name__ == "__main__":
    train(parse_args())
