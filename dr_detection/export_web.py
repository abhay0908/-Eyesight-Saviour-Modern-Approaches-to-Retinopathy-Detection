"""Export the trained Keras model to TensorFlow.js for the static web app.

Usage:
    python -m dr_detection.export_web --model outputs/efficientnet_dr.keras --out docs/model

The result is a TF.js *graph model* (model.json + weight shards, float16 quantised)
plus a meta.json with the class names and input size. Copy or commit `docs/` and
serve it from GitHub Pages or any static host.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import tempfile
import types
from pathlib import Path

import tensorflow as tf

from .data import load_labels

# tensorflowjs imports tensorflow_decision_forests unconditionally, and that package
# needs a protobuf version TensorFlow 2.19 does not allow. We never convert forests,
# so a stub module is enough.
sys.modules.setdefault("tensorflow_decision_forests", types.ModuleType("tensorflow_decision_forests"))
import tensorflowjs as tfjs  # noqa: E402


def inference_model(model: tf.keras.Model) -> tf.keras.Model:
    """Rebuild the model without the augmentation block.

    Random flip/rotation layers are no-ops at inference time but add ops the
    browser does not need. The training model is a linear chain:
    Input -> augmentation -> backbone -> head..., so we replay every layer after
    the augmentation block on a fresh input, sharing the trained weights.
    """
    names = [l.name for l in model.layers]
    start = names.index("augmentation") + 1 if "augmentation" in names else 1
    inputs = tf.keras.Input(shape=model.input_shape[1:], name="image")
    x = inputs
    for layer in model.layers[start:]:
        x = layer(x, training=False) if isinstance(layer, tf.keras.Model) else layer(x)
    return tf.keras.Model(inputs, x, name="efficientnet_dr_inference")


def export(model_path: Path, out_dir: Path, labels_path: Path | None, note: str | None) -> None:
    model = tf.keras.models.load_model(model_path)
    infer = inference_model(model)
    img_size = int(infer.input_shape[1])
    names = load_labels(labels_path or model_path.parent / "class_names.json")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    with tempfile.TemporaryDirectory() as tmp:
        saved = Path(tmp) / "saved_model"
        infer.export(str(saved))
        tfjs.converters.convert_tf_saved_model(
            str(saved),
            str(out_dir),
            quantization_dtype_map={"float16": "*"},
            skip_op_check=False,
        )

    meta = {
        "classes": names,
        "imgSize": img_size,
        "inputRange": "0-255",
        "architecture": "EfficientNetB0",
        "exportedAt": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "note": note or "",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    size_mb = sum(p.stat().st_size for p in out_dir.iterdir()) / 1e6
    print(f"Exported to {out_dir} ({size_mb:.1f} MB): {sorted(p.name for p in out_dir.iterdir())}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="outputs/efficientnet_dr.keras")
    p.add_argument("--labels", default=None, help="class_names.json (defaults to next to the model)")
    p.add_argument("--out", default="docs/model")
    p.add_argument("--note", default=None, help="short note shown in the web app status bar")
    a = p.parse_args(argv)
    export(Path(a.model), Path(a.out), Path(a.labels) if a.labels else None, a.note)


if __name__ == "__main__":
    main()
