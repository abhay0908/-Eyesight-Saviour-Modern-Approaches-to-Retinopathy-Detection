"""EfficientNetB0 transfer-learning model."""
from __future__ import annotations

import tensorflow as tf

from .config import Config
from .data import build_augmentation


def build_model(cfg: Config, num_classes: int) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Return (full model, backbone).

    Uses the EfficientNetB0 bundled with TensorFlow instead of the third-party
    `efficientnet` pip package the notebook relied on. ImageNet weights are
    loaded and the backbone starts frozen; `unfreeze_top` opens it up later.
    """
    inputs = tf.keras.Input(shape=(cfg.img_size, cfg.img_size, 3), name="image")
    x = build_augmentation()(inputs)

    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", input_shape=(cfg.img_size, cfg.img_size, 3)
    )
    backbone.trainable = False

    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.BatchNormalization(name="head_bn")(x)
    x = tf.keras.layers.Dropout(cfg.dropout, name="head_dropout")(x)
    x = tf.keras.layers.Dense(256, activation="relu", name="head_dense")(x)
    x = tf.keras.layers.Dropout(cfg.dropout / 2, name="head_dropout2")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="grade")(x)

    model = tf.keras.Model(inputs, outputs, name="efficientnet_dr")
    return model, backbone


def compile_model(model: tf.keras.Model, lr: float, label_smoothing: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc", multi_label=False),
        ],
    )


def unfreeze_top(backbone: tf.keras.Model, n_layers: int) -> int:
    """Make the top `n_layers` of the backbone trainable, keeping BatchNorm frozen.

    Training BatchNorm statistics on a few hundred images destabilises the
    pretrained features. This is the most likely cause of the original
    notebook's validation accuracy falling to ~10% while training accuracy rose.
    """
    backbone.trainable = True
    cutoff = max(len(backbone.layers) - n_layers, 0)
    trainable = 0
    for i, layer in enumerate(backbone.layers):
        if i < cutoff or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True
            trainable += 1
    return trainable
