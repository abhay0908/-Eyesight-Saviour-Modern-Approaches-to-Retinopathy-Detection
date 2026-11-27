"""Central configuration. Everything the notebook hard-coded lives here."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Human-readable names for the five International Clinical DR severity grades.
# Directory names in the dataset are sorted alphabetically by Keras, so
# `class1..class5` (or `0..4`) map onto these in order.
GRADE_NAMES: list[str] = [
    "No DR",
    "Mild NPDR",
    "Moderate NPDR",
    "Severe NPDR",
    "Proliferative DR",
]


@dataclass
class Config:
    data_dir: Path = Path("data")
    train_dir: Path | None = None
    val_dir: Path | None = None
    output_dir: Path = Path("outputs")

    img_size: int = 224
    batch_size: int = 32
    seed: int = 42

    # Phase 1: frozen backbone, train only the classification head.
    head_epochs: int = 5
    head_lr: float = 1e-3
    # Phase 2: unfreeze the top of the backbone and fine-tune with a small LR.
    finetune_epochs: int = 10
    finetune_lr: float = 1e-5
    finetune_layers: int = 40  # how many backbone layers (from the top) to unfreeze

    dropout: float = 0.4
    label_smoothing: float = 0.05
    use_class_weights: bool = True
    early_stopping_patience: int = 4

    class_names: list[str] = field(default_factory=lambda: list(GRADE_NAMES))

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.output_dir = Path(self.output_dir)
        self.train_dir = Path(self.train_dir) if self.train_dir else self.data_dir / "train"
        self.val_dir = Path(self.val_dir) if self.val_dir else self.data_dir / "validation"

    @property
    def model_path(self) -> Path:
        return self.output_dir / "efficientnet_dr.keras"

    @property
    def labels_path(self) -> Path:
        return self.output_dir / "class_names.json"
