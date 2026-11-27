# Eyesight Saviour: Modern Approaches to Retinopathy Detection

Repository: https://github.com/abhay0908/-Eyesight-Saviour-Modern-Approaches-to-Retinopathy-Detection

Deep-learning classifier that grades retinal fundus photographs into the five
International Clinical Diabetic Retinopathy (DR) severity levels using an
ImageNet-pretrained **EfficientNetB0** backbone and TensorFlow/Keras.

| Label | Grade | Clinical meaning |
|---|---|---|
| 0 | No DR | Healthy retina |
| 1 | Mild NPDR | Microaneurysms only |
| 2 | Moderate NPDR | More than microaneurysms, less than severe |
| 3 | Severe NPDR | Extensive haemorrhages, venous beading, IRMA |
| 4 | Proliferative DR | Neovascularisation and/or vitreous haemorrhage |

Diabetic retinopathy is a leading cause of preventable blindness. Automated grading
of fundus images can triage patients so that specialists see the eyes that need
attention first.

> This project is a student/research prototype. It is **not** a medical device and
> must not be used for clinical decisions.

---

## Repository layout

```
.
├── project.ipynb            # First Colab prototype (kept for reference)
├── project_improved.ipynb   # Clean, runnable walk-through built on dr_detection/
├── docs/                    # Static web app (GitHub Pages): TensorFlow.js in-browser inference
│   ├── index.html, app.js, style.css
│   └── model/               #   exported TF.js model + meta.json (from export_web)
├── dr_detection/            # Reusable package
│   ├── config.py            #   paths, hyper-parameters, grade names
│   ├── data.py              #   dataset loading, augmentation, class weights
│   ├── model.py             #   EfficientNetB0 model, freeze/unfreeze helpers
│   ├── train.py             #   two-phase training CLI
│   ├── evaluate.py          #   accuracy, quadratic-weighted kappa, confusion matrix
│   ├── predict.py           #   single-image / folder prediction CLI
│   └── export_web.py        #   Keras -> TensorFlow.js export for docs/
├── presentation/            # 15-slide walkthrough deck (.pptx + .pdf) with speaker notes
├── requirements.txt
└── README.md
```

## Dataset

The code expects one folder per class, the layout `ImageDataGenerator` and
`image_dataset_from_directory` both understand:

```
data/
├── train/
│   ├── class1/   *.jpeg   (No DR)
│   ├── class2/            (Mild)
│   ├── class3/            (Moderate)
│   ├── class4/            (Severe)
│   └── class5/            (Proliferative)
└── validation/
    └── class1 … class5/
```

Folder names are sorted alphabetically and mapped onto the five grades in order,
so `0..4` or `class1..class5` both work. Suitable public sources are the Kaggle
[APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection)
and [Diabetic Retinopathy Detection (2015)](https://www.kaggle.com/c/diabetic-retinopathy-detection)
competitions; both ship a CSV of labels that you can use to sort images into folders.

The first experiments used 540 training and 540 validation images kept on
Google Drive. Those images are not part of this repository.

## Try the web app locally

```bash
python -m http.server 8787 --directory docs
```
Open http://localhost:8787, wait for the status pill to say **Model ready**, then drag
the images from `samples/synthetic/` onto the drop zone (or any fundus photo).

## Quick start

```bash
# 1. Environment (Python 3.10 - 3.12). Use tensorflow-cpu if you have no GPU.
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Train (two-phase transfer learning, saves to outputs/)
python -m dr_detection.train --data-dir data --output-dir outputs

# 3. Predict
python -m dr_detection.predict --model outputs/efficientnet_dr.keras path/to/fundus.jpg
python -m dr_detection.predict --model outputs/efficientnet_dr.keras data/validation \
       --csv results.csv --chart distribution.png
```

Or open `project_improved.ipynb` in Jupyter and run all cells. The notebook reads
`DR_DATA_DIR`, `DR_OUTPUT_DIR`, `DR_IMG_SIZE`, `DR_HEAD_EPOCHS` and
`DR_FINETUNE_EPOCHS` from the environment so it can be executed headlessly:

```bash
DR_DATA_DIR=data jupyter nbconvert --to notebook --execute project_improved.ipynb
```

### Training options

| Flag | Default | Purpose |
|---|---|---|
| `--img-size` | 224 | Input resolution (EfficientNetB0 native) |
| `--batch-size` | 32 | |
| `--head-epochs` | 5 | Phase 1: frozen backbone, train the head |
| `--finetune-epochs` | 10 | Phase 2: unfreeze top layers, small learning rate |
| `--finetune-layers` | 40 | How many backbone layers to unfreeze |
| `--no-class-weights` | off | Disable inverse-frequency class weighting |

### Outputs

`outputs/` will contain the best model (`efficientnet_dr.keras`), `class_names.json`,
per-epoch `history_*.csv`, `metrics.json`, `classification_report.txt` and
`confusion_matrix.png`.

## Web app (free hosting on GitHub Pages)

The `docs/` folder is a complete static site. The Keras model is converted to
TensorFlow.js and classified **in the visitor's browser**, so there is no server
to pay for and fundus photos never leave the device.

Features: drag-and-drop, file picker or clipboard paste; several images at once;
colour-coded grade badge, severity slider and per-grade probability bars;
summary counts and CSV download; dark mode; works on phones.

### Deploy

1. Train a model (see Quick start), then export it:
   ```bash
   python -m dr_detection.export_web --model outputs/efficientnet_dr.keras --out docs/model
   ```
   This writes `model.json`, three ~3 MB weight shards (float16) and `meta.json`.
2. Commit and push `docs/`.
3. On GitHub: **Settings → Pages → Build and deployment → Source: Deploy from a branch**,
   branch `main`, folder `/docs`. Save.
4. After a minute the app is live at `https://abhay0908.github.io/-Eyesight-Saviour-Modern-Approaches-to-Retinopathy-Detection/`.

Any other static host works the same way (Netlify, Vercel, Cloudflare Pages,
Hugging Face static Space): point it at the `docs/` folder.

To preview locally:
```bash
python -m http.server 8787 --directory docs   # then open http://localhost:8787
```

> The model currently committed in `docs/model/` was trained on **synthetic
> placeholder images** to prove the pipeline. Its predictions on real fundus
> photographs are meaningless until you re-export after training on real data.
> The status bar in the app shows the note stored in `meta.json`, so visitors
> can tell which weights are deployed.

## Method

1. **Backbone.** EfficientNetB0 from `tf.keras.applications` with ImageNet weights.
   It normalises inputs internally, so images are fed in the raw 0-255 range.
2. **Augmentation.** Horizontal/vertical flips, small rotations and zooms, and
   brightness/contrast jitter. None of these change the DR grade, and they make
   the model robust to different fundus cameras.
3. **Head.** Global average pooling, BatchNorm, dropout, a 256-unit dense layer,
   dropout, softmax over 5 grades. Label smoothing of 0.05 is applied to the loss.
4. **Two-phase training.** The head is trained first with the backbone frozen;
   then the top 40 backbone layers are unfrozen (BatchNorm stays frozen) and the
   network is fine-tuned at a learning rate of 1e-5. Early stopping and
   learning-rate reduction on plateau guard against over-fitting.
5. **Class weights.** DR datasets are dominated by healthy eyes; inverse-frequency
   weights keep the minority grades from being ignored.
6. **Metrics.** Accuracy, macro F1, per-class F1 and **quadratic-weighted kappa**,
   the standard metric for DR grading because it penalises mistakes between
   distant grades more than between neighbouring ones.

## What changed from the first prototype

The first prototype in `project.ipynb` reached ~70% training accuracy but validation
accuracy fell from 20% to ~10% over 7 epochs, which is worse than random guessing.
The rewrite fixes the causes:

| Problem in the prototype | Fix |
|---|---|
| Whole backbone trainable from epoch 1 at LR 1e-3 on 540 images; BatchNorm statistics were destroyed | Frozen backbone first, then fine-tune the top only, BatchNorm kept frozen, LR 1e-5 |
| Training images rescaled by 1/255 but inference used `efficientnet.preprocess_input` on 0-255 images | One consistent pipeline; the model normalises internally |
| No validation-based early stopping or checkpointing, final (worst) epoch saved | `EarlyStopping(restore_best_weights)`, `ModelCheckpoint(save_best_only)` |
| Only accuracy reported | Confusion matrix, per-class report, quadratic-weighted kappa |
| Class imbalance ignored | Inverse-frequency class weights |
| Hard-coded Google Drive paths, `google.colab` imports, Colab-only `files.download` | Configurable paths via CLI flags or environment variables, runs anywhere |
| Third-party `efficientnet` pip package with deprecated `lr=` argument | Built-in `tf.keras.applications.EfficientNetB0` |
| Inference code copy-pasted five times, one cell per class folder | Single `predict_folder` function that also reports accuracy when labels are present |
| Legacy `.h5` model format | Native `.keras` format plus a `class_names.json` label map |

## Verifying the pipeline without the dataset

The code was smoke-tested end to end on a tiny synthetic 5-class image set
(CPU only, 1-2 epochs per phase). That confirms the training, evaluation,
notebook, prediction CLI, TF.js export and the web app all run, and that the
in-browser prediction agrees with the Python model to within ~0.01 probability.
It says nothing about real accuracy, which requires the fundus dataset and
ideally a GPU.

## Presentation

`presentation/Eyesight_Saviour.pptx` (and the same deck as PDF) walks a
non-specialist through the problem, the five grades, the model, what went wrong
in the first prototype, how the model is scored, the web app and the roadmap.
Every slide has speaker notes. Update the status slide with real metrics once
the model is trained on real data.

## Ideas for further improvement

- Train at higher resolution (EfficientNetB3/B4 at 300-380 px) once a GPU is available.
- Use ordinal regression (predict a continuous grade, then threshold) instead of
  plain softmax, which usually raises quadratic-weighted kappa.
- Ben Graham style preprocessing: crop the circular fundus and subtract a Gaussian
  blur to normalise lighting.
- Test-time augmentation and k-fold cross-validation for more stable estimates.
- Grad-CAM heat maps to show which lesions drive each prediction.

## Licence

MIT. See `LICENSE`.
