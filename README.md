# Hamma Trees: team ORB final submission

The final Kaggle submission is `submission/submission.csv`. It was produced by the bundle

```
bundle.zip   SHA-256  ac179d5e25247aab32a57b63a0c06db4a9dbb8c10573b196de21bd6acfda9ef6
```

| | |
|---|---|
| Public leaderboard (classification F1, ~14% of known photos) | 0.660 |
| Model loaded by `predict.sh` | 4,686,423 parameters (limit 5,000,000) |
| `train.sh` on a Kaggle Tesla T4 | 11.5 min, 1.58 GB peak GPU memory (limit 25 min / 6 GB) |
| `predict.sh` on a Kaggle Tesla T4 | 1.2 min for 2,048 photos (limit 20 min) |
| Reproducibility | shuffled ids and half of the ids give identical rows (checked: 1.0000) |

## 1. What is where

| Item asked for | Location |
|---|---|
| Original code + weights ZIP (the SHA-256 above) | Drive: `bundle.zip` (unchanged file) |
| Trained model and exact weights | inside `bundle.zip` → `weights/model.safetensors`, `weights/feature_bank.safetensors`; also unpacked in Drive `weights/` |
| Training code | `bundle/train.sh`, `bundle/src/hamma/train.py`, `frames.py`, `common.py` |
| Inference code (loads the weights, writes the submission) | `bundle/predict.sh`, `bundle/src/hamma/predict.py`, `common.py` |
| Final submission file | `submission/submission.csv` |

The code in `bundle/` here is byte-identical to the code inside `bundle.zip`.

```
bundle/
  train.sh               # training entry point (env: DATA_DIR, OUT_DIR, SEED)
  predict.sh             # inference entry point (env: DATA_DIR, TEST_CSV, WEIGHTS_DIR, OUT_CSV)
  config.json            # every hyper-parameter + the decision rules for label / unknown_score / similar
  base/SOURCE.txt        # pretrained files: Hugging Face repo, revision, URL, SHA-256
  base/*.safetensors     # (in bundle.zip only) the pretrained files exactly as downloaded
  weights/*.safetensors  # (in bundle.zip only) trained model + feature bank
  src/hamma/
    frames.py            # video -> frame extraction with PyAV
    common.py            # network, transforms, feature bank, decision components
    train.py             # training, distillation, feature bank, saving
    predict.py           # inference, one photo at a time
    cv.py                # open-set cross-validation (development only, not called by train.sh/predict.sh)
tools/fetch_base.py      # re-downloads base/ at the pinned revisions (only if base/ is missing)
docs/                    # challenge notes and the full experiment log
submission/submission.csv
```

## 2. Commands

Environment: Python 3.12 or 3.13, torch 2.11, torchvision 0.26, timm 1.0, safetensors, numpy, pandas, Pillow, scikit-learn, PyAV (`pip install av`). An NVIDIA GPU is expected (a CPU works for prediction, slowly). No network access is needed: every pretrained file is in `base/`.

```bash
unzip bundle.zip -d bundle && cd bundle

# training: writes weights/model.safetensors + weights/feature_bank.safetensors
DATA_DIR=/path/to/kaggle_dataset OUT_DIR=$PWD/weights SEED=0 bash train.sh

# inference: one row per id of TEST_CSV
DATA_DIR=/path/to/kaggle_dataset/test TEST_CSV=/path/to/kaggle_dataset/test.csv \
WEIGHTS_DIR=$PWD/weights OUT_CSV=$PWD/submission.csv bash predict.sh
```

- `DATA_DIR` for training is the competition folder (`train_videos/`, `train_videos.csv`).
- `DATA_DIR` for inference is the folder of test jpgs, or its parent.
- Running `predict.sh` with the shipped `weights/` on an NVIDIA GPU reproduces `submission/submission.csv`.
- If `base/*.safetensors` is missing (the git branch has only `SOURCE.txt`), run `python tools/fetch_base.py bundle` once. It downloads the exact revisions and checks their SHA-256.

## 3. Approach

**Data**
- 57 training videos, 10 species.
- Most videos are stored landscape, but the phone was held upright, so the content is rotated 90° in an inconsistent direction. Each frame is turned to portrait, and training adds a random 180° rotation, so the direction no longer matters.
- Every 4th frame is kept: 9,887 frames, cached as JPEG at 384 px (short side). Frames are decoded with PyAV only.

**Model (≤ 5M parameters at inference)**
- Student: `tf_efficientnet_b0.ns_jft_in1k` (timm, Noisy-Student JFT pretraining), plus a 10-class linear head initialised to zero.
- The stem and the first 5 blocks are frozen: they keep the pretrained BN statistics and generic features.
- Distillation head `Linear(1280,256)-GELU-Linear(256,1152)`: it learns to predict the L2-normalised embeddings of two frozen teachers, DINOv2-S (384-d) and SigLIP-B/16 (768-d), with a cosine loss (weight 1.0).
  - The teachers are used **only inside `train.sh`**. `predict.sh` never loads them.
  - The distillation head is part of the 4.69M parameters and gives a "teacher-like" feature space `t`.

**Training** (`config.json`)
- 6 epochs × 6,000 samples, batch 48, AdamW (lr 6e-4, head ×5, weight decay 0.02), warm-up + cosine, label smoothing 0.1, AMP.
- Class- and video-balanced sampling: every species, and every video within a species, weighs the same.
- Augmentations: random 180°, portrait RandomResizedCrop 320×240 (scale 0.15–1), flip, colour jitter, grayscale, blur, JPEG re-compression (q 35–95), random erasing. These narrow the gap between video frames and photos.

**Feature bank** (`weights/feature_bank.safetensors`; a `*bank*` file does not count toward the parameter limit)
- L2-normalised embeddings of all 9,887 training frames in 4 spaces:
  - `f`: penultimate, 1280-d
  - `m`: last block, 320-d
  - `e`: frozen block 4, 112-d
  - `t`: teacher-like, 1152-d
- Class prototypes are recomputed at load time on the CPU in float64, which makes them bit-exact.

**Inference** (each photo alone)
- EXIF orientation, short side resized to 288 (aspect kept, no crop), test-time augmentation = original + horizontal flip, fp32, deterministic cuDNN/cuBLAS.
- The three outputs come from the logits and the bank:
  - `label` = argmax of the softmax probabilities.
  - `unknown_score` = (1 − cosine to the nearest training frame in `f`) + (1 − cosine to the nearest class prototype in `e`).
  - `similar` = top 3 classes of z-score(prototype cosine in `m`) + z-score(prototype cosine in `t`).

  The `t` space mimics the large models that defined the official look-alikes.

**How the decision rules were chosen: open-set cross-validation** (`cv.py`)
- 5 splits. Each split holds out 2 species as "unseen" plus one video fold of the known species, and retrains the full recipe.
- Attribution look-alikes for the held-out species are computed the way the organisers describe: class-centroid similarity in 3 strong models (DINOv2-B, CLIP-B/16, ConvNeXt-B).
- A grid search over the combinations of components picks the rules above by the official formula.
- CV estimate (on video frames): F1 0.861, AUROC 0.966, attribution 0.674 → final 0.751.

## 4. Notes for reproduction

- **Determinism:** fixed seeds. At inference, one photo at a time, fp32, deterministic cuDNN/cuBLAS, and prototypes computed in float64 on the CPU. `predict.sh` gives the same CSV for shuffled ids and for any subset of ids.
- **Retraining:** a retrain on a different GPU gives slightly different weights (AMP and cuDNN training kernels are not bit-deterministic). Our CV spread across splits suggests the score stays well within the 0.06 tolerance.
- **Time guard:** `train.sh` stops early if 21 minutes would be exceeded, so it always finishes within the 25-minute limit. On a T4 it does not trigger (11.5 min).
- **No test data was used for training.** No external images, no hand labels; each photo is predicted on its own.
- **Teachers:** DINOv2-S and SigLIP-B/16 are public timm checkpoints (revisions in `base/SOURCE.txt`). They are used only as frozen targets during training.
- **Later experiments:** v4 (close-up crops, public 0.696) and v5/v6 are documented in `docs/EXPERIMENTS.md`. They were **not** the final submission; the selected final submission is this v3 bundle.
