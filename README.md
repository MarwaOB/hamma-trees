# Hamma Trees: team ORB final submission

The selected final Kaggle submission is `submission/submission.csv`. Its description holds the SHA-256 of the code + weights bundle that produced it:

```
bundle_A_288_384.zip   SHA-256  643a6c741fc9920c2ea340a7cf1c7eed255716a086ccc2273bca1dc752a5c46f
```

| | |
|---|---|
| Public leaderboard (classification F1, ~14% of known photos) | **0.70739** |
| Model loaded by `predict.sh` | 4,686,423 parameters (limit 5,000,000) |
| `train.sh` on a Kaggle Tesla T4 | 18.0 min, 1.62 GB peak GPU memory (limit 25 min) |
| `predict.sh` on a Kaggle Tesla T4 | 1.9 min for 2,048 photos (limit 20 min) |
| Reproducibility | shuffled ids and half of the ids give identical rows (checked: 1.0000) |

All of these numbers are printed in the outputs of `notebooks/final_notebook.ipynb`, the Kaggle notebook that produced the submission.

## 0. Important: the original bundle ZIP

The ZIP with SHA-256 `643a6c74…c46f` was created inside the Kaggle session that ran `notebooks/final_notebook.ipynb`. It could not be downloaded: the session ended before the download, and Kaggle deleted its working directory, so the file is gone. We cannot rebuild a file with the same SHA-256, for two reasons:
- GPU training is not bit-exact.
- A ZIP stores file timestamps.

What we can provide, and how each item can be checked:

| Item | Status | Where |
|---|---|---|
| Exact code of the bundle | **exact**: the notebook builds it from commit `744bfd5` of this repo + `reconstruction/patch_v6.py`. The patch is byte-identical to the cell in the notebook. | `bundle/` |
| Exact configuration and decision rules | **exact** | `bundle/config.json` |
| Pretrained files | **exact**: pinned revisions + SHA-256, identical to the notebook output | `bundle/base/SOURCE.txt`, `tools/fetch_base_pinned.py` |
| Proof of the original SHA-256 and the run | notebook saved with all its outputs (training log, timings, reproducibility checks, SHA-256 of each variant) | `notebooks/final_notebook.ipynb` |
| Submitted predictions | **exact** (the file that was submitted) | `submission/submission.csv` |
| Trained weights | **retrained** with the same code, seed and data by `notebooks/final_rerun.ipynb` (variant A only). This bundle has a **new** SHA-256, given in `RERUN_SHA256.txt` on the Drive. | Drive: `bundle_rerun_A_288_384.zip` |

The organisers retrain the bundle anyway, with a tolerance of about 0.06. The rerun bundle is the same recipe, so it should fall well within that tolerance.

## 1. What is where

| Item asked for | Location |
|---|---|
| Trained model and weights | Drive: `bundle_rerun_A_288_384.zip` → `weights/model.safetensors`, `weights/feature_bank.safetensors` (see section 0) |
| Training code | `bundle/train.sh`, `bundle/src/hamma/train.py`, `frames.py`, `common.py` |
| Inference code (loads the weights, writes the submission) | `bundle/predict.sh`, `bundle/src/hamma/predict.py`, `common.py` |
| Code + weights ZIP with the SHA-256 of the submission description | lost (see section 0); its SHA-256 is printed in `notebooks/final_notebook.ipynb` |
| Final submission file | `submission/submission.csv` |

```
bundle/
  train.sh               # training entry point (env: DATA_DIR, OUT_DIR, SEED)
  predict.sh             # inference entry point (env: DATA_DIR, TEST_CSV, WEIGHTS_DIR, OUT_CSV)
  config.json            # every hyper-parameter + the decision rules for label / unknown_score / similar
  base/SOURCE.txt        # pretrained files: Hugging Face repo, revision, URL, SHA-256
  src/hamma/
    frames.py            # video -> frame extraction with PyAV
    common.py            # network, multi-scale transforms, feature bank, decision components
    train.py             # LP warm-up, fine-tuning with distillation, feature bank, saving
    predict.py           # inference, one photo at a time
    rebank.py            # notebook only: rebuilds the bank of trained weights at other test scales
    cv.py                # open-set cross-validation (development only; not run for this submission)
reconstruction/patch_v6.py   # the patch the notebook applies to commit 744bfd5 (gives bundle/)
notebooks/final_notebook.ipynb  # the Kaggle notebook that produced the submission, with outputs
notebooks/final_rerun.ipynb     # the same notebook, variant A only, used for the rerun bundle
tools/fetch_base_pinned.py  # downloads base/*.safetensors from the pinned URLs in SOURCE.txt and checks SHA-256
tools/fetch_base.py      # what the notebook ran: downloads the latest revisions and rewrites SOURCE.txt
docs/                    # challenge notes and the full experiment log
submission/submission.csv
```

## 2. Commands

**Environment:**
- Python 3.12 or 3.13, torch 2.11, torchvision 0.26, timm 1.0, safetensors, numpy, pandas, Pillow, scikit-learn, PyAV (`pip install av`).
- An NVIDIA GPU is expected. A CPU works for prediction, but slowly.

```bash
cd bundle
python ../tools/fetch_base_pinned.py .   # once: base/*.safetensors (already inside the Drive zip)

# training: writes weights/model.safetensors + weights/feature_bank.safetensors
DATA_DIR=/path/to/kaggle_dataset OUT_DIR=$PWD/weights SEED=0 bash train.sh

# inference: one row per id of TEST_CSV
DATA_DIR=/path/to/kaggle_dataset/test TEST_CSV=/path/to/kaggle_dataset/test.csv \
WEIGHTS_DIR=$PWD/weights OUT_CSV=$PWD/submission.csv bash predict.sh
```

With the Drive bundle there is nothing to fetch: `unzip bundle_rerun_A_288_384.zip -d bundle && cd bundle`, then run the same two commands.

To rebuild `bundle/` from scratch, exactly as the notebook does:

```bash
git clone https://github.com/MarwaOB/hamma-trees.git && cd hamma-trees && git checkout 744bfd5
python /path/to/reconstruction/patch_v6.py bundle   # "v6 patch applied: 19 edits + rebank.py + config"
python /path/to/tools/fetch_base_pinned.py bundle
```

Commit `744bfd5` stores an older `base/SOURCE.txt` that lists only the student. In the notebook, `fetch_base.py` rewrote it with all three models, at the revisions shown in its output. `bundle/base/SOURCE.txt` here is that rewritten file, which is what the ZIP contained.

On Kaggle, `notebooks/final_notebook.ipynb` runs everything end to end: code, pretrained files, train, predict, the checks and the ZIP + SHA-256. Use a T4 GPU with Internet on.

## 3. Approach

**Problem:**
- The training data is 57 videos of 10 tree species, filmed around trunks and up into distant canopies.
- The test data is phone photos, mostly close-ups of leaves and bark.
- The main difficulty is this gap between video frames and photos.

**Data**
- Each frame is turned to portrait. Training adds a random 180° rotation, because the videos are rotated in an inconsistent direction.
- Every 4th frame is kept and cached as JPEG at 768 px (short side). The large cache keeps leaf detail for close-up crops.

**Model (≤ 5M parameters at inference)**
- Student: `tf_efficientnet_b0.ns_jft_in1k` (timm, Noisy-Student JFT pretraining) with a 10-class linear head.
- The stem and the first 5 blocks are frozen; they keep their pretrained BN statistics.
- Distillation head `Linear(1280,256)-GELU-Linear(256,1152)`:
  - It learns to predict the L2-normalised embeddings of two frozen teachers, DINOv2-S and SigLIP-B/16, with a cosine loss. This gives a teacher-like feature space `t`.
  - The teachers are used **only inside `train.sh`**. `predict.sh` never loads them.

**Training** (`config.json`)
1. **LP warm-up (LP-FT):** 1 epoch (125 steps) trains only the heads on frozen features, with lr 2e-3, so fine-tuning starts from a fitted head and distorts the pretrained features less.
2. **Fine-tuning:**
   - 6 epochs × 6,000 samples, batch 48, AdamW (lr 3e-4, head ×5, weight decay 0.02), warm-up + cosine, label smoothing 0.1, AMP.
   - Sampling is class- and video-balanced.
3. **Augmentations:**
   - Half the crops are photo-like close-ups covering 2–15% of the frame. The other half are portrait RandomResizedCrop 320×240 (scale 0.15–1).
   - Plus flip, colour jitter, grayscale, blur, JPEG re-compression and random erasing.
4. A time guard stops training before 19 minutes, so `train.sh` always ends within the 25-minute limit.

**Feature bank** (`weights/feature_bank.safetensors`; a `*bank*` file does not count toward the parameter limit)
- **Class-balanced:** 300 frames per class, spread evenly over each class's videos, so no class gets more bank entries than another.
- **Photo domain:** each bank frame also adds 2 photo-like close-ups (3:4 crop covering 3–15%, re-JPEG'd, fixed seeds). The test photos are close-ups, so the bank holds the same kind of image.
- Embedded in 4 spaces (`f` penultimate, `m` last block, `e` frozen block 4, `t` teacher-like), with the same multi-scale TTA as the test photos.
- Class prototypes are recomputed at load time on the CPU in float64, which makes them bit-exact.

**Inference** (each photo alone)
- EXIF orientation is applied. Each photo is embedded at short sides **288 and 384** (multi-scale TTA), with a horizontal flip at each scale, and the results are averaged. Runs in fp32 with deterministic cuDNN/cuBLAS.
- The three outputs come from the logits and the bank:

| Output | How it is computed |
|---|---|
| `label` | argmax of softmax probability + best cosine match to the bank in `f` |
| `unknown_score` | low max-softmax confidence + distance to the nearest bank entry in `m` |
| `similar` | top-3 classes of z-score(prototype cosine in `m`) + z-score(prototype cosine in `t`); `t` mimics the large models that define the official look-alikes |

**How the decision rules were chosen:** open-set cross-validation (`cv.py`).
- Each of 5 splits holds out 2 species as "unseen" plus one video fold, and scores frames and photo-like close-ups by the official formula.
- The rules above were chosen this way in an earlier run (v4); see `docs/EXPERIMENTS.md`.
- The final notebook ran with `RUN_CV = False`, so it kept these rules.

## 4. Notes for reproduction

- **Determinism:**
  - Seed 0. At inference: one photo at a time, fp32, deterministic cuDNN/cuBLAS (`CUBLAS_WORKSPACE_CONFIG=:4096:8` in `predict.sh`), and prototypes in float64 on the CPU.
  - For fixed weights, `predict.sh` gives the same CSV for shuffled ids and for any subset of ids.
  - Retraining gives slightly different weights, because AMP and cuDNN training kernels are not bit-deterministic. That is why the rerun bundle has a different SHA-256.
- **Variants in the notebook:**
  - The notebook trained once, then rebuilt the bank at other test scales with `rebank.py`. Only the scales differ, never the weights.
  - The submitted variant is **A** (scales 288 + 384, the `config.json` default).
  - The others, B (288) and C (192 + 256), were not submitted as final.
- **No test data was used for training.** No external images, no hand labels; each photo is predicted on its own.
- **Teachers:** DINOv2-S and SigLIP-B/16 are public timm checkpoints (revisions in `base/SOURCE.txt`), used only as frozen training targets.
- **History:** earlier versions v1 (public 0.648), v3 (0.660) and v4 (0.696) are in `docs/EXPERIMENTS.md`.
