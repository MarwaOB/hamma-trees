# ETC EXAI – Hamma Trees

Learn 10 tree species of the Jardin d'Essai du Hamma (Algiers) from **videos**, then answer three questions about each **test photo**:

1. **Which** of the 10 known species is it? → `label`
2. **How likely** is it a species we never saw in training? → `unknown_score`
3. **Which 3** known species does it look most like? → `similar`

Timeline: opened ~3 h before this note, closes in about a day. Short sprint: get a baseline in early, then improve it.

---

## 1. The data

| Path | Content |
|---|---|
| `train_videos/<video_id>.mp4` | 57 videos, H.264, 1080 px short side, no audio |
| `train_videos.csv` | `video_id, label, frames, width, height, cv_fold` |
| `test/<id>.jpg` | 2,048 photos, JPEG, 600 px short side |
| `test.csv` | `id` |
| `classes.csv` | `label, species, synonym_or_accepted_name, common_name` (label 0 = *Magnolia grandiflora*) |
| `sample_submission.csv` | submission format |

Total: about 2.74 GB, 2,109 files. File names are random. Labels 0-9 are in no particular order.

Things to keep in mind:
- **Domain gap:** training data is video frames that were JPEGs, re-encoded to H.264 at a nominal 30 fps. Test data is still photos at 600 px. Train with augmentations that close this gap: resize to about 600 px, random crops, JPEG re-compression, colour jitter, blur.
- **One tree per species (mostly).** Most species come from one individual tree. So "unknown species" in practice also means "a tree we have never seen".
- **Single season:** everything was filmed on 22-23 June 2025.
- Caryota, Dracaena and Magnolia have one test session each, so they only appear on the **private** leaderboard.
- Some test photos show **unseen species**. Nobody tells us how many photos or how many species.

### Local layout (suggested)
```
HAMMA/
  CHALLENGE.md
  data/kaggle_dataset/        # copied from the flash disk, never shipped in the bundle
    train_videos/ test/ train_videos.csv test.csv classes.csv sample_submission.csv
  bundle/                     # what we hand in (see §4)
  scratch/                    # experiments, notebooks, cached frames
```
> The data is mostly `.mp4` and `.jpg`, which are already compressed, so zipping it saves almost no space. Copying the folder straight off the flash disk is usually faster than zip + unzip.

---

## 2. Submission and scoring

CSV, one row per test photo:

| Column | Value |
|---|---|
| `id` | photo id |
| `label` | integer 0-9 on **every** row, even rows we think are unknown |
| `unknown_score` | any finite float, higher = more likely unseen |
| `similar` | 3 **distinct** labels separated by spaces, most similar first, e.g. `4 7 1` |

| Metric | Computed on | Constant answer gets |
|---|---|---|
| **Classification**: macro-F1 over the 10 species | known-species photos | – |
| **Detection**: AUROC of `unknown_score` | all photos | 0.5 |
| **Attribution**: does `similar` for an unseen-species photo point to *that* species' look-alikes? (rank weights 1/log2(rank+1), like nDCG) | unseen-species photos | 0.5 |

**Final = 0.5 × F1 + 0.25 × (2·AUROC − 1) + 0.25 × (2·Attr − 1)**

What the formula means:
- Classification is half the score. Detection and attribution are each worth 0.25, but only for the part above chance. AUROC 0.80 adds 0.15; attribution 0.70 adds 0.10.
- The **public leaderboard shows classification only**, on part of the known photos. Detection and attribution are entirely private, so we have to validate them ourselves (§5).
- The look-alikes for attribution were chosen with **four strong general image models**, not by botany. So `similar` should rank classes by **generic visual similarity**, the kind a big pretrained embedding sees, and not only by our fine-tuned logits.

---

## 3. Rules that constrain the solution

**Model**
- At most **5,000,000 parameters** in total across every network `predict.sh` loads from `weights/`. An ensemble counts as the sum.
- A **feature bank** of training-frame embeddings saved as `*bank*.safetensors` does **not** count. This is the intended way to build a kNN or prototype unknown score.
- Any checkpoint that was public before the challenge opened is allowed (HF / timm), as is training from scratch.

**Data**
- Train on the **training videos only**. No test photos (labelled or not), no external images.
- **Each photo is answered on its own.** No clustering of the test set, no test-time adaptation, no normalising scores over the test set.
- No hand labelling and no hand-edited predictions.

**Compute** (reference: RTX 4070 Laptop, 8 GB)
- Training: **at most 25 min per run, video decoding included**, at most 6 GB VRAM, no network.
- Inference over the whole test set: at most 20 min.
- Allowed packages only: Python 3.12, torch 2.11, torchvision 0.26, timm 1.0, safetensors, numpy, pandas, Pillow, scikit-learn, PyAV. **No OpenCV, no decord, no ffmpeg CLI**: decode with PyAV.

**Reproducibility**
- Put the bundle's SHA-256 in every Kaggle submission description.
- The organisers re-run `predict.sh`. It must give the **same CSV** with shuffled ids and with only half of the ids, so the code must be deterministic and must not depend on batch composition.
- They retrain twice from scratch. If our private score is more than about 0.06 above what the retrained code gives, we have to explain it, so set seeds and avoid lucky runs.
- Keep the exact code for every submission (use git).

---

## 4. Bundle layout

```
bundle.zip
  train.sh     # env: DATA_DIR, OUT_DIR, SEED. Cannot see weights/. Writes .safetensors (+ small files) to OUT_DIR.
  predict.sh   # env: DATA_DIR (test/), TEST_CSV, WEIGHTS_DIR, OUT_CSV. Cannot see base/.
  weights/     # .safetensors only: no pickles, no data tables
  base/        # pretrained files exactly as downloaded + SOURCE.txt (HF repo + revision, or URL)
  src/...      # our code
```
Check before submitting:
```
python selfcheck.py --challenge hamma --data kaggle_dataset --bundle bundle.zip --train
```
Small config such as class order or thresholds can go in a JSON next to the weights. Do **not** save `torch.save` pickles.

---

## 5. Validation plan (most important)

`cv_fold` groups whole videos into 5 folds. **Never validate on frames of a video we trained on.**

1. **Classification:** train on 4 folds, compute macro-F1 on the held-out fold.
2. **Open-set (detection + attribution):** leave-1-or-2-species-out. Train on 8-9 species, then score the held-out species' frames (plus held-out-fold frames of the known species):
   - AUROC of `unknown_score`;
   - attribution: as the "true look-alikes" of each held-out species, use the top classes by similarity in a strong generic embedding (this mimics how the organisers built theirs), then compute the 1/log2(rank+1)-weighted hit rate of our `similar`.
3. Compute the final formula locally and use it to choose between approaches.

Held-out frames are video frames, but the test is photos. When validating, resize frames to about 600 px and re-JPEG them so they look closer to the test photos.

---

## 6. Baseline approach

**Backbone (≤ 5M params, verify with `sum(p.numel() for p in model.parameters())` after `num_classes=0`):**

| Candidate (timm) | approx. params without head | Notes |
|---|---|---|
| `efficientnet_b0` | ~4.0M | solid default, fast |
| `convnextv2_atto` | ~3.4M | good fine-tuning behaviour |
| `mobilenetv4_conv_small` | ~2.5M | very fast, leaves room for a 2-model ensemble |
| `fastvit_t8` / `edgenext_x_small` | ~3-4M / ~2.3M | alternatives |

Load the pretrained file from `base/`, never from the network during training.

**Pipeline**
1. **Frame extraction (PyAV):** sample about 1-3 fps per video (consecutive frames are near-duplicates), downscale on decode, and cache in RAM. This must fit inside the 25-min budget.
2. **Fine-tune** with cross-entropy, label smoothing and strong augmentation (random resized crop, flip, colour jitter, JPEG quality 40-95, slight blur), at 224-320 px with AMP, for a few epochs. Balance classes by video and by frame count.
3. **Feature bank:** embed the training frames (L2-normalised), compute class prototypes, and save to `feature_bank.safetensors` (free, does not count).
4. **`label`:** argmax of logits, optionally combined with kNN to the bank. Use light TTA (flip, a few crops) on each image on its own.
5. **`unknown_score`:** combine (a) the negative max cosine similarity to the bank / kNN distance, (b) energy or 1 − max softmax. Calibrate the combination weights on the leave-species-out validation.
6. **`similar`:** rank the 10 classes by similarity of the photo's embedding to each class prototype. Try both the fine-tuned embedding and the **frozen pretrained** embedding (closer to what "strong image models" see), and pick or blend on validation.

**Ideas once the baseline works**
- Multi-crop tiles at higher resolution (bark, leaf and whole-tree views differ a lot).
- A second small model in the ensemble while the total stays ≤ 5M.
- Distilling a larger teacher during training. **Ask a mentor first:** the rules limit the *predicting* model and require every pretrained file in `base/`, but they do not say whether a teacher bigger than 5M is allowed.

---

## 7. Checklist

- [ ] Copy data to `data/kaggle_dataset/`, check file counts (57 mp4, 2,048 jpg)
- [ ] Look at classes.csv, frame counts per class/fold, a few test photos
- [ ] Frame-extraction script with PyAV, timed
- [ ] Baseline classifier + CV macro-F1
- [ ] Leave-species-out open-set eval (AUROC + attribution)
- [ ] Feature bank + unknown score + `similar`
- [ ] `train.sh` / `predict.sh`, timed end-to-end (≤ 25 min / ≤ 20 min)
- [ ] Determinism test: shuffled ids and half the ids give identical rows
- [ ] `base/SOURCE.txt`, selfcheck.py passes, SHA-256 in the submission description
- [ ] Everything committed to git per submission
