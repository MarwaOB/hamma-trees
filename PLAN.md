# Hamma Trees – Work Plan

Goal: maximise **0.5·F1 + 0.25·(2·AUROC−1) + 0.25·(2·Attr−1)** within the rules (≤5M params, 25-min training, videos only, each photo answered on its own, reproducible bundle).

## 0. What the data showed (checked 2026-12-04)

| Fact | Consequence |
|---|---|
| 56/57 videos are stored 1920×1080, but the content is **rotated 90°** (portrait phone video, rotation flag stripped). The direction varies per video (sky-side heuristic is inconsistent). | Rotate every landscape frame 90° to portrait, then **randomly rotate 180°** in training. The model sees upright *or* upside-down trees, never sideways ones, so the unknown direction stops mattering. |
| Test photos are mostly **portrait 600×800 / 600×1067**. Content: close-ups of leaves and bark plus whole trees. | Train on portrait crops (320×240) with a wide crop scale (close-ups). At test, keep the full photo (short side 288), no crop. |
| 39,467 frames, 30 fps, about 4 keyframes per video; PyAV decodes about 150 fps per process. | Decode everything but keep every 4th frame (about 10k frames), cache them as JPEG at 384 px. That takes about 2-3 min, well inside 25 min. |
| Class balance is uneven: class 8 (Ceiba) = **1 video**, class 5 = 4 videos, classes 3/9 = 8 videos. | Sampler weights so each class counts equally and each video counts equally within its class. In CV, a class whose only video is in the eval fold goes back to training. |
| `tf_efficientnet_b0.ns_jft_in1k`: 4.02M params + 42k BN buffers. | Fits under 5M with a margin. Noisy-Student JFT pretraining gives robust, general features, which helps detection and attribution. |
| No local GPU (CPU torch only). | All GPU work runs in **one Kaggle notebook**. Code is tested locally on CPU with tiny settings first. |

## 1. Model and outputs (one network, 4.03M params)

- Backbone `tf_efficientnet_b0.ns_jft_in1k` + 10-way linear head. The pretrained file comes from `base/`.
- Training: AdamW, warmup + cosine, label smoothing 0.1, AMP. Augmentations: random 180° rotation, RandomResizedCrop to portrait, flip, colour jitter, blur, **JPEG re-compression** (videos → photos gap), random erasing.
- At inference each photo gets 2 TTA views (original + h-flip), and the outputs are averaged. Each photo is processed alone, so the same photo always gets the same answer whatever else is in the test set.
- **Feature bank** (`feature_bank.safetensors`, does not count toward the cap): L2-normalised embeddings of all cached training frames at two depths:
  - `f`: 1280-d penultimate (fine-tuned, discriminative)
  - `m`: 320-d output of the last block (more generic)
- Per-photo components:
  - class matrices: `prob`, `proto_f`, `proto_m` (cosine to class prototypes), `classmax_f`, `classmax_m` (best match per class)
  - unknown scalars: `msp_u` (1 − max prob), `energy_u`, `knn_f`, `knn_m` (1 − mean top-k cosine), `protou_f`, `protou_m`
- `config.json → decision` says how to combine them:
  - `label` = argmax of a weighted mix of class matrices
  - `unknown_score` = weighted sum of scalars
  - `similar` = top 3 of a weighted mix of class matrices
  - The weights are **chosen by open-set CV** (below), not guessed.

## 2. Validation (`hamma.cv`) – stands in for the hidden metrics

- 5 splits. Split *i* holds out **2 species** as "unseen" (a fixed random pairing covering all 10) and evaluates the known species on video fold *i*.
- It trains on the remaining 8 species with the exact training recipe.
- Metrics:
  - **F1**: macro over known species, on the held-out-fold videos.
  - **AUROC**: known held-out frames vs unseen-species frames.
  - **Attribution (proxy)**: look-alikes are fixed the way the organisers fixed theirs. 3 strong models (DINOv2-B, CLIP-B/16, ConvNeXt-B in22k) embed all classes, and each unseen species' look-alikes are its top 3 known classes by centroid cosine. A photo scores 1 if its `similar` list (weights 1, 0.63, 0.5) matches its own species' look-alikes better than the other unseen species' look-alikes, 0.5 on a tie. A constant list therefore gets 0.5, like the real metric.
- A grid search over the `decision` weights writes the best ones into `config.json`, and the notebook prints the estimated final score.
- Caveat: validation uses video frames, not photos, so absolute numbers will be optimistic. Use them to compare options.

## 3. Bundle (rules §Verification)

```
bundle/
  train.sh  predict.sh  config.json
  src/hamma/{common,frames,train,predict,cv}.py
  base/tf_efficientnet_b0.ns_jft_in1k.safetensors + SOURCE.txt (HF repo + revision + sha256)
  weights/model.safetensors (arch/mean/std in metadata) + feature_bank.safetensors
```
- No pickles anywhere. `predict.sh` never touches `base/` or the network.
- Determinism: cuDNN deterministic, fp32 inference, one photo at a time, scores rounded to 6 decimals. The notebook **verifies** that shuffled ids and a random half of the ids reproduce the same rows.
- `train.sh` has a time guard: training stops early if the 21-minute budget would be exceeded. The notebook prints the timing.

## 4. Execution order

1. ✅ Explore data (rotation, sizes, balance, decode speed).
2. ✅ Write the bundle code and test it end to end on CPU with tiny settings (local).
3. ✅ Generate `notebooks/hamma_kaggle.ipynb` from the same source files.
4. ▶ **On Kaggle** (GPU T4/P100, Internet ON): run all cells, which do CV + decision search → final `train.sh` → `predict.sh` → checks → `bundle.zip` + SHA-256 → `submission.csv`.
5. Submit with the SHA-256 in the description. Check the public F1.
6. If time remains, iterate on the CV numbers (one change at a time):
   - resolution 288→320 / epochs ↑ if F1 is low;
   - `crop_scale` lower bound (close-ups);
   - unknown-score weights if AUROC < 0.8;
   - swap to `efficientnet_b0.ra_in1k` / `convnextv2_atto` if F1 stalls.

## 4b. Experiment log

| Ver | Change | CV F1 | CV AUROC | CV Attr | CV final | Public | Bundle SHA-256 |
|---|---|---|---|---|---|---|---|
| v1 | baseline: 12 ep, full fine-tune, f/m banks | 0.860 | 0.946 | 0.602 | 0.704 | **0.648** | `acf037ba…eba94` (results/) |
| v2 | freeze stem + blocks[0:5], frozen-generic bank `e` (blocks.4), 6 ep | (not run) | | | | | |
| v3 | v2 + **teacher distillation** (DINOv2-S + SigLIP-B/16, training only) → `t` bank; max-logit score | 0.861 | 0.966 | 0.674 | 0.751 | **0.660** | `ac179d5e…a9ef6` |

| v4 | v3 + **close-up crops** (50% of crops cover 2-15% of the frame) + frames cached at 768 px (JPEG draft decoding); CV adds photo-like close-ups + same-split v3 baseline | 0.825 (frames 0.845, close-ups **0.804** vs v3 0.758) | 0.910 (v3 0.886) | 0.622 (v3 0.618) | 0.678 (v3 0.653, same CV) | **0.696** | `f959162d…9224e` |

| v5 | v4 + closeup_p 0.7, closeup_scale 0.01-0.15, 8 epochs, eval_short 384 + **CSLS hub-corrected `similar` candidates** (csls_* = proto − class hubness, from the bank). 5-split CV vs v4's logged numbers; auto-fallback to v4 training settings if 0.5·F1+0.25·(2·AUROC−1) < 0.6173 | | | | | | |

v4 CV numbers include close-ups, so they are not comparable to the v1/v3 rows above (frames only); compare v4 against the same-run v3 baseline. train.sh 13.1 min, repro 1.0000, decision: label prob+classmax_f, unknown msp_u+knn1_m, similar proto_m+proto_t.

**Diagnosis after v3 (0.660 public):** the videos walk around trunks and look up at distant canopies; the test photos are mostly single leaves and bark close-ups. Frames cached at 384 px held no leaf detail, and CV on full frames could not see the gap. Note that Caryota, Dracaena and Magnolia (0/1/2) are private-only, yet v3 put 55% of test photos in 0/1/2.

v3 CV (Kaggle T4, 34 min): label `prob`; unknown `knn1_f + protou_e`; similar `proto_m + proto_t`; these are now baked into config.json.
Per split: [4,6] .798/.932/.624 · [2,7] .758/.976/.868 · [3,5] .875/.998/.500 · [9,0] .875/.932/.852 · [8,1] 1.0/.995/.526.
Final train.sh: frames 252 s, training ends at 492 s, 1.58 GB peak.
v3 final run (commit): train.sh 11.5 min; predict 1.2 min; shuf/half repro 1.0000 (after the CPU-float64 prototype fix); 4,686,423 params.
Test label distribution: {0:355, 1:539, 2:228, 3:134, 4:215, 5:162, 6:232, 7:101, 8:32, 9:50}.

**Key finding from v1:** public F1 on photos is 0.648 vs CV F1 0.860 on frames, so the **frames→photos gap** is the main problem. Attribution (0.60) is the second.
v3 attacks both: foundation-model features are photo-robust (regularises F1), and their similarity structure is what the organisers' look-alikes come from (attribution).
Rules note: teachers are used only in train.sh and are not in weights/ or loaded by predict.sh; the predicting model has 4.69M params. **Confirm with a mentor.**

v1 notes:
- Training saturates by epoch 2 (99% train acc).
- Attribution is weakest, varying 0.48-0.78 across splits.
- On test, class 1 (Caryota) is predicted 558/2048 times, class 8 14 and class 9 52. Many unseen-species photos probably drift to Caryota.
- train.sh took 13.7 min on a T4 with 3.2 GB peak; predict.sh 0.9 min.

### Local exploration (2026-12-05, CPU, held-out videos only)
Frozen-feature probe (`tools/probe_backbones.py`): logistic regression on frozen features, 5 video folds, eval on photo-like close-ups; attribution proxy over the 5 CV pairs.

| backbone (<=5M) | close-up F1 | frame F1 | attr proto -> CSLS |
|---|---|---|---|
| tf_efficientnet_b0.ns_jft (ours) | **0.753** | 0.847 | 0.550 -> **0.585** |
| mobilenetv3_large_100 in21k | 0.733 | 0.864 | 0.603 -> 0.601 |
| efficientnet_b0 ra4 | 0.728 | 0.859 | 0.539 -> 0.558 |
| fastvit_t8 | 0.710 | 0.829 | 0.574 -> 0.572 |
| convnextv2_atto | 0.709 | 0.796 | 0.517 -> 0.530 |

- Keep the backbone. CSLS helps ours (+0.035), so it is offered to CV as a candidate.
- Frozen features (0.753) are about as good on close-ups as the fine-tuned v3 model (0.758), so fine-tuning on frames overwrites general features. Hence the **weight-space variants** (EMA, WiSE-FT blend toward pretrained), all from the same training run and selected by close-up CV. No extra parameters, and "final" stays a candidate.

## 5. Risks and mitigations

- **Frames ≠ photos** (lighting, sensor, framing): JPEG/colour/blur augmentation and a wide crop range.
- **Retrain variance** (rule: within ~0.06): fixed seeds, moderate LR, no lucky-seed picking.
- **Time limit on the reference GPU** (4070 Laptop is roughly as fast as a T4 or faster): the notebook measures `train.sh` wall time on Kaggle; the guard stops at 21 minutes.
- **Teacher distillation**: not used, since the rules are unclear and it would need a mentor's OK.
