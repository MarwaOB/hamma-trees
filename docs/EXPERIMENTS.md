# Hamma Trees: experiment log

Everything we tried, with the numbers. Metric (from the challenge):
`Final = 0.5·F1 + 0.25·(2·AUROC − 1) + 0.25·(2·Attr − 1)`. The **public leaderboard shows only macro-F1**, on about 14% of the known-species photos and only species 3–9 (Caryota, Dracaena and Magnolia appear only on the private leaderboard). Detection and attribution are private only.

Validation is our open-set CV (`bundle/src/hamma/cv.py`). Each of 5 splits holds out 2 species as "unseen" plus one video fold of the known species. Look-alikes for attribution come from 3 strong proxy models (DINOv2-B, CLIP-B/16, ConvNeXt-B). From v4 on, CV also scores **photo-like close-ups** of the held-out videos.

## 1. Submissions

| Ver | What changed | CV F1 | CV AUROC | CV Attr | CV final | **Public** | Bundle SHA-256 |
|---|---|---|---|---|---|---|---|
| v1 | EfficientNet-B0 (NS-JFT), 12 epochs, full fine-tune, kNN/prototype bank | 0.860 | 0.946 | 0.602 | 0.704 | **0.648** | `acf037ba…eba94` |
| v3 | freeze stem + blocks 0–4, 6 epochs, **distillation** from DINOv2-S + SigLIP-B/16 (training only), teacher-like `t` feature space | 0.861 | 0.966 | 0.674 | 0.751 | **0.660** | `ac179d5e…a9ef6` |
| v4 | v3 + **close-up crops** (50% of crops cover 2–15% of the frame), frames cached at 768 px | 0.825 (frames 0.845, **close-ups 0.804**) | 0.910 | 0.622 | 0.678 | **0.696** | `f959162d…9224e` |
| v5 | never run (see section 4) | | | | | | |
| **final** (`notebooks/final_notebook.ipynb`) | v4 + **LP warm-up** (1 epoch, heads only), lr 3e-4, **multi-scale TTA 288+384**, **class-balanced bank** (300/class) + **2 photo-like close-ups per bank frame**; CV skipped (v4 rules kept). Variants B (288) and C (192+256) rebuilt the bank from the same weights | not run | | | | **0.70739** (variant A, selected) | `643a6c74…c46f` (zip lost, see README) |

The v1 and v3 CV numbers are on full frames only. From v4 on, CV includes close-ups, so the numbers are lower and **not comparable** with v1/v3. Compare v4 with the same-run baseline below.

v4 vs v3 in the same CV run (same 5 splits, seed and eval images):

| | v3 (baseline) | v4 |
|---|---|---|
| F1 on photo-like close-ups | 0.758 | **0.804** |
| F1 on full frames | 0.846 | 0.845 |
| AUROC | 0.886 | **0.910** |
| Attribution | 0.618 | 0.622 |
| CV final | 0.653 | **0.678** |

Per split (v4): unseen [4,6] F1 frames .789 / close .728, AUROC .856, Attr .558 · [2,7] .692/.711, .914, .762 · [3,5] .875/.833, .942, .500 · [9,0] .874/.795, .868, .778 · [8,1] .993/.952, .971, .511.
v4 decision chosen by CV: label `prob + classmax_f`, unknown `msp_u + knn1_m`, similar `proto_m + proto_t`.

Kaggle T4 timings (v4): `train.sh` 13.1 min (limit 25), 1.58 GB peak memory, `predict.sh` 1.1 min (limit 20). Shuffled-id and half-id reproducibility 1.0000. Model 4,686,423 parameters (limit 5,000,000).

## 2. Diagnoses

1. **Frames → photos gap (main problem).** CV on frames said 0.86, while public F1 on photos was 0.65. Looking at the data showed why:
   - The training videos walk around each **trunk** and look up at a distant canopy, where leaves are a few pixels wide.
   - The test photos are mostly **single leaves and bark close-ups**.
   - Frames cached at 384 px held no leaf detail.
   - Fix (v4): 768-px cache plus close-up crops. CV with close-ups now tracks the public score (v3 → v4: CV +0.046 close-up F1, public +0.036).
2. **Classes 0, 1 and 2 are overpredicted.** They have one test session each (private only), yet the models put 51–55% of the test photos in them (v4: 320 / 493 / 235 of 2,048).
3. **Reproducibility bug (fixed).** The class prototypes were summed with CUDA `index_add_` (atomic adds), so a second `predict.sh` run differed in the 6th decimal of `unknown_score` on 3.7% of rows. Prototypes are now computed on the CPU in float64, and cuBLAS runs in deterministic mode. Both checks give 1.0000.
4. **Attribution proxy.** The rule is: does `similar` point to the unseen species' own look-alikes *rather than another unseen species'*.
   - Look-alike lists share "hub" classes: Magnolia (0) is a look-alike of 8 of the 10 species, Ficus (6) of 6, Ginkgo (9) of 5. Listing a hub earns nothing, because the other species has it too.
   - Species 3 and 5 have identical look-alike lists, so that CV split always scores 0.5.

## 3. Local experiments (CPU, held-out videos only, never test photos)

### 3a. Backbone probe (`tools/probe_backbones.py`)
- Setup: frozen features at 160 px, ~1,000 frames (every 40th frame, 768-px cache), 2 training close-ups per frame, 5 video folds.
- Close-up F1 is measured on one photo-like close-up per held-out frame.

| backbone (≤5M params) | params | close-up F1 (log. regr.) | frame F1 | close-up F1 prototype / 1-NN | attribution prototype → CSLS |
|---|---|---|---|---|---|
| **tf_efficientnet_b0.ns_jft_in1k (ours)** | 4.01M | **0.753** | 0.847 | 0.476 / 0.700 | 0.550 → **0.585** |
| mobilenetv3_large_100.miil_in21k_ft_in1k | 4.20M | 0.733 | **0.864** | 0.546 / 0.716 | **0.603** → 0.601 |
| efficientnet_b0.ra4_e3600_r224_in1k | 4.01M | 0.728 | 0.859 | 0.494 / 0.700 | 0.539 → 0.558 |
| fastvit_t8.apple_dist_in1k | 3.26M | 0.710 | 0.829 | 0.420 / 0.687 | 0.574 → 0.572 |
| convnextv2_atto.fcmae_ft_in1k | 3.39M | 0.709 | 0.796 | 0.434 / 0.650 | 0.517 → 0.530 |
| efficientformerv2_s0 | 3.25M | fails: fixed input size only | | | |

Not tested: DINOv2-S as a reference (stopped for time).

Conclusions:
- **Keep our backbone.** It's the best on close-ups, the measure that tracks the public score.
- **CSLS** (subtract each class's hubness before ranking `similar`) improves attribution for our backbone by +0.035, and is better or equal in all 5 splits. It's offered to CV as a candidate.
- **Frozen features (0.753) are about as good on close-ups as the fully fine-tuned v3 (0.758).** Fine-tuning on video frames overwrites general features that photos need. That motivates the weight-space variants in v5.

### 3b. Other local checks
- **Full-notebook simulation** (`tools/simulate_notebook.py`, tiny settings, with real teachers): download, teacher check, CV with CSLS, fallback logic and `train.sh` all ran. Predict and the reproducibility checks were stopped for time; they run the same code that passed on Kaggle in v4.
- **Weight-variants CV test** (tiny, 1 split): final, EMA and EMA-WiSE-0.8 were all scored from one training run; the best was chosen and written to the config with the teachers kept. With 1 tiny epoch, final won (0.4507 vs EMA 0.4411 vs EMA-WiSE 0.4470); these numbers only show the code works.
- **CSLS predict test:** 40 photos in two orders gave identical rows.
- **Hubness in the teacher space** matches the proxy look-alikes: Ficus 0.73, Enterolobium 0.72, Magnolia 0.71 are the highest; Ceiba 0.55 and Cycas 0.60 the lowest.

### 3c. Literature consulted
- WiSE-FT (Wortsman et al., 2109.01903): blend fine-tuned weights with pretrained ones to stay robust under distribution shift.
- LP-FT (Kumar et al., 2202.10054): fine-tuning distorts pretrained features and hurts out-of-distribution accuracy; fit the head first.
- Weight averaging (EMA/SWAD) helps domain generalisation, including distillation under domain shift (2309.11446).
- Multi-scale and organ-level plant recognition papers support the close-up crops.

## 4. v5 (in `notebooks/hamma_kaggle.ipynb`, never run; superseded by the final notebook)

| Setting | v4 | v5 |
|---|---|---|
| close-up crop share | 0.5 | 0.7 |
| close-up crop size | 2–15% of the frame | 1–15% |
| epochs | 6 | 8 |
| prediction resolution (`eval_short`) | 288 | 384 |
| `similar` candidates | prototype / classmax | + **CSLS** (hub-corrected) |
| weights | final | CV picks among **final / EMA (0.998) / EMA blended 80/20 toward pretrained (WiSE-FT)** |

Safety in the notebook:
- CV runs on 5 splits and prints v4's reference numbers for comparison.
- If v5's training-controlled score (0.5·F1 + 0.25·(2·AUROC−1)) is below v4's 0.6173, the final training uses v4's settings.
- If CV crashes, training continues with the decision rules already in the config.
- Expected run time: about 100–110 min on a Kaggle T4. The variants add about 2 min per split (bank and eval embeddings per variant, no extra training).

## 5. Ideas not done yet
- Multi-scale test-time augmentation (e.g. 288 + 384 averaged).
- An LP-FT schedule (head-only warm-up with the backbone frozen).
- A teacher class-similarity table in the bank, to re-rank `similar`.
- Second opinion from a mentor: training-only teacher distillation (the teachers are in `base/`, `predict.sh` never loads them).
