"""Open-set cross-validation: estimates F1 / AUROC / attribution and picks `decision` weights.

Not used by train.sh / predict.sh. Run once (notebook); it writes the chosen decision into a config.
Split i: 2 species held out as 'unseen', known species evaluated on video fold i.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score

from .common import (MATRIX_KEYS, SCALAR_KEYS, components, combine_matrix, combine_scalar, get_device,
                     load_config, log, prepare_bank)
from .frames import extract_all
from .train import build_bank, embed_paths, train_model

W3 = np.array([1.0, 1 / math.log2(3), 1 / math.log2(4)])


# ----------------------------------------------------------------------------- proxy look-alikes
@torch.no_grad()
def proxy_similarity(frames, names, device, per_class=150, seed=0):
    """10x10 class-centroid cosine matrix averaged over strong pretrained models (validation only)."""
    import timm
    from PIL import Image
    rng = np.random.default_rng(seed)
    sel = []
    for c in range(10):
        idx = np.flatnonzero(frames.label.values == c)
        sel += sorted(rng.choice(idx, min(per_class, len(idx)), replace=False).tolist())
    sub = frames.iloc[sel]
    mats = []
    for name in names:
        t = time.time()
        m = timm.create_model(name, pretrained=True, num_classes=0,
                              **({"img_size": 224} if "dinov2" in name else {})).eval().to(device)
        dc = timm.data.resolve_data_config({}, model=m)
        dc["input_size"] = (3, 224, 224)
        tf = timm.data.create_transform(**dc)
        embs = []
        for s in range(0, len(sub), 64):
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p in sub.path.values[s:s + 64]]).to(device)
            embs.append(torch.nn.functional.normalize(m(x).float(), dim=1).cpu())
        e = torch.cat(embs)
        lab = torch.as_tensor(sub.label.values)
        cent = torch.nn.functional.normalize(torch.stack([e[lab == c].mean(0) for c in range(10)]), dim=1)
        S = (cent @ cent.T).numpy()
        mats.append(S)
        log(f"  proxy {name}: {time.time() - t:.0f}s")
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return np.mean(mats, 0), {n: s for n, s in zip(names, mats)}


# ----------------------------------------------------------------------------- splits
def make_splits(seed=0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(10)
    return [(int(perm[2 * i]), int(perm[2 * i + 1])) for i in range(5)]


def run_split(i, unseen, frames, cfg, base_dir, device, seed, eval_stride=2, unseen_cap=300):
    known = [c for c in range(10) if c not in unseen]
    fold = i % 5
    kf = frames[frames.label.isin(known)]
    vids = kf.drop_duplicates("video_id")
    eval_vids = set(vids[vids.cv_fold == fold].video_id)
    # a known class must keep at least one training video
    for c in known:
        cv = set(vids[vids.label == c].video_id)
        if cv and cv <= eval_vids:
            eval_vids -= cv
    tr = kf[~kf.video_id.isin(eval_vids)]
    ev = kf[kf.video_id.isin(eval_vids)].iloc[::eval_stride]
    un = []
    for c in unseen:
        u = frames[frames.label == c]
        un.append(u.iloc[np.linspace(0, len(u) - 1, min(unseen_cap, len(u))).astype(int)])
    un = pd.concat(un)

    remap = {c: j for j, c in enumerate(known)}
    t = time.time()
    net, mean, std = train_model(tr.path, tr.label.map(remap), tr.video_id, len(known), cfg, base_dir,
                                 seed, device)
    bank = prepare_bank(build_bank(net, tr.path.iloc[::cfg["bank_stride"]].tolist(),
                                   tr.label.map(remap).iloc[::cfg["bank_stride"]].tolist(),
                                   tr.video_id.iloc[::cfg["bank_stride"]].tolist(), cfg, mean, std, device),
                        len(known), device)
    res = {}
    for name, df in (("known", ev), ("unseen", un)):
        lo, fe = embed_paths(net, df.path.tolist(), cfg["eval_short"], mean, std, device)
        comp = components(lo.to(device), {k: v.to(device) for k, v in fe.items()}, bank, k=cfg["knn_k"])
        res[name] = {k: v.cpu() for k, v in comp.items()}
        res[name + "_y"] = df.label.values
    res["known_classes"] = known
    res["unseen_classes"] = list(unseen)
    log(f"split {i}: unseen {unseen}, fold {fold}, train {len(tr)} / known-eval {len(ev)} "
        f"({len(eval_vids)} videos) / unseen-eval {len(un)}  [{time.time() - t:.0f}s]")
    del net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


# ----------------------------------------------------------------------------- metrics
def metric_f1(r, w):
    known = np.array(r["known_classes"])
    pred = known[combine_matrix(r["known"], w).argmax(1).numpy()]
    return f1_score(r["known_y"], pred, labels=known, average="macro", zero_division=0)


def metric_auroc(r, w):
    s = np.concatenate([combine_scalar(r["known"], w).numpy(), combine_scalar(r["unseen"], w).numpy()])
    y = np.r_[np.zeros(len(r["known_y"])), np.ones(len(r["unseen_y"]))]
    return roc_auc_score(y, np.nan_to_num(s))


def metric_attr(r, w, S, n_alike=3):
    known = np.array(r["known_classes"])
    top3 = known[combine_matrix(r["unseen"], w).topk(3, dim=1).indices.numpy()]
    alikes = {a: set(known[np.argsort(-S[a, known])[:n_alike]].tolist()) for a in r["unseen_classes"]}
    per_species = []
    for a in r["unseen_classes"]:
        others = [b for b in r["unseen_classes"] if b != a]
        rows = top3[r["unseen_y"] == a]
        sc = []
        for lst in rows:
            own = sum(W3[j] for j in range(3) if lst[j] in alikes[a])
            for b in others:
                oth = sum(W3[j] for j in range(3) if lst[j] in alikes[b])
                sc.append(1.0 if own > oth else 0.5 if own == oth else 0.0)
        per_species.append(np.mean(sc))
    return float(np.mean(per_species))


def candidates():
    mats = [dict([(k, 1.0)]) for k in MATRIX_KEYS]
    mats += [{a: 1.0, b: 1.0} for a, b in itertools.combinations(MATRIX_KEYS, 2)]
    scal = [{k: 1.0} for k in SCALAR_KEYS]
    for a, b in itertools.combinations(SCALAR_KEYS, 2):
        if {a, b} & {"energy_u", "mls_u"}:
            continue  # unbounded scale, keep it single
        for wb in (0.25, 0.5, 1.0, 2.0, 4.0):
            scal.append({a: 1.0, b: wb})
    return mats, scal


def search(results, S):
    mats, scal = candidates()
    mean = lambda f, w: float(np.mean([f(r, w) for r in results]))
    f1s = sorted(((mean(metric_f1, w), w) for w in mats), key=lambda t: -t[0])
    aucs = sorted(((mean(metric_auroc, w), w) for w in scal), key=lambda t: -t[0])
    atts = sorted(((mean(lambda r, ww: metric_attr(r, ww, S), w), w) for w in mats), key=lambda t: -t[0])
    return f1s, aucs, atts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--proxies", default="vit_base_patch14_dinov2.lvd142m,vit_base_patch16_clip_224.openai,"
                                         "convnext_base.fb_in22k_ft_in1k")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--write-config", default=None, help="write config with the chosen decision here")
    a = ap.parse_args()

    cfg = load_config(a.config, a.override)
    device = get_device()
    torch.backends.cudnn.benchmark = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache)
    if (cache / "frames.csv").exists():
        frames = pd.read_csv(cache / "frames.csv")
    else:
        t = time.time()
        frames = extract_all(a.data, cache, cfg["frame_stride"], cfg["cache_short"], cfg["cache_quality"])
        frames.to_csv(cache / "frames.csv", index=False)
        log(f"extracted {len(frames)} frames in {time.time() - t:.0f}s")

    if (out / "proxy_S.npy").exists():
        S = np.load(out / "proxy_S.npy")
    else:
        S, per = proxy_similarity(frames, a.proxies.split(","), device)
        np.save(out / "proxy_S.npy", S)
    names = pd.read_csv(Path(a.data) / "classes.csv").set_index("label").species
    log("proxy look-alikes (top 3 per species):")
    for c in range(10):
        o = [j for j in np.argsort(-S[c]) if j != c][:3]
        log(f"  {c} {names[c]:<24} -> " + ", ".join(f"{j} {names[j]} ({S[c, j]:.2f})" for j in o))

    results = []
    for i, pair in enumerate(make_splits(a.seed)[:a.splits]):
        results.append(run_split(i, pair, frames, cfg, a.base, device, a.seed))

    f1s, aucs, atts = search(results, S)
    log("\nTop label rules (macro-F1):")
    for s, w in f1s[:5]:
        log(f"  {s:.4f}  {w}")
    log("Top unknown rules (AUROC):")
    for s, w in aucs[:8]:
        log(f"  {s:.4f}  {w}")
    log("Top similar rules (attribution proxy):")
    for s, w in atts[:5]:
        log(f"  {s:.4f}  {w}")
    cur = cfg["decision"]
    cur_scores = [float(np.mean([metric_f1(r, cur["label"]) for r in results])),
                  float(np.mean([metric_auroc(r, cur["unknown"]) for r in results])),
                  float(np.mean([metric_attr(r, cur["similar"], S) for r in results]))]
    best = {"label": f1s[0][1], "unknown": aucs[0][1], "similar": atts[0][1]}
    best_scores = [f1s[0][0], aucs[0][0], atts[0][0]]
    fin = lambda s: 0.5 * s[0] + 0.25 * (2 * s[1] - 1) + 0.25 * (2 * s[2] - 1)
    log(f"\nconfig decision: F1 {cur_scores[0]:.4f} AUROC {cur_scores[1]:.4f} Attr {cur_scores[2]:.4f} "
        f"-> final {fin(cur_scores):.4f}")
    log(f"best decision  : F1 {best_scores[0]:.4f} AUROC {best_scores[1]:.4f} Attr {best_scores[2]:.4f} "
        f"-> final {fin(best_scores):.4f}   (optimistic: chosen on these splits)")
    per_split = [(r["unseen_classes"], metric_f1(r, best["label"]), metric_auroc(r, best["unknown"]),
                  metric_attr(r, best["similar"], S)) for r in results]
    for u, f, au, at in per_split:
        log(f"  unseen {u}: F1 {f:.3f} AUROC {au:.3f} Attr {at:.3f}")
    with open(out / "cv_summary.json", "w") as f:
        json.dump({"best": best, "best_scores": best_scores, "config_scores": cur_scores,
                   "per_split": per_split}, f, indent=1, default=str)
    if a.write_config:
        base_cfg = load_config(a.config)  # without overrides
        base_cfg["decision"] = best
        with open(a.write_config, "w") as f:
            json.dump(base_cfg, f, indent=1)
        log(f"wrote {a.write_config}")


if __name__ == "__main__":
    main()
