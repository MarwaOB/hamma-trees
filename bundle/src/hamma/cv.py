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
from .train import apply_variant, build_bank, embed_paths, train_model, variant_name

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


# ----------------------------------------------------------------------------- photo-like close-ups
def make_closeups(df, out_dir, seed, scale=(0.03, 0.15), out_short=600):
    """One deterministic close-up per frame: random 3:4 portrait crop covering `scale` of the frame,
    resized to 600x800 and re-JPEG'd at q85 -> looks like the leaf / bark photos of the test set."""
    from PIL import Image
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths = []
    for p in df.path.values:
        q = out_dir / (Path(p).stem + "_c.jpg")
        a = rng.uniform(*scale)
        u, v = rng.uniform(size=2)
        if not q.exists():
            with Image.open(p) as im:
                W, H = im.size
                h = min(H, math.sqrt(a * W * H * 4 / 3))
                w = min(W, h * 3 / 4)
                x0, y0 = u * (W - w), v * (H - h)
                im.convert("RGB").resize((out_short, round(out_short * 4 / 3)), Image.BICUBIC,
                                         box=(x0, y0, x0 + w, y0 + h)).save(q, quality=85)
        paths.append(str(q))
    out = df.copy()
    out["path"] = paths
    return out


# ----------------------------------------------------------------------------- splits
def make_splits(seed=0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(10)
    return [(int(perm[2 * i]), int(perm[2 * i + 1])) for i in range(5)]


def run_split(i, unseen, frames, cfg, base_dir, device, seed, eval_stride=2, unseen_cap=300, closeup_dir=None):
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
    n_ev_frames, n_un_frames = len(ev), len(un)
    if closeup_dir is not None:  # add one photo-like close-up per eval frame
        ev = pd.concat([ev, make_closeups(ev, closeup_dir, seed + 1000 + i)])
        un = pd.concat([un, make_closeups(un, closeup_dir, seed + 2000 + i)])

    remap = {c: j for j, c in enumerate(known)}
    t = time.time()
    net, mean, std = train_model(tr.path, tr.label.map(remap), tr.video_id, len(known), cfg, base_dir,
                                 seed, device)
    variants = cfg.get("cv_variants") or [cfg.get("variant", {"source": "final", "alpha": 1.0})]
    out = {}
    for var in variants:
        apply_variant(net, var)
        bank = prepare_bank(build_bank(net, tr.path.iloc[::cfg["bank_stride"]].tolist(),
                                       tr.label.map(remap).iloc[::cfg["bank_stride"]].tolist(),
                                       tr.video_id.iloc[::cfg["bank_stride"]].tolist(), cfg, mean, std, device),
                            len(known), device)
        res = {}
        for name, df, n_fr in (("known", ev, n_ev_frames), ("unseen", un, n_un_frames)):
            parts = []
            for sub in (df.iloc[:n_fr], df.iloc[n_fr:]):  # frames (9:16) and close-ups (3:4) batch separately
                if len(sub):
                    lo, fe = embed_paths(net, sub.path.tolist(), cfg["eval_short"], mean, std, device)
                    comp = components(lo.to(device), {k: v.to(device) for k, v in fe.items()}, bank,
                                      k=cfg["knn_k"])
                    parts.append({k: v.cpu() for k, v in comp.items()})
            res[name] = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
            res[name + "_y"] = df.label.values
        res["known_close"] = np.arange(len(ev)) >= n_ev_frames
        res["unseen_close"] = np.arange(len(un)) >= n_un_frames
        res["known_classes"] = known
        res["unseen_classes"] = list(unseen)
        res["variant"] = var
        out[variant_name(var)] = res
    log(f"split {i}: unseen {unseen}, fold {fold}, train {len(tr)} / known-eval {len(ev)} "
        f"({len(eval_vids)} videos) / unseen-eval {len(un)}, variants {list(out)}  [{time.time() - t:.0f}s]")
    del net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ----------------------------------------------------------------------------- metrics
def metric_f1(r, w, subset=None):
    """subset: None = all known-eval images, 'frames' or 'close' (photo-like close-ups)."""
    known = np.array(r["known_classes"])
    pred = known[combine_matrix(r["known"], w).argmax(1).numpy()]
    y = np.asarray(r["known_y"])
    if subset is not None and "known_close" in r:
        m = r["known_close"] if subset == "close" else ~r["known_close"]
        pred, y = pred[m], y[m]
    return f1_score(y, pred, labels=known, average="macro", zero_division=0)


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
    have = set(results[0]["known"])  # e.g. no 't' space when there are no teachers
    mats = [w for w in mats if set(w) <= have]
    scal = [w for w in scal if set(w) <= have]
    mean =lambda f, w: float(np.mean([f(r, w) for r in results]))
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
    ap.add_argument("--baseline", action="append", default=[],
                    help="key=json overrides defining a baseline trained on the same splits (comparison only)")
    ap.add_argument("--no-closeups", action="store_true", help="evaluate on frames only")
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

    closeup_dir = None if a.no_closeups else cache / "closeups"
    base_cfg_cmp = load_config(a.config, a.override + a.baseline) if a.baseline else None
    results, results_b = [], []
    for i, pair in enumerate(make_splits(a.seed)[:a.splits]):
        results.append(run_split(i, pair, frames, cfg, a.base, device, a.seed, closeup_dir=closeup_dir))
        if base_cfg_cmp is not None:
            log(f"  [baseline {a.baseline}]")
            results_b.append(run_split(i, pair, frames, base_cfg_cmp, a.base, device, a.seed,
                                       closeup_dir=closeup_dir))

    fin = lambda s: 0.5 * s[0] + 0.25 * (2 * s[1] - 1) + 0.25 * (2 * s[2] - 1)

    def report(res, tag):
        f1s, aucs, atts = search(res, S)
        log(f"\n===== {tag} =====")
        log("Top label rules (macro-F1, frames + close-ups):")
        for sc, w in f1s[:5]:
            log(f"  {sc:.4f}  {w}")
        log("Top unknown rules (AUROC):")
        for sc, w in aucs[:5]:
            log(f"  {sc:.4f}  {w}")
        log("Top similar rules (attribution proxy):")
        for sc, w in atts[:5]:
            log(f"  {sc:.4f}  {w}")
        best = {"label": f1s[0][1], "unknown": aucs[0][1], "similar": atts[0][1]}
        sc = [f1s[0][0], aucs[0][0], atts[0][0]]
        f_fr = float(np.mean([metric_f1(r, best["label"], "frames") for r in res]))
        f_cl = float(np.mean([metric_f1(r, best["label"], "close") for r in res]))
        log(f"{tag} best decision: F1 {sc[0]:.4f} (frames {f_fr:.4f} | close-ups {f_cl:.4f}) "
            f"AUROC {sc[1]:.4f} Attr {sc[2]:.4f} -> final {fin(sc):.4f}")
        per = [(r["unseen_classes"], metric_f1(r, best["label"], "frames"), metric_f1(r, best["label"], "close"),
                metric_auroc(r, best["unknown"]), metric_attr(r, best["similar"], S)) for r in res]
        for u, ff, fc, au, at in per:
            log(f"  unseen {u}: F1 frames {ff:.3f} close {fc:.3f} AUROC {au:.3f} Attr {at:.3f}")
        return best, {"scores": sc, "f1_frames": f_fr, "f1_close": f_cl, "final": fin(sc), "per_split": per}

    summary = {"variants": {}}
    if results_b:
        bkey = "final" if "final" in results_b[0] else next(iter(results_b[0]))
        _, summary["baseline"] = report([r[bkey] for r in results_b], f"BASELINE {a.baseline} [{bkey}]")
    best, best_var, best_sum = None, None, None
    for vname in results[0]:
        dec, sm = report([r[vname] for r in results], f"MAIN variant {vname}")
        summary["variants"][vname] = sm
        if best_sum is None or sm["final"] > best_sum["final"]:
            best, best_var, best_sum = dec, results[0][vname]["variant"], sm
    summary["main"] = best_sum
    log("\nVARIANTS (final score): " + " | ".join(f"{k} {v['final']:.4f} (close-up F1 {v['f1_close']:.4f})"
                                              for k, v in summary["variants"].items())
        + f"  -> chosen: {variant_name(best_var)}")
    if results_b:
        b, m = summary["baseline"], summary["main"]
        log(f"\nMAIN vs BASELINE: close-up F1 {m['f1_close']:.4f} vs {b['f1_close']:.4f} | "
            f"frames F1 {m['f1_frames']:.4f} vs {b['f1_frames']:.4f} | final {m['final']:.4f} vs {b['final']:.4f}")
    summary["best"] = best
    summary["best_variant"] = best_var
    with open(out / "cv_summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=str)
    if a.write_config:
        base_cfg = load_config(a.config)  # without overrides
        base_cfg["decision"] = best
        base_cfg["variant"] = best_var
        with open(a.write_config, "w") as f:
            json.dump(base_cfg, f, indent=1)
        log(f"wrote {a.write_config}")


if __name__ == "__main__":
    main()
