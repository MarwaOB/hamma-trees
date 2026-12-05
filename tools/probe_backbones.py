"""Local exploration (CPU, never part of the bundle): frozen-feature probes of candidate backbones.

Measures, on HELD-OUT videos only (5 video folds):
  - macro-F1 on photo-like close-ups (600x800 re-JPEG'd crops) and on full frames,
    with logistic regression / nearest prototype / 1-NN on frozen L2-normalised features;
  - attribution proxy (leave-2-species-out, the 5 CV pairs) for `similar` = prototypes vs CSLS.
Training features include 2 close-up crops per frame (like our training recipe).

usage: python tools/probe_backbones.py FRAMES_CSV OUT_DIR model1,model2,...
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bundle" / "src"))
from hamma.cv import make_closeups, make_splits  # noqa: E402

torch.set_num_threads(4)
frames_csv, out_dir, models = sys.argv[1], Path(sys.argv[2]), sys.argv[3].split(",")
out_dir.mkdir(parents=True, exist_ok=True)
fr = pd.read_csv(frames_csv)

# eval close-ups (1 per frame, same recipe as CV) + 2 training close-ups per frame (other seeds, wider scale)
ev_cl = make_closeups(fr, out_dir / "cl_eval", seed=11)
# make_closeups names files by frame stem -> one dir per seed keeps them apart
tr_cl = pd.concat([make_closeups(fr, out_dir / f"cl_tr{k}", seed=100 + k, scale=(0.02, 0.15)) for k in range(2)])

# organisers'-style look-alikes (DINOv2-B + CLIP-B/16 + ConvNeXt-B, from the Kaggle CV log), ranked
ALIKE = {0: [6, 9, 5, 2], 1: [0, 3, 2, 6], 2: [4, 6, 0, 5], 3: [9, 0, 6, 4], 4: [2, 6, 0, 3],
         5: [9, 0, 6, 2], 6: [0, 2, 4, 5], 7: [1, 2, 3, 4], 8: [3, 0, 9, 1], 9: [5, 3, 0, 6]}
W3 = np.array([1.0, 1 / math.log2(3), 1 / math.log2(4)])


@torch.no_grad()
def embed(model, cfg, paths, short):
    mean = torch.tensor(cfg["mean"]).view(3, 1, 1)
    std = torch.tensor(cfg["std"]).view(3, 1, 1)
    out = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        s = short / min(w, h)
        im = im.resize((max(32, round(w * s / 32) * 32), max(32, round(h * s / 32) * 32)), Image.BICUBIC)
        x = (torch.from_numpy(np.asarray(im, dtype=np.float32) / 255).permute(2, 0, 1) - mean) / std
        x = x.unsqueeze(0)
        out.append(F.normalize(model(x).float(), dim=1))
    return torch.cat(out).numpy()


def attribution(Xtr, ytr, Xun, yun, known, unseen, csls):
    P = np.stack([Xtr[ytr == c].mean(0) for c in known])
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    S = Xun @ P.T
    if csls:
        hub = np.array([(Xtr[ytr != c] @ P[j]).mean() for j, c in enumerate(known)])
        S = S - hub
    top3 = np.array(known)[np.argsort(-S, 1)[:, :3]]
    alikes = {a: [c for c in ALIKE[a] if c in known][:3] for a in unseen}
    res = []
    for a in unseen:
        b = [u for u in unseen if u != a][0]
        sc = []
        for lst in top3[yun == a]:
            own = sum(W3[j] for j in range(3) if lst[j] in alikes[a])
            oth = sum(W3[j] for j in range(3) if lst[j] in alikes[b])
            sc.append(1.0 if own > oth else 0.5 if own == oth else 0.0)
        res.append(np.mean(sc))
    return float(np.mean(res))


import timm  # noqa: E402

rows = []
for name in models:
    t = time.time()
    kw = {"img_size": 224} if "dinov2" in name else {}
    try:
        m = timm.create_model(name, pretrained=True, num_classes=0, **kw).eval()
    except Exception as e:  # noqa: BLE001
        print(f"SKIP {name}: {e!r}", flush=True)
        continue
    nparam = sum(p.numel() for p in m.parameters()) / 1e6
    cfg = m.pretrained_cfg
    short = 160
    cache = out_dir / f"feat_{name}.npz"
    if cache.exists():
        z = np.load(cache)
        Xf, Xc, Xt = z["Xf"], z["Xc"], z["Xt"]
    else:
        Xf = embed(m, cfg, fr.path.tolist(), short)
        Xc = embed(m, cfg, ev_cl.path.tolist(), short)
        Xt = embed(m, cfg, tr_cl.path.tolist(), short)
        np.savez(cache, Xf=Xf, Xc=Xc, Xt=Xt)
    y, fold, vid = fr.label.values, fr.cv_fold.values, fr.video_id.values
    ytc, foldtc = tr_cl.label.values, tr_cl.cv_fold.values
    res = {"lr_close": [], "lr_frames": [], "proto_close": [], "nn_close": []}
    for k in range(5):
        trm, evm = fold != k, fold == k
        trc = foldtc != k
        Xtr = np.concatenate([Xf[trm], Xt[trc]])
        ytr = np.concatenate([y[trm], ytc[trc]])
        labs = np.unique(y[evm])
        clf = LogisticRegression(C=2.0, max_iter=2000).fit(Xtr, ytr)
        res["lr_close"].append(f1_score(y[evm], clf.predict(Xc[evm]), labels=labs, average="macro"))
        res["lr_frames"].append(f1_score(y[evm], clf.predict(Xf[evm]), labels=labs, average="macro"))
        P = np.stack([Xtr[ytr == c].mean(0) if (ytr == c).any() else np.zeros(Xtr.shape[1]) for c in range(10)])
        res["proto_close"].append(f1_score(y[evm], (Xc[evm] @ P.T).argmax(1), labels=labs, average="macro"))
        nn = ytr[(Xc[evm] @ Xtr.T).argmax(1)]
        res["nn_close"].append(f1_score(y[evm], nn, labels=labs, average="macro"))
    att = {"proto": [], "csls": []}
    for pair in make_splits(0):
        known = [c for c in range(10) if c not in pair]
        trm = np.isin(y, known)
        Xtr = np.concatenate([Xf[trm], Xt[np.isin(ytc, known)]])
        ytr = np.concatenate([y[trm], ytc[np.isin(ytc, known)]])
        um = np.isin(y, pair)
        Xun = np.concatenate([Xf[um], Xc[um]])
        yun = np.concatenate([y[um], y[um]])
        for kind in att:
            att[kind].append(attribution(Xtr, ytr, Xun, yun, known, list(pair), kind == "csls"))
    row = {"model": name, "params_M": round(nparam, 2), **{k: round(float(np.mean(v)), 4) for k, v in res.items()},
           "attr_proto": round(float(np.mean(att["proto"])), 4), "attr_csls": round(float(np.mean(att["csls"])), 4),
           "attr_proto_splits": [round(a, 2) for a in att["proto"]], "attr_csls_splits": [round(a, 2) for a in att["csls"]],
           "sec": round(time.time() - t)}
    rows.append(row)
    print(row, flush=True)
    pd.DataFrame(rows).to_csv(out_dir / "probe_results.csv", index=False)
    del m
print(pd.DataFrame(rows).drop(columns=["attr_proto_splits", "attr_csls_splits"]).to_string())
