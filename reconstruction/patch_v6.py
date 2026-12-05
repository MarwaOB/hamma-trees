"""v6 patch for hamma-trees @744bfd5. usage: python patch_v6.py BUNDLE_DIR
Every replacement must match exactly once (else it stops), so a changed upstream file can never be half-patched."""
import json, sys
from pathlib import Path

B = Path(sys.argv[1])
EDITS = []          # (relative file, old, new)
def edit(f, old, new): EDITS.append((f, old, new))

# ---------------------------------------------------------------- common.py
edit("src/hamma/common.py",
"# ----------------------------------------------------------------------------- transforms\nclass RandomRot180:",
'''def scales_of(cfg):
    """Short sides at which every image is embedded (test-time multi-scale). Old configs: [eval_short]."""
    return [int(s) for s in (cfg.get("eval_scales") or [cfg["eval_short"]])]


@torch.no_grad()
def embed_multi(net, xs):
    """xs: list of (B,3,H_i,W_i), one tensor per scale. Flip-TTA at every scale, averaged. One scale == embed_tta."""
    if len(xs) == 1:
        return embed_tta(net, xs[0])
    outs = [embed_tta(net, x) for x in xs]
    logits = sum(o[0] for o in outs) / len(outs)
    feats = {k: F.normalize(sum(o[1][k] for o in outs), dim=1) for k in outs[0][1]}
    return logits, feats


# ----------------------------------------------------------------------------- transforms
class RandomRot180:''')

edit("src/hamma/common.py",
"    return TF.normalize(TF.to_tensor(img), mean, std)\n\n\n# ----------------------------------------------------------------------------- bank / components",
'''    return TF.normalize(TF.to_tensor(img), mean, std)


def closeup_photo(img, rng, scale=(0.03, 0.15), out_short=600, quality=85):
    """Photo-like close-up of a cached frame: random 3:4 portrait crop covering `scale` of the frame, resized to
    600x800 and re-JPEG'd (same recipe as the CV close-ups). Used for bank entries that live in the test-photo domain."""
    img = img.convert("RGB")
    W, H = img.size
    a = rng.uniform(*scale)
    u, v = rng.uniform(size=2)
    h = min(H, math.sqrt(a * W * H * 4 / 3))
    w = min(W, h * 3 / 4)
    x0, y0 = u * (W - w), v * (H - h)
    out = img.resize((out_short, round(out_short * 4 / 3)), Image.BICUBIC, box=(x0, y0, x0 + w, y0 + h))
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ----------------------------------------------------------------------------- bank / components''')

# ---------------------------------------------------------------- train.py
edit("src/hamma/train.py",
"from .common import Net, draft_for_short, embed_tta, eval_tensor, get_device, load_config, log, seed_everything, train_transform",
"from .common import (Net, closeup_photo, draft_for_short, embed_multi, eval_tensor, get_device, load_config, log,\n                     scales_of, seed_everything, train_transform)")

edit("src/hamma/train.py",
'''class EvalDS(Dataset):
    def __init__(self, paths, short, mean, std):
        self.paths, self.short, self.mean, self.std = list(paths), short, mean, std

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return eval_tensor(draft_for_short(im, self.short), self.short, self.mean, self.std)
''',
'''class EvalDS(Dataset):
    """Whole image at one or several short sides (list of tensors). With crop_seeds: a photo-like close-up of it."""

    def __init__(self, paths, shorts, mean, std, crop_seeds=None, crop_scale=(0.03, 0.15)):
        self.paths, self.mean, self.std = list(paths), mean, std
        self.shorts = [shorts] if isinstance(shorts, int) else list(shorts)
        self.crop_seeds, self.crop_scale = crop_seeds, crop_scale

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            if self.crop_seeds is not None:
                im = closeup_photo(im, np.random.default_rng(int(self.crop_seeds[i])), self.crop_scale)
            else:
                im = draft_for_short(im, max(self.shorts))
            return [eval_tensor(im, s, self.mean, self.std) for s in self.shorts]
''')

edit("src/hamma/train.py",
"    step, stop = 0, False\n    for ep in range(cfg[\"epochs\"]):",
'''    lp_epochs = float(cfg.get("lp_epochs", 0))
    if lp_epochs > 0:
        # LP-FT (Kumar et al. 2022): fit the zero-initialised heads on FROZEN pretrained features first (BN in eval,
        # no dropout), so the later fine-tuning starts from a good head instead of distorting the features.
        trainable = [p for p in net.parameters() if p.requires_grad]
        lp_params = head + (list(net.aux.parameters()) if net.aux is not None else [])
        for p in trainable:
            p.requires_grad_(False)
        for p in lp_params:
            p.requires_grad_(True)
        opt_lp = torch.optim.AdamW(lp_params, lr=cfg.get("lp_lr", 2e-3), weight_decay=cfg["weight_decay"])
        n_lp = max(1, int(lp_epochs * (spe // bs)))
        sched_lp = torch.optim.lr_scheduler.LambdaLR(
            opt_lp, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, n_lp) / n_lp)))
        net.eval()
        t_lp, done, l_sum, a_sum, n_sum = time.time(), 0, 0.0, 0, 0
        while done < n_lp:
            for x, y in dl:
                x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
                y = y.to(device, non_blocking=True)
                targets = teachers(x) if teachers else None
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    logits, feats = net(x)
                loss = crit(logits.float(), y)
                if targets:
                    parts = torch.split(feats["t"] * math.sqrt(len(targets)), net.aux_dims, dim=1)
                    loss = loss + cfg["distill_weight"] * sum(
                        (1 - (p * t).sum(1)).mean() for p, t in zip(parts, targets)) / len(targets)
                opt_lp.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt_lp)
                scaler.update()
                sched_lp.step()
                l_sum += loss.item() * len(y)
                a_sum += (logits.argmax(1) == y).sum().item()
                n_sum += len(y)
                done += 1
                if done >= n_lp:
                    break
        for p in trainable:
            p.requires_grad_(True)
        log(f"  LP warm-up: {n_lp} steps, loss {l_sum / n_sum:.4f} acc {a_sum / n_sum:.3f} [{time.time() - t_lp:.0f}s]")

    step, stop = 0, False
    for ep in range(cfg["epochs"]):''')

edit("src/hamma/train.py",
'''@torch.no_grad()
def embed_paths(net, paths, short, mean, std, device, bs=64):
    """Embeds same-sized images with TTA. Returns logits and dict of features (CPU float)."""
    nw = num_workers()
    dl = DataLoader(EvalDS(paths, short, mean, std), batch_size=bs, num_workers=nw, shuffle=False)
    L, Fs = [], {}
    net.eval()
    for x in dl:
        lo, fe = embed_tta(net, x.to(device).to(memory_format=torch.channels_last))''',
'''@torch.no_grad()
def embed_paths(net, paths, shorts, mean, std, device, bs=64, crop_seeds=None, crop_scale=(0.03, 0.15)):
    """Embeds same-sized images with flip-TTA at one or several scales. Returns logits and dict of features (CPU)."""
    nw = num_workers()
    dl = DataLoader(EvalDS(paths, shorts, mean, std, crop_seeds, crop_scale), batch_size=bs, num_workers=nw,
                    shuffle=False)
    L, Fs = [], {}
    net.eval()
    for xs in dl:
        lo, fe = embed_multi(net, [x.to(device).to(memory_format=torch.channels_last) for x in xs])''')

edit("src/hamma/train.py",
'''def build_bank(net, paths, labels, videos, cfg, mean, std, device):
    _, feats = embed_paths(net, paths, cfg["eval_short"], mean, std, device)
    vid_codes = {v: i for i, v in enumerate(sorted(set(videos)))}
    return {
        **{"feat_" + k: v.half().contiguous() for k, v in feats.items()},
        "label": torch.as_tensor(np.asarray(labels), dtype=torch.int64),
        "video": torch.as_tensor([vid_codes[v] for v in videos], dtype=torch.int64),
    }''',
'''def select_bank_rows(labels, videos, per_class):
    """Deterministic class- and video-balanced subset of frame indices: no class owns a bigger bank than another,
    so best-match (classmax) and kNN scores stop favouring classes with more frames."""
    labels, videos = np.asarray(labels), np.asarray(videos)
    keep = []
    for c in np.unique(labels):
        vids = np.unique(videos[labels == c])
        q = max(1, per_class // len(vids))
        for v in vids:
            idx = np.flatnonzero((labels == c) & (videos == v))
            keep += idx[np.linspace(0, len(idx) - 1, min(q, len(idx))).astype(int)].tolist()
    return np.array(sorted(set(keep)), dtype=np.int64)


def build_bank(net, paths, labels, videos, cfg, mean, std, device):
    """Bank = full frames + `bank_closeups` photo-like close-ups per frame (test photos are close-ups, so the bank
    must contain the same kind of images), all embedded with the same multi-scale TTA as the test photos."""
    paths, labels, videos = list(paths), np.asarray(labels), np.asarray(videos)
    if cfg.get("bank_per_class"):
        sel = select_bank_rows(labels, videos, int(cfg["bank_per_class"]))
        paths, labels, videos = [paths[i] for i in sel], labels[sel], videos[sel]
    shorts = scales_of(cfg)
    _, feats = embed_paths(net, paths, shorts, mean, std, device)
    parts, kinds = [feats], [np.zeros(len(paths), dtype=np.int64)]
    for k in range(int(cfg.get("bank_closeups", 0))):
        seeds = np.arange(len(paths)) + 1_000_003 * (k + 1) + int(cfg.get("bank_seed", 1234))
        _, f = embed_paths(net, paths, shorts, mean, std, device, crop_seeds=seeds,
                           crop_scale=tuple(cfg.get("bank_closeup_scale", (0.03, 0.15))))
        parts.append(f)
        kinds.append(np.ones(len(paths), dtype=np.int64))
    feats = {k: torch.cat([p[k] for p in parts]) for k in feats}
    labels, videos = np.tile(labels, len(parts)), np.tile(videos, len(parts))
    vid_codes = {v: i for i, v in enumerate(sorted(set(videos.tolist())))}
    return {
        **{"feat_" + k: v.half().contiguous() for k, v in feats.items()},
        "label": torch.as_tensor(labels, dtype=torch.int64),
        "video": torch.as_tensor([vid_codes[v] for v in videos.tolist()], dtype=torch.int64),
        "kind": torch.as_tensor(np.concatenate(kinds), dtype=torch.int64),
    }''')

edit("src/hamma/train.py",
'        bank_df = frames.iloc[::cfg["bank_stride"]]\n',
'        bank_df = frames if cfg.get("bank_per_class") else frames.iloc[::cfg["bank_stride"]]\n')

# ---------------------------------------------------------------- predict.py
edit("src/hamma/predict.py",
"from .common import Net, components, decide, embed_tta, eval_tensor, get_device, load_config, log, prepare_bank",
"from .common import Net, components, decide, embed_multi, eval_tensor, get_device, load_config, log, prepare_bank, scales_of")
edit("src/hamma/predict.py",
'''    def __init__(self, files, short, mean, std):
        self.files, self.short, self.mean, self.std = files, short, mean, std
''',
'''    def __init__(self, files, shorts, mean, std):
        self.files, self.shorts, self.mean, self.std = files, list(shorts), mean, std
''')
edit("src/hamma/predict.py",
"            return eval_tensor(im, self.short, self.mean, self.std)",
"            return [eval_tensor(im, s, self.mean, self.std) for s in self.shorts]")
edit("src/hamma/predict.py",
'''def load_model(weights_dir: Path, device):
    path = weights_dir / "model.safetensors"''',
'''def load_net(weights_dir: Path, device):
    path = weights_dir / "model.safetensors"''')
edit("src/hamma/predict.py",
'''    net = net.to(device).eval()
    bank = prepare_bank(load_file(str(weights_dir / "feature_bank.safetensors")), len(classes), device)
    return net, bank, classes, json.loads(meta["mean"]), json.loads(meta["std"])
''',
'''    net = net.to(device).eval()
    return net, classes, json.loads(meta["mean"]), json.loads(meta["std"])


def load_model(weights_dir: Path, device):
    net, classes, mean, std = load_net(weights_dir, device)
    bank = prepare_bank(load_file(str(weights_dir / "feature_bank.safetensors")), len(classes), device)
    return net, bank, classes, mean, std
''')
edit("src/hamma/predict.py",
'PhotoDS([img_dir / f"{i}.jpg" for i in ids], cfg["eval_short"], mean, std)',
'PhotoDS([img_dir / f"{i}.jpg" for i in ids], scales_of(cfg), mean, std)')
edit("src/hamma/predict.py",
"            logits, feats = embed_tta(net, x.unsqueeze(0).to(device))",
"            logits, feats = embed_multi(net, [v.unsqueeze(0).to(device) for v in x])")

# ---------------------------------------------------------------- cv.py
edit("src/hamma/cv.py",
"from .common import (MATRIX_KEYS, SCALAR_KEYS, components, combine_matrix, combine_scalar, get_device,\n                     load_config, log, prepare_bank)",
"from .common import (MATRIX_KEYS, SCALAR_KEYS, components, combine_matrix, combine_scalar, get_device,\n                     load_config, log, prepare_bank, scales_of)")
edit("src/hamma/cv.py",
'''        bank = prepare_bank(build_bank(net, tr.path.iloc[::cfg["bank_stride"]].tolist(),
                                       tr.label.map(remap).iloc[::cfg["bank_stride"]].tolist(),
                                       tr.video_id.iloc[::cfg["bank_stride"]].tolist(), cfg, mean, std, device),
                            len(known), device)''',
'''        bk = tr if cfg.get("bank_per_class") else tr.iloc[::cfg["bank_stride"]]
        bank = prepare_bank(build_bank(net, bk.path.tolist(), bk.label.map(remap).tolist(),
                                       bk.video_id.tolist(), cfg, mean, std, device), len(known), device)''')
edit("src/hamma/cv.py",
'lo, fe = embed_paths(net, sub.path.tolist(), cfg["eval_short"], mean, std, device)',
'lo, fe = embed_paths(net, sub.path.tolist(), scales_of(cfg), mean, std, device)')

# ---------------------------------------------------------------- train.sh (optional persistent frame cache for sweeps)
edit("train.sh",
'  --config "$HERE/config.json" --base "$HERE/base"',
'  --config "$HERE/config.json" --base "$HERE/base" ${HAMMA_CACHE:+--cache "$HAMMA_CACHE"}')

for f, old, new in EDITS:
    p = B / f
    s = p.read_text(encoding="utf-8")
    assert s.count(old) == 1, f"patch target not found exactly once in {f}: {old[:70]!r}"
    p.write_text(s.replace(old, new), encoding="utf-8")

# ---------------------------------------------------------------- new notebook-only helper
(B / "src/hamma/rebank.py").write_text('''"""Notebook-only: rebuild feature_bank.safetensors of ALREADY TRAINED weights under another config (eval_scales sweep).
usage: python -m hamma.rebank --weights W --frames CACHE/frames.csv --config CFG --out OUT_WEIGHTS"""
import argparse
import shutil
from pathlib import Path

import pandas as pd
from safetensors.torch import save_file

from .common import get_device, load_config
from .predict import load_net
from .train import build_bank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg, device = load_config(a.config), get_device()
    net, classes, mean, std = load_net(Path(a.weights), device)
    frames = pd.read_csv(a.frames)
    df = frames if cfg.get("bank_per_class") else frames.iloc[::cfg["bank_stride"]]
    bank = build_bank(net, df.path.tolist(), df.label.tolist(), df.video_id.tolist(), cfg, mean, std, device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(a.weights) / "model.safetensors", out / "model.safetensors")
    save_file(bank, str(out / "feature_bank.safetensors"))
    print("rebanked ->", out)


if __name__ == "__main__":
    main()
''', encoding="utf-8")

# ---------------------------------------------------------------- config
cp = B / "config.json"
cfg = json.loads(cp.read_text())
cfg.update({
    "eval_scales": [288, 384],           # multi-scale test-time views (flip at each); eval_short kept for old code
    "bank_per_class": 300, "bank_closeups": 2, "bank_closeup_scale": [0.03, 0.15], "bank_seed": 1234,
    "lp_epochs": 1, "lp_lr": 0.002,      # LP-FT warm-up
    "lr": 0.0003,                        # halved: less feature distortion
    "closeup_p": 0.5, "closeup_scale": [0.02, 0.15], "epochs": 6,   # = v4 training crops/epochs (isolates the changes)
    "time_budget_min": 19,               # training stops here; bank building (~2 min) must still fit in 25
})
cp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
print(f"v6 patch applied: {len(EDITS)} edits + rebank.py + config")