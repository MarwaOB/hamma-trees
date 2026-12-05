"""Training entry point (called by train.sh) + reusable train_model / build_bank."""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .common import (Net, closeup_photo, draft_for_short, embed_multi, eval_tensor, get_device, load_config, log,
                     scales_of, seed_everything, train_transform)
from .frames import extract_all


class FrameDS(Dataset):
    def __init__(self, paths, labels, tf):
        self.paths, self.labels, self.tf = list(paths), list(labels), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.tf(im)  # first transform (ZoomCrop) decodes, in JPEG draft mode when possible
        return x, self.labels[i]


class EvalDS(Dataset):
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


def _worker_init(_):
    import random
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


def num_workers():
    return int(os.environ.get("HAMMA_WORKERS", min(8, os.cpu_count() or 1)))


class Teachers:
    """Frozen pretrained models (training only). Embeds a student-normalised batch, one L2-normed vector each."""

    def __init__(self, specs, base_dir, device, student_mean, student_std, size=224):
        import timm
        self.models, self.dims, self.size = [], [], size
        self.s_mean = torch.tensor(student_mean, device=device).view(1, 3, 1, 1)
        self.s_std = torch.tensor(student_std, device=device).view(1, 3, 1, 1)
        for sp in specs:
            m = timm.create_model(sp["arch"], pretrained=True, num_classes=0,
                                  pretrained_cfg_overlay=dict(file=str(Path(base_dir) / sp["file"])),
                                  **sp.get("kwargs", {}))
            self.dtype = torch.float16 if device.type == "cuda" else torch.float32
            m = m.eval().to(device=device, dtype=self.dtype)
            for p in m.parameters():
                p.requires_grad_(False)
            mean = torch.tensor(m.pretrained_cfg["mean"], device=device).view(1, 3, 1, 1)
            std = torch.tensor(m.pretrained_cfg["std"], device=device).view(1, 3, 1, 1)
            self.models.append((m, mean, std))
            self.dims.append(m.num_features)
            log(f"  teacher {sp['arch']}: {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M params, dim {m.num_features}")

    @torch.no_grad()
    def __call__(self, x):
        raw = x.float() * self.s_std + self.s_mean
        raw = F.interpolate(raw, size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
        out = []
        for m, mean, std in self.models:
            out.append(F.normalize(m(((raw - mean) / std).to(self.dtype)).float(), dim=1))
        return out


def train_model(paths, labels, videos, num_classes, cfg, base_dir, seed, device, deadline=None):
    """Fine-tunes the backbone (+ optional teacher distillation). labels in 0..num_classes-1.
    Returns (net, mean, std)."""
    seed_everything(seed)
    use_amp = device.type == "cuda"
    teachers = None
    if cfg.get("teachers") and cfg.get("distill_weight", 0) > 0:
        # teachers need the student's normalisation, known from its pretrained config
        from timm.models import get_pretrained_cfg
        pc = get_pretrained_cfg(cfg["arch"]).to_dict()
        teachers = Teachers(cfg["teachers"], base_dir, device, pc["mean"], pc["std"])
    net = Net(cfg["arch"], num_classes, cfg["feature_hooks"], pretrained_file=Path(base_dir) / cfg["base_file"],
              drop_rate=cfg["drop_rate"], drop_path_rate=cfg["drop_path_rate"],
              aux_dims=teachers.dims if teachers else None, aux_hidden=cfg.get("aux_hidden", 256))
    frozen = net.freeze_first_blocks(cfg.get("freeze_blocks", 0))
    mean, std = list(net.m.pretrained_cfg["mean"]), list(net.m.pretrained_cfg["std"])
    clf = net.m.get_classifier()  # new head: timm's goog init is large (+-1/sqrt(10)); start from zero
    nn.init.zeros_(clf.weight)
    nn.init.zeros_(clf.bias)
    net = net.to(device).to(memory_format=torch.channels_last)
    # weight-space variants (no extra parameters): pretrained snapshot for WiSE-FT, EMA of the weights
    pre_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    ema_decay = float(cfg.get("ema_decay", 0.0))
    ema_state = {k: v.detach().clone() for k, v in net.state_dict().items()} if ema_decay > 0 else None

    labels = np.asarray(labels)
    videos = np.asarray(videos)
    # every class equal, every video equal inside its class
    w = np.zeros(len(labels))
    for c in np.unique(labels):
        vids = np.unique(videos[labels == c])
        for v in vids:
            m = videos == v
            w[m] = 1.0 / (len(vids) * m.sum())
    g = torch.Generator().manual_seed(seed)
    bs = cfg["batch_size"]
    spe = cfg["samples_per_epoch"] // bs * bs
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=spe,
                                    replacement=True, generator=g)
    nw = num_workers()
    dl = DataLoader(FrameDS(paths, labels.tolist(), train_transform(cfg, mean, std)), batch_size=bs,
                    sampler=sampler, num_workers=nw, pin_memory=device.type == "cuda", drop_last=True,
                    worker_init_fn=_worker_init, persistent_workers=nw > 0, generator=g)

    head = list(net.m.get_classifier().parameters())
    head_ids = {id(p) for p in head}
    decay, no_decay = [], []
    for n_, p in net.named_parameters():
        if id(p) in head_ids or not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 else decay).append(p)
    lr = cfg["lr"]
    opt = torch.optim.AdamW([
        {"params": decay, "weight_decay": cfg["weight_decay"], "lr": lr},
        {"params": no_decay, "weight_decay": 0.0, "lr": lr},
        {"params": head, "weight_decay": cfg["weight_decay"], "lr": lr * cfg["head_lr_mult"]},
    ])
    total = cfg["epochs"] * (spe // bs)
    warm = max(1, int(cfg["warmup_frac"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])

    lp_epochs = float(cfg.get("lp_epochs", 0))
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
    for ep in range(cfg["epochs"]):
        net.train()
        for mod in frozen:  # keep pretrained BN statistics in the frozen part
            mod.eval()
        t, tl, tc, tn, td = time.time(), 0.0, 0, 0, 0.0
        for x, y in dl:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            targets = teachers(x) if teachers else None
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits, feats = net(x)
            loss = crit(logits.float(), y)
            if targets:
                parts = torch.split(feats["t"] * math.sqrt(len(targets)), net.aux_dims, dim=1)
                dl_ = sum((1 - (p * t).sum(1)).mean() for p, t in zip(parts, targets)) / len(targets)
                loss = loss + cfg["distill_weight"] * dl_
                td += dl_.item() * len(y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if ema_state is not None:
                d = min(ema_decay, (1 + step) / (10 + step))
                with torch.no_grad():
                    for k, v in net.state_dict().items():
                        if v.dtype.is_floating_point:
                            ema_state[k].mul_(d).add_(v.detach(), alpha=1 - d)
                        else:
                            ema_state[k].copy_(v)
            tl += loss.item() * len(y)
            tc += (logits.argmax(1) == y).sum().item()
            tn += len(y)
            if deadline is not None and time.time() > deadline:
                stop = True
                break
        mem = torch.cuda.max_memory_allocated() / 2**30 if use_amp else 0.0
        log(f"  epoch {ep + 1}/{cfg['epochs']} loss {tl / max(tn, 1):.4f} distill {td / max(tn, 1):.4f} "
            f"acc {tc / max(tn, 1):.3f} "
            f"{tn / (time.time() - t):.0f} img/s  maxmem {mem:.2f} GB")
        if stop:
            log(f"  !! time budget reached at step {step}/{total}, stopping early")
            break
    net.eval()
    net.final_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.ema_state = ema_state
    net.pre_state = pre_state
    del teachers
    if use_amp:
        torch.cuda.empty_cache()
    return net, mean, std


def variant_name(v):
    return v["source"] + ("" if float(v.get("alpha", 1.0)) == 1.0 else f"_wise{float(v['alpha']):g}")


@torch.no_grad()
def apply_variant(net, variant):
    """Loads final or EMA weights, optionally blended toward the pretrained backbone (WiSE-FT):
    backbone = alpha * trained + (1 - alpha) * pretrained. The new classifier and the distillation head
    have no pretrained counterpart and are kept as trained."""
    src = variant.get("source", "final")
    base = net.ema_state if src == "ema" else net.final_state
    if base is None:
        raise ValueError(f"variant {variant} needs ema_decay > 0")
    alpha = float(variant.get("alpha", 1.0))
    cls = "m." + net.m.pretrained_cfg.get("classifier", "classifier")
    new = {}
    for k, v in base.items():
        if alpha != 1.0 and k.startswith("m.") and not k.startswith(cls) and v.dtype.is_floating_point:
            new[k] = alpha * v + (1 - alpha) * net.pre_state[k]
        else:
            new[k] = v
    net.load_state_dict(new)
    net.eval()
    return net


@torch.no_grad()
def embed_paths(net, paths, shorts, mean, std, device, bs=64, crop_seeds=None, crop_scale=(0.03, 0.15)):
    """Embeds same-sized images with flip-TTA at one or several scales. Returns logits and dict of features (CPU)."""
    nw = num_workers()
    dl = DataLoader(EvalDS(paths, shorts, mean, std, crop_seeds, crop_scale), batch_size=bs, num_workers=nw,
                    shuffle=False)
    L, Fs = [], {}
    net.eval()
    for xs in dl:
        lo, fe = embed_multi(net, [x.to(device).to(memory_format=torch.channels_last) for x in xs])
        L.append(lo.cpu())
        for k, v in fe.items():
            Fs.setdefault(k, []).append(v.cpu())
    return torch.cat(L), {k: torch.cat(v) for k, v in Fs.items()}


def select_bank_rows(labels, videos, per_class):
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
    }


def save_weights(net, bank, mean, std, cfg, classes, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}
    meta = {"arch": cfg["arch"], "aux_dims": json.dumps(net.aux_dims), "aux_hidden": str(cfg.get("aux_hidden", 256)), "feature_hooks": json.dumps(cfg["feature_hooks"]), "num_classes": str(len(classes)),
            "classes": json.dumps([int(c) for c in classes]), "mean": json.dumps(mean), "std": json.dumps(std)}
    save_file(sd, str(out_dir / "model.safetensors"), metadata=meta)
    save_file(bank, str(out_dir / "feature_bank.safetensors"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--cache", default=None, help="frame cache dir (default: temp dir, deleted)")
    ap.add_argument("--override", action="append", default=[])
    a = ap.parse_args()

    t0 = time.time()
    cfg = load_config(a.config, a.override)
    device = get_device()
    torch.backends.cudnn.benchmark = True
    log(f"device {device}, seed {a.seed}")
    for f in [cfg["base_file"]] + [t["file"] for t in cfg.get("teachers", [])]:
        assert (Path(a.base) / f).exists(), f"missing pretrained file {Path(a.base) / f}"

    tmp = a.cache is None
    cache = Path(a.cache or tempfile.mkdtemp(prefix="hamma_frames_"))
    try:
        if (cache / "frames.csv").exists():  # reuse an explicit cache (local experiments only)
            frames = pd.read_csv(cache / "frames.csv")
        else:
            frames = extract_all(a.data, cache, cfg["frame_stride"], cfg["cache_short"], cfg["cache_quality"])
            if not tmp:
                frames.to_csv(cache / "frames.csv", index=False)
        log(f"extracted {len(frames)} frames from {frames.video_id.nunique()} videos in {time.time() - t0:.0f}s")
        deadline = t0 + cfg["time_budget_min"] * 60
        net, mean, std = train_model(frames.path, frames.label, frames.video_id, 10, cfg, a.base,
                                     a.seed, device, deadline=deadline)
        log(f"trained at {time.time() - t0:.0f}s")
        variant = cfg.get("variant", {"source": "final", "alpha": 1.0})
        apply_variant(net, variant)
        log(f"weights variant: {variant_name(variant)}")
        bank_df = frames if cfg.get("bank_per_class") else frames.iloc[::cfg["bank_stride"]]
        bank = build_bank(net, bank_df.path.tolist(), bank_df.label.tolist(), bank_df.video_id.tolist(),
                          cfg, mean, std, device)
        save_weights(net, bank, mean, std, cfg, list(range(10)), a.out)
        log(f"done in {time.time() - t0:.0f}s -> {a.out}")
    finally:
        if tmp:
            shutil.rmtree(cache, ignore_errors=True)


if __name__ == "__main__":
    main()
