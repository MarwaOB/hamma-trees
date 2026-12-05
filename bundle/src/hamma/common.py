"""Shared code: config, model, transforms, open-set components and decisions."""
from __future__ import annotations

import io
import json
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps

# ----------------------------------------------------------------------------- config / misc
def load_config(path, overrides=None):
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    for ov in overrides or []:
        k, v = ov.split("=", 1)
        cfg[k] = json.loads(v)
    return cfg


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- model
class Net(nn.Module):
    """timm classifier that also returns pooled features: 'f' (penultimate) + one per hooked module."""

    def __init__(self, arch, num_classes, hooks=None, pretrained_file=None, drop_rate=0.0, drop_path_rate=0.0,
                 aux_dims=None, aux_hidden=256):
        super().__init__()
        kw = dict(num_classes=num_classes, drop_rate=drop_rate, drop_path_rate=drop_path_rate)
        if pretrained_file:
            self.m = timm.create_model(arch, pretrained=True,
                                       pretrained_cfg_overlay=dict(file=str(pretrained_file)), **kw)
        else:
            self.m = timm.create_model(arch, pretrained=False, **kw)
        self.hooks = dict(hooks or {})
        self._out = {}
        mods = dict(self.m.named_modules())
        for name, mod_name in self.hooks.items():
            mods[mod_name].register_forward_hook(self._make_hook(name))
        # distillation head: predicts the (concatenated) embeddings of frozen teachers -> feature space 't'
        self.aux_dims = list(aux_dims or [])
        self.aux = None
        if self.aux_dims:
            nf = self.m.num_features
            self.aux = nn.Sequential(nn.Linear(nf, aux_hidden), nn.GELU(), nn.Linear(aux_hidden, sum(self.aux_dims)))

    def _make_hook(self, name):
        def hook(module, inp, out):
            self._out[name] = out
        return hook

    def freeze_first_blocks(self, n):
        """Freezes stem + blocks[:n] (weights and BN statistics). Returns the frozen modules."""
        frozen = [self.m.conv_stem, self.m.bn1] + [self.m.blocks[i] for i in range(n)]
        for mod in frozen:
            for p in mod.parameters():
                p.requires_grad_(False)
        return frozen

    def forward(self, x):
        fmap = self.m.forward_features(x)
        feat = self.m.forward_head(fmap, pre_logits=True)
        logits = self.m.get_classifier()(feat)
        feats = {"f": feat}
        for name in self.hooks:
            feats[name] = self._out.pop(name).float().mean((2, 3))
        if self.aux is not None:
            parts = torch.split(self.aux(feat).float(), self.aux_dims, dim=1)
            # each teacher slice unit-norm, whole vector unit-norm -> teachers weigh equally in cosine
            feats["t"] = torch.cat([F.normalize(q, dim=1) for q in parts], 1) / math.sqrt(len(parts))
        return logits, feats


@torch.no_grad()
def embed_tta(net, x):
    """x: (B,3,H,W). Averages original + h-flip. Returns logits and dict of L2-normalised features."""
    lo1, f1 = net(x)
    lo2, f2 = net(torch.flip(x, dims=[3]))
    logits = (lo1.float() + lo2.float()) / 2
    feats = {k: F.normalize(F.normalize(f1[k].float(), dim=1) + F.normalize(f2[k].float(), dim=1), dim=1)
             for k in f1}
    return logits, feats


def scales_of(cfg):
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
class RandomRot180:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        return img.transpose(Image.Transpose.ROTATE_180) if random.random() < self.p else img


class RandomJPEG:
    def __init__(self, p=0.5, qmin=35, qmax=95):
        self.p, self.qmin, self.qmax = p, qmin, qmax

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(self.qmin, self.qmax))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class ZoomCrop:
    """RandomResizedCrop on a not-yet-decoded JPEG. With probability p_close the crop is a close-up
    (area fraction in close_scale): test photos are mostly single leaves / bark, the videos are whole trees.
    JPEG draft mode decodes at 1/2, 1/4, 1/8 size when the crop does not need full resolution (speed)."""

    def __init__(self, size, scale, close_scale=None, p_close=0.0, ratio=(0.55, 1.0)):
        self.size, self.scale, self.close_scale, self.p_close, self.ratio = size, scale, close_scale, p_close, ratio

    def __call__(self, img):
        h_out, w_out = self.size
        scale = self.close_scale if self.close_scale and random.random() < self.p_close else self.scale
        W, H = img.size
        i, j, h, w = T.RandomResizedCrop.get_params(torch.empty(1, H, W), list(scale), list(self.ratio))
        f = min(h / h_out, w / w_out)
        r = 1
        while r < 8 and f >= 2 * r:
            r *= 2
        if r > 1 and getattr(img, "format", None) == "JPEG":
            img.draft("RGB", (W // r, H // r))
        img = img.convert("RGB")
        sx, sy = img.size[0] / W, img.size[1] / H
        box = (j * sx, i * sy, (j + w) * sx, (i + h) * sy)
        return img.resize((w_out, h_out), Image.BICUBIC, box=box)


def draft_for_short(img, short):
    """Decode a JPEG at the smallest 1/2^k size whose short side is still >= short (speed, deterministic)."""
    if getattr(img, "format", None) == "JPEG":
        W, H = img.size
        k = short / min(W, H)
        if k < 1:
            img.draft("RGB", (math.ceil(W * k), math.ceil(H * k)))
    return img


def train_transform(cfg, mean, std):
    h, w = cfg["train_hw"]
    return T.Compose([
        ZoomCrop((h, w), tuple(cfg["crop_scale"]), tuple(cfg.get("closeup_scale", (0.02, 0.15))),
                 cfg.get("closeup_p", 0.0)),
        RandomRot180(0.5),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.35, 0.35, 0.3, 0.03)], p=0.8),
        T.RandomGrayscale(0.05),
        T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=0.2),
        RandomJPEG(0.5, 35, 95),
        T.ToTensor(),
        T.Normalize(mean, std),
        T.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])


def eval_tensor(img: Image.Image, short: int, mean, std):
    """Whole image, short side resized to `short`, aspect kept (no crop)."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    s = short / min(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    img = img.resize((nw, nh), Image.BICUBIC)
    return TF.normalize(TF.to_tensor(img), mean, std)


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


# ----------------------------------------------------------------------------- bank / components
SPACES = ("f", "m", "e", "t")
MATRIX_KEYS = ("prob",) + tuple(f"{k}_{s}" for s in SPACES for k in ("proto", "classmax", "csls"))
SCALAR_KEYS = ("msp_u", "mls_u", "energy_u") + tuple(f"{k}_{s}" for s in SPACES for k in ("knn", "knn1", "protou"))


def prepare_bank(raw, num_classes, device):
    """raw: dict from feature_bank.safetensors (feat_<space>, label) -> tensors on device + prototypes."""
    label_cpu = raw["label"].long().cpu()
    bank = {"label": label_cpu.to(device), "spaces": []}
    for key in sorted(raw):
        if not key.startswith("feat_"):
            continue
        s = key[5:]
        feat = raw[key].float().cpu()
        # prototypes on CPU in float64: CUDA index_add_ uses atomics -> run-to-run bit noise
        protos = torch.zeros(num_classes, feat.shape[1], dtype=torch.float64)
        protos.index_add_(0, label_cpu, feat.double())
        P = F.normalize(protos, dim=1)
        # hubness of each class (CSLS): mean cosine of its prototype to frames of the OTHER classes.
        # Attribution only rewards look-alikes the unseen species does not share with others,
        # so classes that look like everything (hubs) should rank lower in `similar`.
        sims = feat.double() @ P.T
        other = label_cpu.unsqueeze(1) != torch.arange(num_classes).unsqueeze(0)
        hub = (sims * other).sum(0) / other.sum(0).clamp(min=1)
        bank["feat_" + s] = feat.to(device)
        bank["proto_" + s] = P.float().to(device)
        bank["hub_" + s] = hub.float().to(device)
        bank["spaces"].append(s)
    return bank


@torch.no_grad()
def components(logits, feats, bank, k=10, chunk=256):
    """All open-set components for a batch of images (each row depends only on its own image)."""
    out = {}
    C = logits.shape[1]

    def add(key, v):
        out.setdefault(key, []).append(v)

    for s in range(0, logits.shape[0], chunk):
        lo = logits[s:s + chunk]
        n = lo.shape[0]
        prob = lo.softmax(1)
        add("prob", prob)
        add("msp_u", 1 - prob.max(1).values)
        add("mls_u", -lo.max(1).values)
        add("energy_u", -torch.logsumexp(lo, 1))
        for name in bank["spaces"]:
            q = feats[name][s:s + chunk]
            sims = q @ bank["feat_" + name].T
            top = sims.topk(min(k, sims.shape[1]), dim=1).values
            add("knn_" + name, 1 - top.mean(1))
            add("knn1_" + name, 1 - top[:, 0])
            cm = torch.full((n, C), -2.0, device=sims.device)
            cm.scatter_reduce_(1, bank["label"].unsqueeze(0).expand(n, -1), sims, reduce="amax")
            add("classmax_" + name, cm)
            ps = q @ bank["proto_" + name].T
            add("proto_" + name, ps)
            add("csls_" + name, ps - bank["hub_" + name].unsqueeze(0))
            add("protou_" + name, 1 - ps.max(1).values)
    return {key: torch.cat(v) for key, v in out.items()}


def _rowz(M):
    return (M - M.mean(1, keepdim=True)) / (M.std(1, keepdim=True) + 1e-6)


def combine_matrix(comp, weights):
    return sum(float(w) * _rowz(comp[k].float()) for k, w in weights.items())


def combine_scalar(comp, weights):
    return sum(float(w) * comp[k].float() for k, w in weights.items())


def decide(comp, decision):
    """Returns label (N,), unknown score (N,), similar (N,3) as class indices of the model."""
    label = combine_matrix(comp, decision["label"]).argmax(1)
    unknown = torch.nan_to_num(combine_scalar(comp, decision["unknown"]), nan=0.0, posinf=1e6, neginf=-1e6)
    similar = combine_matrix(comp, decision["similar"]).topk(3, dim=1).indices
    return label, unknown, similar
