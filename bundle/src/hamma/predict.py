"""Prediction entry point (called by predict.sh). Every photo is processed on its own."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset

from .common import Net, components, decide, embed_multi, eval_tensor, get_device, load_config, log, prepare_bank, scales_of


class PhotoDS(Dataset):
    def __init__(self, files, shorts, mean, std):
        self.files, self.shorts, self.mean, self.std = files, list(shorts), mean, std

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with Image.open(self.files[i]) as im:
            return [eval_tensor(im, s, self.mean, self.std) for s in self.shorts]


def resolve_image_dir(data_dir: Path, some_id: str) -> Path:
    for d in (data_dir / "test", data_dir):
        if (d / f"{some_id}.jpg").exists():
            return d
    raise FileNotFoundError(f"cannot find {some_id}.jpg under {data_dir} or {data_dir / 'test'}")


def load_net(weights_dir: Path, device):
    path = weights_dir / "model.safetensors"
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata()
    classes = json.loads(meta["classes"])
    net = Net(meta["arch"], int(meta["num_classes"]), json.loads(meta["feature_hooks"]),
              aux_dims=json.loads(meta.get("aux_dims", "[]")), aux_hidden=int(meta.get("aux_hidden", 256)))
    net.load_state_dict(load_file(str(path)), strict=True)
    net = net.to(device).eval()
    return net, classes, json.loads(meta["mean"]), json.loads(meta["std"])


def load_model(weights_dir: Path, device):
    net, classes, mean, std = load_net(weights_dir, device)
    bank = prepare_bank(load_file(str(weights_dir / "feature_bank.safetensors")), len(classes), device)
    return net, bank, classes, mean, std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()

    cfg = load_config(a.config)
    device = get_device()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ids = pd.read_csv(a.test_csv, dtype={"id": str})["id"].tolist()
    img_dir = resolve_image_dir(Path(a.data), ids[0])
    net, bank, classes, mean, std = load_model(Path(a.weights), device)
    classes_t = torch.as_tensor(classes)

    dl = DataLoader(PhotoDS([img_dir / f"{i}.jpg" for i in ids], scales_of(cfg), mean, std),
                    batch_size=None, shuffle=False, num_workers=4)
    rows = []
    with torch.no_grad():
        for pid, x in zip(ids, dl):
            logits, feats = embed_multi(net, [v.unsqueeze(0).to(device) for v in x])
            comp = components(logits, feats, bank, k=cfg["knn_k"])
            lab, unk, sim = decide(comp, cfg["decision"])
            sim = classes_t[sim[0].cpu()].tolist()
            rows.append((pid, int(classes_t[lab[0].cpu()]), f"{float(unk[0]):.6f}", " ".join(map(str, sim))))
    pd.DataFrame(rows, columns=["id", "label", "unknown_score", "similar"]).to_csv(a.out, index=False)
    log(f"wrote {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
