"""Exploration only (never part of the bundle): run a trained model on test photos under several
test-time views and save the per-photo decision components (small npz), to compare label rules.
usage: python tools/dump_test_components.py WEIGHTS_DIR DATA_DIR OUT.npz
"""
import sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bundle" / "src"))
from hamma.common import components, embed_tta  # noqa: E402
from hamma.predict import load_model  # noqa: E402

wdir, data, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
torch.set_num_threads(8)
dev = torch.device("cpu")
net, bank, classes, mean, std = load_model(wdir, dev)
ids = pd.read_csv(data / "test.csv", dtype={"id": str}).id.tolist()


def tens(img, short):
    w, h = img.size
    s = short / min(w, h)
    im = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.).permute(2, 0, 1)
    return ((x - torch.tensor(mean)[:, None, None]) / torch.tensor(std)[:, None, None]).unsqueeze(0)


def crops3(x):
    """3 overlapping squares along the long side."""
    _, _, H, W = x.shape
    s = min(H, W)
    if H >= W:
        return [x[:, :, o:o + s, :] for o in np.linspace(0, H - s, 3).astype(int)]
    return [x[:, :, :, o:o + s] for o in np.linspace(0, W - s, 3).astype(int)]


VIEWS = ["s224", "s288", "s384", "s288_crops"]
acc = {v: {} for v in VIEWS}
sizes = []
t0 = time.time()
with torch.no_grad():
    for n, pid in enumerate(ids):
        img = ImageOps.exif_transpose(Image.open(data / "test" / f"{pid}.jpg")).convert("RGB")
        sizes.append(img.size)
        for v in VIEWS:
            if v == "s288_crops":
                xs = crops3(tens(img, 288))
                outs = [embed_tta(net, x) for x in xs]
                lo = torch.stack([o[0] for o in outs]).mean(0)
                fe = {k: F.normalize(torch.stack([o[1][k] for o in outs]).mean(0), dim=1) for k in outs[0][1]}
            else:
                lo, fe = embed_tta(net, tens(img, int(v[1:])))
            comp = components(lo, fe, bank, k=10)
            for k, val in comp.items():
                acc[v].setdefault(k, []).append(val.numpy().astype(np.float32))
        if n % 256 == 0:
            print(n, f"{time.time() - t0:.0f}s", flush=True)
np.savez_compressed(out, ids=np.array(ids), sizes=np.array(sizes), classes=np.array(classes),
                    **{f"{v}__{k}": np.concatenate(x) for v in VIEWS for k, x in acc[v].items()})
print("saved", out, f"{time.time() - t0:.0f}s")
