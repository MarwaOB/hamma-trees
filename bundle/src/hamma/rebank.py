"""Notebook-only: rebuild feature_bank.safetensors of ALREADY TRAINED weights under another config (eval_scales sweep).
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
