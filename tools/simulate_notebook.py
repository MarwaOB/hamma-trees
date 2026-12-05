"""Runs every code cell of notebooks/hamma_kaggle.ipynb locally (CPU), with Kaggle paths remapped
and the config shrunk to tiny values, to prove the notebook runs top to bottom.

usage: python tools/simulate_notebook.py DATA_DIR WORK_DIR
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, WORK = sys.argv[1], str(Path(sys.argv[2]).resolve())
TMP = str(Path(WORK) / "tmp")
os.makedirs(TMP, exist_ok=True)
os.environ.setdefault("HAMMA_WORKERS", "2")
TINY = {"frame_stride": 60, "train_hw": [96, 72], "eval_short": 96, "epochs": 1,
        "samples_per_epoch": 64, "batch_size": 16}

nb = json.loads((ROOT / "notebooks" / "hamma_kaggle.ipynb").read_text(encoding="utf-8"))
g = {"__name__": "__main__"}
os.makedirs(WORK, exist_ok=True)
os.chdir(WORK)
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    src = src.replace("glob.glob('/kaggle/input/**/train_videos.csv', recursive=True)", repr([DATA + "/train_videos.csv"]))
    src = src.replace("WORK = '/kaggle/working'", f"WORK = {WORK!r}")
    src = src.replace("/tmp/", Path(TMP).as_posix() + "/")
    src = src.replace("run('chmod +x bundle/train.sh bundle/predict.sh')", "pass")
    src = src.replace("CV_SPLITS = 5", "CV_SPLITS = 2")
    src = src.replace("'--write-config'", "'--proxies', 'resnet18.a1_in1k,vit_small_patch14_dinov2.lvd142m', '--write-config'")
    if src.startswith("%%writefile"):
        first, body = src.split("\n", 1)
        path = Path(first.split(" ", 1)[1])
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.as_posix() == "bundle/config.json":
            cfg = json.loads(body)
            cfg.update(TINY)
            body = json.dumps(cfg, indent=1) + "\n"
        path.write_text(body, encoding="utf-8", newline="\n")
        continue
    print(f"\n===== cell {i} =====", flush=True)
    exec(compile(src, f"cell{i}", "exec"), g)
print("\nNOTEBOOK SIMULATION OK")
