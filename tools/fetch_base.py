"""Download the student backbone and all teachers into bundle/base/ + SOURCE.txt (repo, revision, url, sha256)."""
import hashlib, json, shutil, sys
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

bundle = Path(sys.argv[1])
cfg = json.loads((bundle / "config.json").read_text())
items = [(cfg["arch"], cfg["base_file"])] + [(t["arch"], t["file"]) for t in cfg.get("teachers", [])]
base = bundle / "base"
base.mkdir(parents=True, exist_ok=True)
lines = []
for arch, fname in items:
    repo = "timm/" + arch
    rev = HfApi().model_info(repo).sha
    src = hf_hub_download(repo, "model.safetensors", revision=rev)
    dst = base / fname
    shutil.copyfile(src, dst)
    sha = hashlib.sha256(dst.read_bytes()).hexdigest()
    role = "student backbone" if fname == cfg["base_file"] else "teacher (training only, not loaded by predict.sh)"
    lines.append(f"{dst.name}  [{role}]\n  source: Hugging Face repo {repo}, file model.safetensors (renamed), "
                 f"revision {rev}\n  url: https://huggingface.co/{repo}/resolve/{rev}/model.safetensors\n  sha256: {sha}\n")
(base / "SOURCE.txt").write_text("\n".join(lines))
print((base / "SOURCE.txt").read_text())
