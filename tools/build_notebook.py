"""Builds notebooks/hamma_kaggle.ipynb from the bundle source files (single source of truth)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "bundle"
FILES = ["config.json", "train.sh", "predict.sh", "src/hamma/__init__.py", "src/hamma/common.py",
         "src/hamma/frames.py", "src/hamma/train.py", "src/hamma/predict.py", "src/hamma/cv.py"]

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


md("""
# ETC EXAI – Hamma Trees: CV + final train + predict + bundle

**Before running:** Accelerator = **GPU (T4 or P100)**, **Internet = ON**, competition data added as input.
Best: **Save Version → Save & Run All (Commit)**. It runs on Kaggle's servers, so a WiFi cut does not kill it; the outputs then appear under the version's *Output* tab.
About 85 min with CV (default), about 17 min with `RUN_CV = False`.

Outputs in `/kaggle/working`: `submission.csv`, `bundle.zip`, `bundle.sha256`, `cv/cv_summary.json`.
""")

code("""
RUN_CV = True        # open-set CV (frames + photo-like close-ups) that re-picks the decision weights in config.json
RUN_BASELINE = False # True = also retrain v4 on the same splits (+~40 min); not needed, v4's CV numbers on these exact splits are printed below
BASELINE = ['closeup_p=0.5', 'closeup_scale=[0.02,0.15]', 'epochs=6', 'eval_short=288']  # = v4
CV_SPLITS = 5        # keep 5: split 2 (species 3+5) has identical look-alikes, attribution there is always 0.5
SEED = 0
""")

code("""
import subprocess, sys, os, glob, time, json, hashlib, shutil, zipfile
try:
    import av
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'av'], check=True)
    import av
import torch, timm, torchvision, safetensors, sklearn, pandas as pd, numpy as np
print('python', sys.version.split()[0], '| torch', torch.__version__, '| tv', torchvision.__version__,
      '| timm', timm.__version__, '| av', av.__version__)
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE  <-- turn on the GPU accelerator!')
print('CPUs:', os.cpu_count())
cands = glob.glob('/kaggle/input/**/train_videos.csv', recursive=True)
assert cands, 'competition data not found under /kaggle/input'
DATA = os.path.dirname(cands[0])
print('DATA =', DATA, '|', len(os.listdir(f'{DATA}/train_videos')), 'videos |', len(os.listdir(f'{DATA}/test')), 'test photos')
WORK = '/kaggle/working'
os.chdir(WORK)
os.makedirs('bundle/src/hamma', exist_ok=True)
os.makedirs('tools', exist_ok=True)

def run(cmd, env=None):
    \"\"\"Run a command, stream its output, raise on failure. Returns wall time.\"\"\"
    t = time.time()
    p = subprocess.Popen(cmd, shell=isinstance(cmd, str), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, env={**os.environ, **(env or {})})
    for line in p.stdout:
        if 'Warning' not in line and 'warnings.warn' not in line:
            print(line, end='')
    assert p.wait() == 0, f'command failed: {cmd}'
    return time.time() - t
""")

md("## 1. Bundle source files (identical to the local `bundle/`)")
for rel in FILES:
    text = (BUNDLE / rel).read_text(encoding="utf-8")
    if not text.strip():
        text = "# package\n"
    if not text.endswith("\n"):
        text += "\n"
    code(f"%%writefile bundle/{rel}\n{text}")
code("%%writefile tools/fetch_base.py\n" + (ROOT / "tools" / "fetch_base.py").read_text(encoding="utf-8"))
code("""
run('chmod +x bundle/train.sh bundle/predict.sh')
run([sys.executable, 'tools/fetch_base.py', 'bundle'])   # pretrained backbone -> bundle/base + SOURCE.txt
""")

code("""
# fail fast: every pretrained file in base/ must load from the local file (no network) and run
import importlib, torch
sys.path.insert(0, f'{WORK}/bundle/src')
cfg = json.load(open('bundle/config.json'))
specs = [dict(arch=cfg['arch'], file=cfg['base_file'], kwargs={})] + cfg.get('teachers', [])
for sp in specs:
    m = timm.create_model(sp['arch'], pretrained=True, num_classes=0,
                          pretrained_cfg_overlay=dict(file=f"{WORK}/bundle/base/{sp['file']}"), **sp.get('kwargs', {})).eval()
    with torch.no_grad():
        out = m(torch.randn(2, 3, 224, 224))
    print(f"OK {sp['arch']}: {sum(p.numel() for p in m.parameters())/1e6:.1f}M params -> features {tuple(out.shape)}")
    del m
""")

md("""
## 2. Open-set CV (validation only, not part of train.sh)
Five splits; each holds out 2 species as "unseen" and one video fold of the known species.
Look-alikes come from 3 strong proxy models (DINOv2-B, CLIP-B/16, ConvNeXt-B). The best `decision` weights are written into `bundle/config.json`.
""")
code("""
if RUN_CV:
  try:
    t = run([sys.executable, '-m', 'hamma.cv', '--data', DATA, '--config', 'bundle/config.json', '--base', 'bundle/base',
             '--out', f'{WORK}/cv', '--cache', '/tmp/hamma_cv_cache', '--splits', str(CV_SPLITS), '--seed', str(SEED),
             '--write-config', 'bundle/config.json']
            + (sum([['--baseline', b] for b in BASELINE], []) if RUN_BASELINE else []),
            env={'PYTHONPATH': f'{WORK}/bundle/src'})
    print(f'CV wall time {t/60:.1f} min')
    print('REFERENCE v4 (same 5 splits, public 0.696): F1 0.8245 (frames 0.8446 | close-ups 0.8036) '
          'AUROC 0.9100 Attr 0.6218 -> final 0.6782')
    summ = json.load(open(f'{WORK}/cv/cv_summary.json'))['main']
    f1_, au_ = summ['scores'][0], summ['scores'][1]
    train_part = 0.5 * f1_ + 0.25 * (2 * au_ - 1)  # the part training controls (attribution also gets new CSLS rules)
    print(f'training-controlled part: v5 {train_part:.4f} vs v4 0.6173')
    if train_part < 0.6173:  # v5 training settings did not beat v4 on the same splits -> train v4 settings
        cfg_ = json.load(open('bundle/config.json'))
        cfg_.update(closeup_p=0.5, closeup_scale=[0.02, 0.15], epochs=6, eval_short=288)
        json.dump(cfg_, open('bundle/config.json', 'w'), indent=1)
        print('v5 training worse than v4 -> FINAL TRAINING USES v4 SETTINGS (decision rules kept)')
    else:
        print('v5 training at least as good as v4 -> final training uses v5 settings')
  except Exception as e:  # never lose the final training because of a CV problem
    print('!!! CV FAILED, keeping the decision already in config.json:', repr(e))
  shutil.rmtree('/tmp/hamma_cv_cache', ignore_errors=True)
print(json.dumps(json.load(open('bundle/config.json'))['decision'], indent=1))
""")

md("## 3. Final training exactly as the organisers will run it (`train.sh`, timed)")
code("""
shutil.rmtree('bundle/weights', ignore_errors=True)
t = run('bash bundle/train.sh', env={'DATA_DIR': DATA, 'OUT_DIR': f'{WORK}/bundle/weights', 'SEED': str(SEED)})
print(f'\\ntrain.sh wall time: {t/60:.1f} min (limit 25 min on an RTX 4070 Laptop)')
print(os.listdir('bundle/weights'))
""")

md("## 4. Predict (`predict.sh`, timed) and checks")
code("""
t = run('bash bundle/predict.sh', env={'DATA_DIR': f'{DATA}/test', 'TEST_CSV': f'{DATA}/test.csv',
                                      'WEIGHTS_DIR': f'{WORK}/bundle/weights', 'OUT_CSV': f'{WORK}/submission.csv'})
print(f'predict.sh wall time: {t/60:.1f} min (limit 20 min)')
sub = pd.read_csv('submission.csv', dtype={'id': str})
test = pd.read_csv(f'{DATA}/test.csv', dtype={'id': str})
assert list(sub.columns) == ['id', 'label', 'unknown_score', 'similar']
assert len(sub) == len(test) and set(sub.id) == set(test.id)
assert sub.label.between(0, 9).all() and np.isfinite(sub.unknown_score).all()
sims = sub.similar.str.split()
assert sims.map(lambda l: len(l) == 3 and len(set(l)) == 3 and all(x.isdigit() and 0 <= int(x) <= 9 for x in l)).all()
print('format OK')
print('label distribution:', sub.label.value_counts().sort_index().to_dict())
print('label == similar[0]:', (sub.label.astype(str) == sims.str[0]).mean().round(3))
print(sub.unknown_score.describe().round(4).to_dict())
sub.head()
""")
code("""
# reproducibility: shuffled ids and a random half must give identical rows
shuf = test.sample(frac=1, random_state=123)
shuf.to_csv('/tmp/test_shuf.csv', index=False)
shuf.iloc[: len(shuf) // 2].to_csv('/tmp/test_half.csv', index=False)
ref = sub.set_index('id').astype(str)
for name in ['shuf', 'half']:
    run('bash bundle/predict.sh', env={'DATA_DIR': f'{DATA}/test', 'TEST_CSV': f'/tmp/test_{name}.csv',
                                      'WEIGHTS_DIR': f'{WORK}/bundle/weights', 'OUT_CSV': f'/tmp/pred_{name}.csv'})
    p = pd.read_csv(f'/tmp/pred_{name}.csv', dtype={'id': str}).set_index('id').astype(str)
    r = ref.loc[p.index]
    same = (r == p).all(axis=1).mean()
    print(f'{name}: {len(p)} rows, identical rows: {same:.4f} | differing rows per column:',
          {c: int((r[c] != p[c]).sum()) for c in p.columns},
          '| max |unknown diff|:', float((r.unknown_score.astype(float) - p.unknown_score.astype(float)).abs().max()))
    assert same == 1.0, 'predictions depend on the batch / order!'

# parameter count: every tensor in weights/ except the *bank* file
from safetensors import safe_open
n = 0
for f in glob.glob('bundle/weights/*.safetensors'):
    if 'bank' in os.path.basename(f):
        continue
    with safe_open(f, 'pt') as sf:
        for k in sf.keys():
            n += int(np.prod(sf.get_slice(k).get_shape()))
print(f'tensor elements in model weights: {n:,} (limit 5,000,000)')
assert n <= 5_000_000
""")

md("## 5. bundle.zip + SHA-256 (paste the hash in the Kaggle submission description)")
code("""
with zipfile.ZipFile('bundle.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk('bundle'):
        dirs[:] = sorted(d for d in dirs if d != '__pycache__')
        for fn in sorted(files):
            p = os.path.join(root, fn)
            z.write(p, os.path.relpath(p, 'bundle'))
sha = hashlib.sha256(open('bundle.zip', 'rb').read()).hexdigest()
open('bundle.sha256', 'w').write(sha + '\\n')
with zipfile.ZipFile('bundle.zip') as z:
    for i in z.infolist():
        print(f'{i.file_size:>12,}  {i.filename}')
print('\\nbundle.zip SHA-256:', sha)
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / "hamma_kaggle.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, len(cells), "cells")
