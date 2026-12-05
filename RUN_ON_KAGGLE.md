# Running the pipeline on Kaggle

The notebook `notebooks/hamma_kaggle.ipynb` is generated from `bundle/` by `tools/build_notebook.py`. Edit `bundle/`, then rebuild:
`python tools/build_notebook.py`. Never edit the notebook by hand.

## Setup (once)
1. Competition page → **Code → New Notebook** (the competition data is attached).
2. **File → Import Notebook** → upload `notebooks/hamma_kaggle.ipynb`.
3. Session options: **Accelerator = GPU T4 ×2** (not P100: current Kaggle PyTorch doesn't support it), **Internet = On** (needs a phone-verified account).

## Run
**Run All** (about 35-45 min). `RUN_CV = False` in the first code cell skips CV and saves about 20 min.

| Section | What to look at |
|---|---|
| 2. CV | proxy look-alikes table; best label / unknown / similar rules; estimated final score per split |
| 3. train.sh | per-epoch loss/acc; `maxmem` must stay **< 6 GB**; wall time (a 4070 Laptop is about as fast as a T4 or faster, limit 25 min) |
| 4. predict.sh | wall time (< 20 min); format OK; shuffled/half runs **identical rows: 1.0000**; tensor elements **< 5,000,000** |
| 5. bundle | `bundle.zip SHA-256: ...` |

## Submit
1. Output panel (or `/kaggle/working`): download **`submission.csv`**, **`bundle.zip`** and **`cv/cv_summary.json`**. Save them in this folder under `submissions/<date>_<name>/`.
2. Submit `submission.csv` and paste the **SHA-256** into the submission description.
3. Write down the public score next to the CV numbers.

## If something fails
- `pip install av` fails → Internet is off.
- `CUDA error: no kernel image` → P100 selected; switch to T4.
- Paste the error output back to Claude.
