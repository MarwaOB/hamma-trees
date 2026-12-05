"""Video -> cached portrait JPEG frames (PyAV only)."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import pandas as pd
from PIL import Image


def _extract(job):
    video_path, out_dir, vid, stride, short, quality = job
    long_side = round(short * 16 / 9)
    rows = []
    with av.open(str(video_path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        for i, fr in enumerate(c.decode(s)):
            if i % stride:
                continue
            landscape = fr.width > fr.height
            # resize while still in storage orientation, then rotate landscape -> portrait
            w, h = (long_side, short) if landscape else (short, long_side)
            img = fr.reformat(width=w, height=h, format="rgb24").to_image()
            if landscape:
                # direction is unknown per video; training adds random 180deg so either is fine
                img = img.transpose(Image.Transpose.ROTATE_90)
            p = Path(out_dir) / f"{vid}_{i:05d}.jpg"
            img.save(p, quality=quality)
            rows.append((str(p), vid, i))
    return rows


def extract_all(data_dir, out_dir, stride=4, short=384, quality=93, workers=None, video_ids=None):
    """Decodes every training video, keeps every `stride`-th frame. Returns a DataFrame of frames."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(data_dir / "train_videos.csv")
    if video_ids is not None:
        meta = meta[meta.video_id.isin(video_ids)]
    # longest videos first for better load balancing
    meta = meta.sort_values("frames", ascending=False)
    jobs = [(data_dir / "train_videos" / f"{v}.mp4", out_dir, v, stride, short, quality) for v in meta.video_id]
    # each decoder is itself multi-threaded; 4 processes saturate a laptop CPU without exhausting RAM
    workers = workers or int(os.environ.get("HAMMA_DECODE_WORKERS", min(len(jobs), 4, os.cpu_count() or 1)))
    rows = []
    if workers == 1:
        for j in jobs:
            rows += _extract(j)
    else:
        with ProcessPoolExecutor(workers) as ex:
            for r in ex.map(_extract, jobs):
                rows += r
    df = pd.DataFrame(rows, columns=["path", "video_id", "frame"])
    df = df.merge(meta[["video_id", "label", "cv_fold"]], on="video_id", how="left")
    return df.sort_values(["video_id", "frame"]).reset_index(drop=True)
