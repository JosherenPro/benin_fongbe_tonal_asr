#!/usr/bin/env python
"""Transcrit un CSV (test) sur GPU local : log-probs sauvegardées (ensembles) + texte LM + confiance (pseudo-étiquettes).

    python kaggle/pseudo_label.py --model out/train_s2/model --csv Test.csv --root data --lm lm --out out/pseudo_s2

Sorties : <out>/logp.npz (fp16, une entrée par id), <out>/pseudo.csv (id, transcription, greedy, conf, duration).
conf = moyenne par trame de la proba max ; l'accord LM/greedy est un second filtre.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
import fongbe_infer as fi  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--csv", required=True)
ap.add_argument("--root", default="data")
ap.add_argument("--lm", default="lm")
ap.add_argument("--beam", type=int, default=64)
ap.add_argument("--batch-size", type=int, default=8)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(a.csv)
paths = [str(Path(a.root) / p) for p in df.audio_path]
model, processor, labels = fi.load(a.model, "cuda", False)
decoder = fi.make_decoder(labels, a.lm, fi.LM_ALPHA, fi.LM_BETA)
durations = np.array([sf.info(p).duration for p in paths])
rows, logps = [None] * len(paths), {}
batches = fi.batches_by_duration(durations, a.batch_size, 90.0)
for n, idx in enumerate(batches, 1):
    for i, lp in zip(idx, fi.logits_of(model, processor, paths, idx, "cuda")):
        logps[df.id[i]] = lp.astype(np.float16)
        rows[i] = (df.id[i], decoder.decode(lp, beam_width=a.beam), fi.greedy(labels, [lp])[0],
                   float(np.exp(lp.max(-1)).mean()), durations[i])
    if n % 50 == 0 or n == len(batches):
        print(f"lot {n}/{len(batches)}", flush=True)
np.savez_compressed(out / "logp.npz", **logps)
res = pd.DataFrame(rows, columns=["id", "transcription", "greedy", "conf", "duration"])
res.to_csv(out / "pseudo.csv", index=False)
print(res.conf.describe().round(3).to_string(), "\naccord LM/greedy :", (res.transcription == res.greedy).mean().round(3))
