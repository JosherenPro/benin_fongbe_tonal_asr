"""Test zero-shot d'Omnilingual ASR (converti en HF) sur la validation reliable, décodage greedy.

python eval_omni_zeroshot.py --model out/omni_hf/omniASR-CTC-300M-v2 --csv data/val_reliable.csv --root data
"""
import argparse
import sys
import unicodedata

import pandas as pd
import soundfile as sf
import torch
from transformers import Wav2Vec2ForCTC

sys.path.insert(0, "kaggle")
from score import measure  # noqa: E402
from tune_lm import zindi_score  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--csv", required=True)
ap.add_argument("--root", default="data")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = Wav2Vec2ForCTC.from_pretrained(a.model, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
import json  # noqa: E402
id2tok = {i: t for t, i in json.load(open(f"{a.model}/vocab.json")).items()}

df = pd.read_csv(a.csv)
if a.limit:
    df = df.head(a.limit)
hyps = []
for i, p in enumerate(df.audio_path):
    x, sr = sf.read(f"{a.root}/{p}", dtype="float32")
    assert sr == 16000, sr
    x = (x - x.mean()) / (x.std() + 1e-7)  # do_normalize=True
    with torch.no_grad():
        ids = model(torch.from_numpy(x)[None].to(dev, model.dtype)).logits[0].argmax(-1)
    ids = [k for k in torch.unique_consecutive(ids).tolist() if k > 3]  # retire <s>/<pad>/</s>/<unk>
    hyps.append(unicodedata.normalize("NFC", "".join(id2tok[k] for k in ids).replace("▁", " ")).strip())
    if i % 300 == 0:
        print(i, "|", df.transcription[i], "|", hyps[-1], flush=True)

pairs = list(zip(df.transcription, hyps))
m = measure(pairs)
print(f"{len(df)} phrases  zindi {zindi_score(pairs):.4f}  score {m['score']:.4f}  TSER {m['TSER']:.4f}  "
      f"TER {m['TER_conditional']:.4f}  sans tons {m['segmental_SER_without_tones']:.4f}")
