#!/usr/bin/env python3
"""Règle alpha/beta du LM sur une validation : logits calculés une fois, puis grille de décodages.

    python kaggle/tune_lm.py --model out/starter/model --lm lm --csv data/val.csv --root data [--limit 600]

Le CSV a les colonnes id, audio_path, transcription (références). Affiche greedy puis chaque (alpha, beta).
"""
import argparse
import itertools
import multiprocessing as mp
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import fongbe_infer as fi  # noqa: E402
import torch  # noqa: E402
from score import measure  # noqa: E402
from syllabify import syllabify  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

DECODER = None


def zindi_score(pairs):
    """Métrique du classement depuis le 25/11 : erreur normalisée par phrase, pondérée par sqrt(nb syllabes réf.)."""
    num = den = 0.0
    for ref, hyp in pairs:
        r, h = syllabify(ref).split(), syllabify(hyp or "").split()
        if r:
            num += len(r) ** 0.5 * Levenshtein.distance(r, h) / len(r)
            den += len(r) ** 0.5
    return num / den


def _init(labels, lm, alpha, beta):
    global DECODER
    DECODER = fi.make_decoder(labels, lm, alpha, beta)


def _decode(args):
    lp, beam = args
    return DECODER.decode(lp, beam_width=beam)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lm", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--quantize", action="store_true")
    ap.add_argument("--alphas", default="0.2,0.4,0.6,0.8,1.0")
    ap.add_argument("--betas", default="0,0.5,1,2")
    ap.add_argument("--beam", type=int, default=32)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    df = df.sample(n=a.limit, random_state=2026) if a.limit and a.limit < len(df) else df
    refs, paths = df.transcription.tolist(), [str(Path(a.root, p)) for p in df.audio_path]
    torch.set_num_threads(a.workers)
    model, processor, labels = fi.load(a.model, a.device, a.quantize)
    started = time.time()
    durations = [fi.sf.info(p).duration for p in paths]
    order = fi.batches_by_duration(durations, a.batch_size, 90.0)
    logp = [None] * len(paths)
    for idx in order:
        for i, lp in zip(idx, fi.logits_of(model, processor, paths, idx, a.device)):
            logp[i] = lp
    print(f"{len(paths)} phrases, {sum(durations) / 3600:.2f} h, logits en {(time.time() - started) / 60:.1f} min")

    def show(name, hyps):
        m = measure(list(zip(refs, hyps)))
        print(f"{name:22s} zindi {zindi_score(list(zip(refs, hyps))):.4f}  score {m['score']:.4f}  TSER {m['TSER']:.4f}  TER {m['TER_conditional']:.4f}  "
              f"sans tons {m['segmental_SER_without_tones']:.4f}", flush=True)
        return zindi_score(list(zip(refs, hyps)))

    show("greedy", fi.greedy(labels, logp))
    results = {}
    for alpha, beta in itertools.product(map(float, a.alphas.split(",")), map(float, a.betas.split(","))):
        t = time.time()
        with mp.get_context("fork").Pool(a.workers, _init, (labels, a.lm, alpha, beta)) as pool:
            hyps = pool.map(_decode, [(lp, a.beam) for lp in logp], chunksize=8)
        results[(alpha, beta)] = show(f"a={alpha} b={beta} ({time.time() - t:.0f}s)", hyps)
    best = min(results, key=results.get)
    print(f"meilleur : alpha={best[0]} beta={best[1]} zindi {results[best]:.4f}")


if __name__ == "__main__":
    main()
