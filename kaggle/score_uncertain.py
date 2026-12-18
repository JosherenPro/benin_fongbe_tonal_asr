#!/usr/bin/env python
"""Note chaque phrase de Train_uncertain.csv par la confiance d'alignement CTC d'un modèle existant.

    python kaggle/score_uncertain.py --model out/local_ft/model --csv Train_uncertain.csv --root data \
        --out out/unc_scores.csv [--device cuda --batch-size 2] [--limit N] [--keep 0.7]
    python kaggle/score_uncertain.py --selftest

score = -ctc_loss(cible) / nb de caractères cibles (log-prob moyenne par symbole de l'alignement forcé),
cible = tonal_target(transcription). Second signal : greedy_cer = distance d'édition normalisée
(caractères) entre greedy et cible. Cible vide ou caractère hors vocabulaire : score -inf.
Locuteurs de validation (UNC_VAL_SPEAKERS) et phrases > MAX_SECONDS exclus.
--keep F écrit aussi <out dir>/unc_keep.csv (colonne id) : la fraction F des phrases les mieux notées.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import fongbe_infer as fi  # noqa: E402
from ensemble import ctc_logp  # noqa: E402
from build_lm import train_constants  # noqa: E402
from normalize import tonal_target  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

MAX_SECONDS = 15.0   # comme fongbe_train.py


def score_one(lp, target, labels, max_chars=math.inf):
    """(score, raison) : log-prob moyenne par caractère de la cible, ou -inf si vide / hors vocabulaire /
    trop longue (> max_chars, 25 car./s comme le filtre `ok` du train, ou alignement impossible)."""
    if not target:
        return -math.inf, "vide"
    if set(target) - set(labels):
        return -math.inf, "hors_vocab"
    if len(target) > max_chars:
        return -math.inf, "trop_long"
    s = float(ctc_logp(lp, [target], labels)[0])
    if s <= -1e29:   # ctc_logp remplace -inf (cible plus longue que les trames) par -1e30
        return -math.inf, "trop_long"
    return s / len(target), ""


def selftest():
    labels = ["", " ", "⁇", "a", "b"]
    lp = np.full((6, 5), -8.0, dtype=np.float32)
    for t, k in enumerate([3, 3, 0, 4, 4, 0]):   # trames : a a _ b b _
        lp[t, k] = -0.01
    good, _ = score_one(lp, "ab", labels)
    bad, _ = score_one(lp, "ba", labels)
    assert good > bad, (good, bad)
    assert score_one(lp, "", labels) == (-math.inf, "vide")
    assert score_one(lp, "ac", labels) == (-math.inf, "hors_vocab")
    assert score_one(lp[:3], "aab", labels) == (-math.inf, "trop_long")   # a_ab : 4 trames requises
    assert score_one(lp, "ab", labels, max_chars=1) == (-math.inf, "trop_long")
    print(f"selftest ok (bonne cible {good:.3f} > fausse {bad:.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--csv", default="Train_uncertain.csv")
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default="out/unc_scores.csv")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--keep", type=float, default=0.0, help="fraction gardée -> unc_keep.csv (0 = non)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    import pandas as pd
    import soundfile as sf
    df = pd.read_csv(a.csv)
    n0 = len(df)
    if "speaker_id" in df:
        df = df[~df.speaker_id.isin(train_constants()[0])]
    # audio local en FLAC (download_audio.py), comme le wav_path de fongbe_train.py
    paths = [str(f) if (f := Path(a.root, p).with_suffix(".flac")).exists() else str(Path(a.root, p))
             for p in df.audio_path]
    df = df.assign(path=paths, duration=df.duration if "duration" in df else [sf.info(p).duration for p in paths])
    df = df[df.duration <= MAX_SECONDS]
    df = df[[Path(p).exists() for p in df.path]]   # audio pas encore téléchargé : ignoré, compté
    # reprise : les id déjà écrits dans --out sont sautés (sauvegarde par paquets de lots)
    done = set(pd.read_csv(a.out, usecols=["id"]).id) if Path(a.out).exists() else set()
    df = df[~df.id.isin(done)]
    if a.limit:
        df = df.head(a.limit)
    df = df.reset_index(drop=True)
    print(f"{len(df)} phrases à noter sur {n0} (val, > {MAX_SECONDS:.0f} s, audio absent et {len(done)} "
          f"déjà notées exclus)", flush=True)

    model, processor, labels = fi.load(a.model, a.device, quantize=False)
    targets = df.transcription.fillna("").map(tonal_target).tolist()
    paths, durs, rows = df.path.tolist(), df.duration.tolist(), []
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)

    def flush():   # ajout en fin de --out, en-tête seulement à la création
        new = not Path(a.out).exists()
        pd.DataFrame(rows, columns=["id", "duration", "n_chars", "score", "greedy_cer", "excluded", "greedy"]
                     ).to_csv(a.out, mode="a", header=new, index=False, quoting=csv.QUOTE_MINIMAL)
        rows.clear()

    batches = fi.batches_by_duration(df.duration.to_numpy(), a.batch_size, a.batch_size * MAX_SECONDS)
    for number, idx in enumerate(batches, 1):
        logp = fi.logits_of(model, processor, paths, idx, a.device)
        for i, lp, hyp in zip(idx, logp, fi.greedy(labels, logp)):
            score, why = score_one(lp, targets[i], labels, 25 * durs[i])
            rows.append((df.id[i], durs[i], len(targets[i]), score,
                         Levenshtein.normalized_distance(hyp, targets[i]), why, hyp))
        if number % 50 == 0 or number == len(batches):
            flush()
            print(f"  lot {number}/{len(batches)}", flush=True)

    out = pd.read_csv(a.out, keep_default_na=False, na_values=[""])
    out["excluded"] = out.excluded.fillna("")
    print(f"-> {a.out} ({len(out)} phrases) ; exclues : {out.excluded.value_counts().to_dict()}")
    print(out[np.isfinite(out.score)][["score", "greedy_cer"]].describe().round(3).to_string())
    if a.keep:
        kept = out[np.isfinite(out.score)].sort_values("score", ascending=False).head(math.ceil(a.keep * len(out)))
        keep_path = Path(a.out).with_name("unc_keep.csv")
        kept[["id"]].to_csv(keep_path, index=False)
        print(f"-> {keep_path} : {len(kept)} phrases (score ≥ {kept.score.min():.3f})")


if __name__ == "__main__":
    main()
