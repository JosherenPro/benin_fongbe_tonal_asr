#!/usr/bin/env python3
"""LM n-gram KenLM sur mots, pour le décodage CTC (pyctcdecode).

    python kaggle/build_lm.py --lmplz <dossier kenlm>/bin [--order 4] [--out lm]

Texte : transcriptions des trois CSV de train, dans l'espace des cibles CTC (`tonal_target`, NFD).
Les validations de fongbe_train.py (mêmes définitions, lues dans ce fichier) et tout texte identique
à une phrase de validation sont exclus : sinon le LM connaît les réponses et le réglage est faussé.
Aucun texte externe (règlement : « only the datasets provided »).
Sortie : <out>/lm.bin (KenLM binaire) + <out>/unigrams.txt (un mot par ligne, pour pyctcdecode).
"""
import argparse
import ast
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from normalize import tonal_target  # noqa: E402


def train_constants():
    """UNC_VAL_SPEAKERS et RELIGIOUS_VAL_BOOKS lus dans fongbe_train.py (une seule définition)."""
    tree = ast.parse((ROOT / "kaggle" / "fongbe_train.py").read_text(encoding="utf-8"))
    names = {"UNC_VAL_SPEAKERS", "RELIGIOUS_VAL_BOOKS"}
    found = {t.id: ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
             for t in node.targets if isinstance(t, ast.Name) and t.id in names}
    assert set(found) == names, f"constantes introuvables : {names - set(found)}"
    return found["UNC_VAL_SPEAKERS"], found["RELIGIOUS_VAL_BOOKS"]


def corpus(meta, with_val=False):
    unc_speakers, rlg_books = train_constants()
    df = pd.concat([pd.read_csv(meta / f"Train_{k}.csv").assign(source=k)
                    for k in ("reliable", "religious", "uncertain")], ignore_index=True)
    df["target"] = df.transcription.fillna("").map(tonal_target)
    val = (((df.source == "reliable") & (df.recommended_validation == 1))
           | ((df.source == "religious") & df.book.isin(rlg_books))
           | ((df.source == "uncertain") & df.speaker_id.isin(unc_speakers)))
    if with_val:   # LM final de soumission : ne plus jamais le régler ni l'évaluer sur la val
        val = val & False
    keep = ~val & ~df.target.isin(set(df.target[val])) & (df.target != "")
    print(f"phrases : {keep.sum()} gardées, {val.sum()} de validation exclues, "
          f"{(~val & ~keep).sum()} retirées (texte identique à une validation ou vide)")
    return df.target[keep].tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmplz", required=True, help="dossier contenant lmplz et build_binary")
    ap.add_argument("--order", type=int, default=4)
    ap.add_argument("--meta", default=str(ROOT))
    ap.add_argument("--out", default=str(ROOT / "lm"))
    ap.add_argument("--with-val", action="store_true", help="inclut les textes de validation (soumission finale)")
    a = ap.parse_args()
    out, bins = Path(a.out), Path(a.lmplz)
    out.mkdir(parents=True, exist_ok=True)
    lines = corpus(Path(a.meta), a.with_val)
    text = out / "corpus.txt"
    text.write_text("\n".join(lines) + "\n", encoding="utf-8")
    words = Counter(w for line in lines for w in line.split())
    print(f"{sum(words.values())} mots, {len(words)} distincts")
    (out / "unigrams.txt").write_text("\n".join(sorted(words)) + "\n", encoding="utf-8")
    arpa = out / "lm.arpa"
    with open(text, "rb") as src, open(arpa, "wb") as dst:
        subprocess.run([str(bins / "lmplz"), "-o", str(a.order), "--discount_fallback", "-S", "20%"],
                       stdin=src, stdout=dst, check=True)
    subprocess.run([str(bins / "build_binary"), str(arpa), str(out / "lm.bin")], check=True)
    arpa.unlink()
    text.unlink()   # ponytail: corpus supprimé (données confidentielles) ; lm.bin le contient de toute façon
    print("écrit :", out / "lm.bin", f"{(out / 'lm.bin').stat().st_size / 1e6:.1f} Mo,", out / "unigrams.txt")


if __name__ == "__main__":
    main()
