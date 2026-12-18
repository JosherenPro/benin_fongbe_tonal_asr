#!/usr/bin/env python
"""Ensemble par re-score de N-best sur log-probs en cache (logp.npz de kaggle/pseudo_label.py).

    python kaggle/ensemble.py --logp out/a/logp.npz out/b/logp.npz --vocab out/a/model/vocab.json out/b/model/vocab.json \
        --lm lm --csv data/val_reliable.csv [--tune] [--weights 0.5,0.5 --alpha A --beta B] [--syllabify] --out sub.csv
    python kaggle/ensemble.py --selftest

Candidats : N-best LM (pyctcdecode) + greedy de chaque modèle, réunis. Score d'un candidat :
sum_i w_i * logP_CTC_i (forward exact, -ctc_loss, chaque modèle avec son vocabulaire et sa cadence de trames)
+ alpha * logP_LM (KenLM, comme pyctcdecode : ln, <s> </s>, malus inconnu) + beta * nb de mots.
Les caractéristiques sont calculées une fois : la grille --tune ne fait que des argmax.
"""
import argparse
import csv
import itertools
import json
import multiprocessing as mp
import sys
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import fongbe_infer as fi  # noqa: E402

G = {}   # état partagé avec les workers (fork)


def zindi_score(pairs):
    # tune_lm (torch) importé à la demande
    from tune_lm import zindi_score
    return zindi_score(pairs)


def labels_of(vocab_path, size):
    """Labels CTC comme fongbe_infer.load (pad/unk/séparateur lus dans tokenizer_config.json voisin)."""
    tok_path = Path(vocab_path).with_name("tokenizer_config.json")
    tok = json.loads(tok_path.read_text(encoding="utf-8")) if tok_path.exists() else {}
    vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    labels = fi.ctc_labels(vocab, size, tok.get("pad_token", "[PAD]"), tok.get("unk_token", "[UNK]"),
                           tok.get("word_delimiter_token", "|"))
    # sans tokenizer_config.json, un "▁" resterait littéral et chaque espace deviendrait inconnu
    assert " " in labels and "" in labels and "⁇" in labels, f"tokens spéciaux introuvables ({vocab_path})"
    return labels


def ctc_logp(lp, texts, labels):
    """log P_CTC(texte | trames) exact pour chaque texte : -ctc_loss. Espace = séparateur, blank = label ""."""
    import torch
    import torch.nn.functional as F
    index = {c: i for i, c in enumerate(labels) if c}
    blank, unk = labels.index(""), labels.index("⁇")
    targets = [[index.get(c, unk) for c in t] for t in texts]
    x = torch.from_numpy(np.asarray(lp, dtype=np.float32))[:, None].expand(-1, len(texts), -1)
    loss = F.ctc_loss(x, torch.tensor([i for t in targets for i in t], dtype=torch.long),
                      torch.full((len(texts),), len(lp), dtype=torch.long),
                      torch.tensor([len(t) for t in targets]), blank=blank, reduction="none")
    # texte trop long pour les trames : -inf -> -1e30, sinon un poids 0 donne 0*-inf = nan et argmax le choisit
    return np.nan_to_num((-loss).numpy(), neginf=-1e30)


lm_logp = fi.lm_logp   # dans fongbe_infer : infer.py reste un fichier autonome


def features(uid):
    """(candidats, matrice C x (M + 2)) : logP_CTC de chaque modèle, logP_LM, nb de mots."""
    cands = []
    for lps, labels, dec in zip(G["logp"], G["labels"], G["decoders"]):
        lp = lps[uid].astype(np.float32)
        beams = dec.decode_beams(lp, beam_width=G["beam"])[:G["nbest"]]
        cands += [b[0] for b in beams] + fi.greedy(labels, [lp])
    cands = list(dict.fromkeys(unicodedata.normalize("NFD", " ".join(c.split())) for c in cands))
    cols = [ctc_logp(lps[uid], cands, labels) for lps, labels in zip(G["logp"], G["labels"])]
    lm = G["decoders"][0]._language_model
    cols += [np.array([lm_logp(lm, c) for c in cands]), np.array([len(c.split()) for c in cands], float)]
    return cands, np.stack(cols, 1)


def pick(feats, weights, alpha, beta):
    return [int(np.argmax(f @ np.r_[weights, alpha, beta])) for f in feats]


def run(logp_paths, vocab_paths, lm_dir, ids, beam=32, nbest=16, workers=10):
    G["logp"] = [dict(np.load(p)) for p in logp_paths]
    G["labels"] = [labels_of(v, next(iter(d.values())).shape[-1]) for v, d in zip(vocab_paths, G["logp"])]
    G["decoders"] = [fi.make_decoder(lab, lm_dir, fi.LM_ALPHA, fi.LM_BETA) for lab in G["labels"]]
    G["beam"], G["nbest"] = beam, nbest
    missing = [u for u in ids for d in G["logp"] if u not in d]
    assert not missing, f"{len(missing)} ids absents des logp.npz, ex. {missing[:3]}"
    import torch
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(workers) as pool:
        out = pool.map(features, ids, chunksize=8)
    return [o[0] for o in out], [o[1] for o in out]


def tune(cands, feats, refs, n_models):
    """Grille poids x alpha x beta sur la métrique Zindi (erreur de chaque candidat calculée une fois)."""
    syllabify = fi.import_syllabify()
    w = np.array([len(syllabify(r).split()) ** 0.5 for r in refs])   # poids de zindi_score
    err = [np.array([zindi_score([(r, c)]) for c in cs]) if wi else np.zeros(len(cs))
           for r, cs, wi in zip(refs, cands, w)]
    grid = np.linspace(0, 1, 5) if n_models > 1 else [1.0]
    weights = {tuple(float(round(x / sum(p), 3)) for x in p) for p in itertools.product(grid, repeat=n_models) if sum(p)}
    results = {}
    for ws, alpha, beta in itertools.product(sorted(weights), [0.2, 0.35, 0.5, 0.7, 1.0], [0, 1, 2, 3, 4]):
        chosen = pick(feats, ws, alpha, beta)
        results[(ws, alpha, beta)] = sum(wi * e[c] for wi, e, c in zip(w, err, chosen)) / w.sum()
    for key in sorted(results, key=results.get)[:10]:
        print(f"poids={key[0]} alpha={key[1]} beta={key[2]}  zindi {results[key]:.4f}")
    return min(results, key=results.get)


def selftest():
    import torch
    # (2) -ctc_loss = somme brute de tous les alignements qui se réduisent au texte
    rng, labels = np.random.default_rng(0), ["a", "b", " ", "", "⁇"]
    lp = torch.log_softmax(torch.from_numpy(rng.normal(size=(6, 5))), -1).numpy()
    for text in ["ab", "a a", "b"]:
        brute = np.logaddexp.reduce([lp[range(6), p].sum() for p in itertools.product(range(5), repeat=6)
                                     if "".join(labels[k] for k, _ in itertools.groupby(p)) == text])
        assert abs(brute - ctc_logp(lp, [text], labels)[0]) < 1e-4, (text, brute)
    print("CTC exact = forward brut : ok")
    # (1) un seul modèle, poids 1, alpha/beta du décodeur : on doit retrouver son meilleur beam
    root = HERE.parent
    npz, vocab = root / "out/pseudo_run_test/logp.npz", root / "out/pseudo_run/model/vocab.json"
    if not npz.exists():
        return print("pas de out/pseudo_run_test/logp.npz : test (1) sauté")
    ids = sorted(np.load(npz).files)[:50]
    cands, feats = run([npz], [vocab], root / "lm", ids)
    chosen = pick(feats, [1.0], fi.LM_ALPHA, fi.LM_BETA)
    dec = G["decoders"][0]
    best = [unicodedata.normalize("NFD", dec.decode(G["logp"][0][u].astype(np.float32), beam_width=32)) for u in ids]
    same = np.mean([c[k] == b for c, k, b in zip(cands, chosen, best)])
    print(f"accord avec le meilleur beam LM : {same:.0%} sur {len(ids)} phrases, {np.mean([len(c) for c in cands]):.1f} candidats/phrase")
    assert same >= 0.8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logp", nargs="+")
    ap.add_argument("--vocab", nargs="+")
    ap.add_argument("--lm", default="lm")
    ap.add_argument("--csv")
    ap.add_argument("--weights", help="un poids par modèle, ex. 0.5,0.5 (défaut : égaux)")
    ap.add_argument("--alpha", type=float, default=fi.LM_ALPHA)
    ap.add_argument("--beta", type=float, default=fi.LM_BETA)
    ap.add_argument("--beam", type=int, default=32)
    ap.add_argument("--nbest", type=int, default=16)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--tune", action="store_true", help="grille sur la métrique Zindi (CSV avec transcription)")
    ap.add_argument("--syllabify", action="store_true", help="écrit ID,Target (soumission) au lieu de id,transcription")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    assert a.logp and a.vocab and len(a.logp) == len(a.vocab) and a.csv, "--logp, --vocab (autant) et --csv requis"
    with open(a.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cands, feats = run(a.logp, a.vocab, a.lm, [r["id"] for r in rows], a.beam, a.nbest, a.workers)
    weights = [float(x) for x in a.weights.split(",")] if a.weights else [1 / len(a.logp)] * len(a.logp)
    alpha, beta = a.alpha, a.beta
    if a.tune:
        refs = [r["transcription"] for r in rows]
        for k in range(len(a.logp)):   # chaque modèle seul, mêmes alpha/beta, comme repère
            hyps = [c[i] for c, i in zip(cands, pick(feats, np.eye(len(a.logp))[k], alpha, beta))]
            print(f"modèle {k} seul (alpha={alpha} beta={beta}) : zindi {zindi_score(list(zip(refs, hyps))):.4f}")
        weights, alpha, beta = tune(cands, feats, refs, len(a.logp))
        print(f"meilleur : --weights {','.join(map(str, weights))} --alpha {alpha} --beta {beta}")
    texts = [c[i] for c, i in zip(cands, pick(feats, weights, alpha, beta))]
    if a.tune:
        print(f"contrôle zindi_score : {zindi_score(list(zip(refs, texts))):.4f}")
    if a.out:
        header = ["id", "transcription"]
        if a.syllabify:
            header, texts = ["ID", "Target"], [fi.import_syllabify()(t) for t in texts]
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows([header] + [[r["id"], t] for r, t in zip(rows, texts)])
        print(f"{a.out} : {len(texts)} lignes, {sum(not t for t in texts)} vides")


if __name__ == "__main__":
    main()
