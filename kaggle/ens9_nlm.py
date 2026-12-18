# ens8 = 5 modèles (c4s2, c4, c3, omni, t20) + LM 4-gram + nb de mots + LM neuronal (LSTM).
# Étape 1 : val_reliable complet -> candidats/features en cache -> CV 2 plis (même grille que rescore.py).
# Étape 2 : test -> mêmes features + LSTM nlm.pt -> out/sub_ens8_nlmfull + out/sub_ens8 (base, g=0).
# w = [5 logp modèles, LM, nb de mots, LSTM] ; base réglage ens8 trouvé.
import sys, csv, os, pickle, random, numpy as np, torch, torch.nn as nn
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = R + "/out/nlm"; sys.path[:0] = [R + "/kaggle/nlm"]
sys.path[:0] = [S, R + "/kaggle", R]
from train_nlm import LM, norm
from syllabify import syllabify
import ensemble as E

M = ["c4s2", "c4", "c3", "omni", "t20", "t20b"]
VOC = [f"{R}/out/{d}/model/vocab.json"
       for d in ["long_c4s2", "long_c4", "long_c3", "omni_resume", "long_t20", "long_t20b"]]
LOGPV = [f"{R}/out/ens_{m}_val/logp.npz" for m in M]
LOGPT = [f"{R}/out/ens_{m}_test/logp.npz" for m in M]
BASE = np.array([float(x) for x in sys.argv[1].split(",")] + [0])  # 6 poids, alpha, beta, puis g=0


def load_lm(path):
    """Charge un LSTM caractères et renvoie la fonction score (somme des log-prob)."""
    ck = torch.load(path)
    stoi = {c: i + 2 for i, c in enumerate(ck["chars"])}
    m = LM(len(ck["chars"]) + 2).cuda().eval()
    m.load_state_dict(ck["sd"])
    def score(ts):
        out = []
        with torch.no_grad():
            for i in range(0, len(ts), 256):
                s = [torch.tensor([1] + [stoi.get(c, 1) for c in norm(t)] + [1]) for t in ts[i:i + 256]]
                x = nn.utils.rnn.pad_sequence(s, True).cuda()
                lp = m(x[:, :-1]).float().log_softmax(-1)
                out += (lp.gather(2, x[:, 1:, None])[..., 0] * (x[:, 1:] != 0)).sum(1).tolist()
        return out
    return score


def add_nlm(cands, feats, score):
    """Ajoute la colonne LSTM aux features (5 logp + LM + nbmots) -> 8 composantes."""
    flat = [c for cs in cands for c in cs]
    nl = score(flat)
    k = 0
    F = []
    for f, cs in zip(feats, cands):
        F.append(np.c_[np.asarray(f), nl[k:k + len(cs)]])
        k += len(cs)
    return F


def write_sub(name, ids, hyps):
    os.makedirs(f"{R}/out/{name}", exist_ok=True)
    with open(f"{R}/out/{name}/submission.csv", "w", encoding="utf-8", newline="") as fo:
        wr = csv.writer(fo)
        wr.writerow(["ID", "Target"])
        wr.writerows((i, syllabify(h)) for i, h in zip(ids, hyps))
    print(f"écrit {name} : {len(ids)} lignes")


def step_val():
    """Candidats val (toutes les phrases), score LSTM nlm.pt, CV 2 plis, meilleur w sur toute la val."""
    cache = S + "/val9_cands.pkl"
    if os.path.exists(cache):
        d = pickle.load(open(cache, "rb"))
    else:
        rows = list(csv.DictReader(open(R + "/data/val_reliable.csv", encoding="utf-8")))
        refs = [r["transcription"] for r in rows]
        cands, feats = E.run(LOGPV, VOC, R + "/lm", [r["id"] for r in rows], 32, 16, workers=4)
        err = [[E.zindi_score([(r, c)]) for c in cs] for r, cs in zip(refs, cands)]
        d = dict(ids=[r["id"] for r in rows], refs=refs, cands=cands, feats=feats, err=err)
        pickle.dump(d, open(cache, "wb"))
    F = add_nlm(d["cands"], d["feats"], load_lm(S + "/nlm.pt"))
    W = [len(syllabify(r).split()) for r in d["refs"]]

    def zs(idx, w):
        num = den = 0.0
        for i in idx:
            j = int(np.argmax(F[i] @ w))
            s = W[i] ** 0.5
            num += s * d["err"][i][j]
            den += s
        return num / den

    idx = list(range(len(F)))
    random.Random(1).shuffle(idx)
    folds = [idx[::2], idx[1::2]]
    grid = [BASE + np.array([0, 0, 0, 0, 0, 0, da, db, g])
            for g in (0, .1, .2, .3, .5, .7, 1.0) for da in (-.4, -.2, 0) for db in (0, .5, 1)]
    oracle = sum(min(e) * wi ** .5 for e, wi in zip(d["err"], W)) / sum(wi ** .5 for wi in W)
    print("base all", round(zs(idx, BASE), 4), "oracle", round(oracle, 4))
    for a, b in ((0, 1), (1, 0)):
        best = min(grid, key=lambda w: zs(folds[a], w))
        print(f"pli {b}: base {zs(folds[b], BASE):.4f} -> nlm {zs(folds[b], best):.4f} "
              f"(g={best[8]}, a={best[6]:.1f}, b={best[7]})")
    best = min(grid, key=lambda w: zs(idx, w))
    print("meilleur w (toute la val)", np.round(best, 4).tolist(), "zindi", round(zs(idx, best), 4))
    return best


def step_test(w):
    """Soumission test : w (LSTM nlm.pt) + base sans LSTM (g=0)."""
    ids = [r["ID"] for r in csv.DictReader(open(R + "/out/sub_ens7/submission.csv", encoding="utf-8"))]
    cache = S + "/test9_cands.pkl"
    if os.path.exists(cache):
        cands, feats = pickle.load(open(cache, "rb"))
    else:
        cands, feats = E.run(LOGPT, VOC, R + "/lm", ids, 32, 16, workers=4)
        pickle.dump((cands, feats), open(cache, "wb"))
    F = add_nlm(cands, feats, load_lm(S + "/nlm.pt"))
    write_sub("sub_ens9_nlm", ids, [cs[int(np.argmax(G @ w))] for G, cs in zip(F, cands)])
    write_sub("sub_ens9", ids, [cs[int(np.argmax(G @ BASE))] for G, cs in zip(F, cands)])


if __name__ == "__main__":
    step_test(step_val())
