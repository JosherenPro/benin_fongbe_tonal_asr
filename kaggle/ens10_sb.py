"""ens10 = ens9 + LSTM (meilleur réglage ens9_nlm) + log P_CTC du conformer fongbe (whettenr fine-tuné).

Le conformer n'a pas le même vocabulaire (sentencepiece 60, NFC) : il ne propose pas de candidats,
il note seulement les candidats N-best d'ens9 (cache out/nlm/val9_cands.pkl / test9_cands.pkl).
  python kaggle/ens10_sb.py logp  <model_dir> <tag>   # logp val + test -> out/ens_<tag>_{val,test}/logp.npz
  python kaggle/ens10_sb.py tune  <tag>               # CV 2 plis sur val : gain du poids h de la colonne fongbe
  python kaggle/ens10_sb.py test  <tag> <h>           # out/sub_ens10_<tag>/submission.csv
"""
import os, sys, csv, pickle, random, unicodedata
import numpy as np, torch, torch.nn.functional as F, soundfile as sf
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [R + "/kaggle", R]
W9 = np.array([0.571, 0.0, 0.0, 0.143, 0.143, 0.143, 0.3, 1.0, 0.5])   # ens9_nlm (logs/ens9_nlm.log), val 0.1097


def wav_path(p):
    f = f"{R}/data/{p}"
    return f if os.path.exists(f) else f.rsplit(".", 1)[0] + ".flac"


def compute_logp(model_dir, tag):
    """log-probs (T x 60, float16) du conformer pour chaque phrase val et test."""
    import sentencepiece  # noqa: F401  (chargé par speechbrain)
    from speechbrain.inference.ASR import EncoderASR
    asr = EncoderASR.from_hparams(source=f"{R}/out/whettenr", savedir=f"{R}/out/whettenr_sb", run_opts={"device": "cuda"})
    net = asr.mods.encoder
    if os.path.exists(f"{model_dir}/state.pt"):
        net.load_state_dict(torch.load(f"{model_dir}/state.pt", map_location="cuda"))
    net.eval()
    for split, rows in (("val", list(csv.DictReader(open(f"{R}/data/val_reliable.csv", encoding="utf-8")))),
                        ("test", list(csv.DictReader(open(f"{R}/Test.csv", encoding="utf-8"))))):
        wavs = {r["id"]: sf.read(wav_path(r["audio_path"]), dtype="float32")[0] for r in rows}
        order = sorted(wavs, key=lambda i: len(wavs[i]))
        out = {}
        for s in range(0, len(order), 16):
            ids = order[s:s + 16]
            n = max(len(wavs[i]) for i in ids)
            x = torch.zeros(len(ids), n)
            for k, i in enumerate(ids):
                x[k, :len(wavs[i])] = torch.from_numpy(wavs[i])
            rel = torch.tensor([len(wavs[i]) / n for i in ids])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                lp = net(x.cuda(), rel.cuda()).float()
            for k, i in enumerate(ids):
                out[i] = lp[k, :max(1, int(round(rel[k].item() * lp.shape[1])))].cpu().numpy().astype(np.float16)
        os.makedirs(f"{R}/out/ens_{tag}_{split}", exist_ok=True)
        np.savez(f"{R}/out/ens_{tag}_{split}/logp.npz", **out)
        print(split, len(out), "phrases", flush=True)


def sb_column(cands, ids, tag, split):
    """-ctc_loss de chaque candidat sous le conformer (texte NFD -> NFC -> sentencepiece, blank 0)."""
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.load(f"{R}/out/whettenr/tokenizer.ckpt")
    lps = np.load(f"{R}/out/ens_{tag}_{split}/logp.npz")
    col = []
    for uid, cs in zip(ids, cands):
        lp = torch.from_numpy(lps[uid].astype(np.float32))
        tg = [sp.encode(unicodedata.normalize("NFC", c)) or [1] for c in cs]
        x = lp[:, None].expand(-1, len(cs), -1)
        loss = F.ctc_loss(x, torch.tensor([t for g in tg for t in g]), torch.full((len(cs),), len(lp)),
                          torch.tensor([len(g) for g in tg]), blank=0, reduction="none", zero_infinity=False)
        col.append(np.nan_to_num((-loss).numpy(), neginf=-1e30))
    return col


def features(split, tag):
    """features ens9 (8) + LSTM nlm.pt (1) + conformer (1) = 10 colonnes ; cache par tag."""
    cache = f"{R}/out/nlm/{split}10_{tag}.pkl"
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    argv, sys.argv = sys.argv, [sys.argv[0], "0,0,0,0,0,0,0,0"]   # ens9_nlm lit BASE dans sys.argv au chargement
    import ens9_nlm as E9
    sys.argv = argv
    if split == "val":
        d = pickle.load(open(f"{R}/out/nlm/val9_cands.pkl", "rb"))
        ids, cands, feats = d["ids"], d["cands"], d["feats"]
    else:
        ids = [r["ID"] for r in csv.DictReader(open(f"{R}/out/sub_ens9_nlm/submission.csv", encoding="utf-8"))]
        cands, feats = pickle.load(open(f"{R}/out/nlm/test9_cands.pkl", "rb"))
    Fs = E9.add_nlm(cands, feats, E9.load_lm(f"{R}/out/nlm/nlm.pt"))
    col = sb_column(cands, ids, tag, split)
    Fs = [np.c_[f, c] for f, c in zip(Fs, col)]
    out = dict(ids=ids, cands=cands, F=Fs)
    if split == "val":
        out.update(refs=d["refs"], err=d["err"])
    pickle.dump(out, open(cache, "wb"))
    return out


def tune(tag):
    from syllabify import syllabify
    d = features("val", tag)
    Fs, err = d["F"], d["err"]
    W = [len(syllabify(r).split()) ** 0.5 for r in d["refs"]]

    def zs(idx, w):
        return sum(W[i] * err[i][int(np.argmax(Fs[i] @ w))] for i in idx) / sum(W[i] for i in idx)

    idx = list(range(len(Fs)))
    random.Random(1).shuffle(idx)
    folds = [idx[::2], idx[1::2]]
    grid = [np.r_[W9 * s, h] for h in (0, .05, .1, .2, .3, .5, .7, 1.0, 1.5) for s in (1.0, 0.7, 0.5)]
    base = np.r_[W9, 0]
    print(f"ens9_nlm (h=0) toute la val {zs(idx, base):.4f}")
    for a, b in ((0, 1), (1, 0)):
        best = min(grid, key=lambda w: zs(folds[a], w))
        print(f"pli {b}: base {zs(folds[b], base):.4f} -> {zs(folds[b], best):.4f} (h={best[-1]}, échelle ens9={best[0] / W9[0]:.1f})")
    for w in grid:
        print(f"h={w[-1]:<4} échelle={w[0] / W9[0]:.1f}  {zs(idx, w):.4f}")


def test(tag, h, scale=1.0):
    from syllabify import syllabify
    d = features("test", tag)
    w = np.r_[W9 * scale, h]
    os.makedirs(f"{R}/out/sub_ens10_{tag}", exist_ok=True)
    with open(f"{R}/out/sub_ens10_{tag}/submission.csv", "w", encoding="utf-8", newline="") as fo:
        wr = csv.writer(fo)
        wr.writerow(["ID", "Target"])
        wr.writerows((i, syllabify(cs[int(np.argmax(f @ w))])) for i, cs, f in zip(d["ids"], d["cands"], d["F"]))
    print("écrit", f"out/sub_ens10_{tag}/submission.csv", len(d["ids"]))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "logp":
        compute_logp(sys.argv[2], sys.argv[3])
    elif cmd == "tune":
        tune(sys.argv[2])
    else:
        test(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 1.0)
