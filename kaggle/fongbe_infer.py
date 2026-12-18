#!/usr/bin/env python
"""Fongbe tonal ASR — inférence.

Deux usages :
  1. En ligne de commande (frugalité, test Zenodo) : CPU, un seul thread, int8 avec --quantize.
       python kaggle/fongbe_infer.py --csv Test.csv --root data --output plain.csv --model model --quantize [--syllabify]
     Si --model contient model.int8.onnx (kaggle/export_onnx.py), onnxruntime est utilisé sans
     importer torch ni transformers : c'est le mode frugal (≤ 2 Go de RAM). w2v-BERT : filterbanks en numpy.
     Deux modèles (désactivé par défaut) : --model2 B [--weights 0.4,0.5] [--cascade S] --lm lm
     re-score le N-best LM des deux modèles par w1·logP_CTC1 + alpha·logP_LM + w2·logP_CTC2 + beta·nb_mots ;
     avec --cascade S, B ne tourne que si le modèle 1 hésite (écart de score entre ses 2 meilleurs beams < S).
  2. Sans argument (kernel Kaggle `fongbe-sub`) : modèle lu dans la dernière session d'entraînement
     (kernel_sources), audio de test téléchargé, GPU, `syllabify()`, contrôles, submission.csv.
"""
import argparse
import csv
import os
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

KAGGLE_MODE = len(sys.argv) == 1 and Path("/kaggle/input").exists()
if KAGGLE_MODE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.14.1",
                    "soundfile>=0.12", "rapidfuzz==3.14.5"], check=True)
    # LM : pyctcdecode sans ses dépendances (il épingle numpy<2, inutile) ; kenlm depuis les sources
    # avec l'enveloppe Cython régénérée (celle du dépôt ne compile pas avec Python ≥ 3.13)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "cython==3.3.1", "pygtrie==2.6.2"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "pyctcdecode==0.5.0"], check=True)
    subprocess.run("set -e; rm -rf /tmp/kenlm && mkdir -p /tmp/kenlm && cd /tmp/kenlm && "
                   "curl -sfL https://github.com/kpu/kenlm/archive/4cb443e60b7bf2c0ddf3c745378f76cb59e254e5.tar.gz"
                   " | tar xz --strip-components=1 && "
                   f"{sys.executable} -m cython -3 --cplus python/kenlm.pyx -o python/kenlm.cpp && "
                   f"{sys.executable} -m pip install -q .", shell=True, check=True)
else:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

# torch et transformers sont importés à la demande : à eux deux ~0,7 Go de RAM, inutiles en mode ONNX
SCRIPT = Path(__file__).resolve() if "__file__" in globals() else None
LM_ALPHA, LM_BETA, LM_BEAM = 0.5, 1.0, 32   # tune_lm.py sur zindi_score (s2, local_ft : β 0.5-1 > β 2)


def read_audio(path):
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if sr != 16000:
        raise ValueError(f"{path}: {sr} Hz au lieu de 16 000 Hz")
    return audio.mean(axis=1) if audio.ndim > 1 else audio


def batches_by_duration(durations, batch_size, max_seconds):
    """Lots de phrases de longueur voisine, plafonnés en durée totale (padding compris)."""
    batches, current, longest = [], [], 0.0
    for i in np.argsort(durations):
        d = float(durations[i])
        if current and (len(current) >= batch_size or max(longest, d) * (len(current) + 1) > max_seconds):
            batches.append(current)
            current, longest = [], 0.0
        current.append(int(i))
        longest = max(longest, d)
    return batches + ([current] if current else [])


def ctc_labels(vocab, size, pad, unk, delimiter="|"):
    """Texte de chaque sortie CTC : blank (pad) -> "", séparateur -> " ", inconnu -> "⁇"."""
    special = {delimiter: " ", pad: "", unk: "⁇"}
    labels = [None] * size
    for token, i in vocab.items():
        if i < size:
            labels[i] = special.get(token, token)
    assert None not in labels, "vocabulaire du tokenizer incomplet"
    return labels


def make_decoder(labels, lm_dir, alpha, beta):
    """Beam search CTC + LM KenLM sur mots (lm.bin + unigrams.txt de kaggle/build_lm.py)."""
    from pyctcdecode import build_ctcdecoder
    unigrams = Path(lm_dir, "unigrams.txt").read_text(encoding="utf-8").split()
    return build_ctcdecoder(labels, kenlm_model_path=str(Path(lm_dir, "lm.bin")), unigrams=unigrams,
                            alpha=alpha, beta=beta)


def fbank(audio, mel_filters, window):
    """input_features de SeamlessM4TFeatureExtractor (w2v-BERT 2.0) en numpy : (T // 2, 160).
    Trame impaire finale retirée (HF la complète par des 1 puis la masque)."""
    x = audio.astype(np.float64) * 2 ** 15                          # échelle int16 de Kaldi
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160].copy()
    frames -= frames.mean(1, keepdims=True)                         # remove_dc_offset
    frames[:, 1:] -= 0.97 * frames[:, :-1]                          # préaccentuation (droite d'abord évaluée)
    frames[:, 0] *= 1 - 0.97
    spec = np.fft.rfft(frames * window, n=512).astype(np.complex64)   # HF stocke le spectre en complex64
    mel = np.log(np.maximum(1.192092955078125e-07, (np.abs(spec, dtype=np.float64) ** 2) @ mel_filters))
    f = mel.astype(np.float32)
    f = (f - f.mean(0)) / np.sqrt(f.var(0, ddof=1) + 1e-7)          # normalisation par banc mel
    f = f[:len(f) // 2 * 2]
    return f.reshape(len(f) // 2, -1)


def logits_of(model, processor, paths, idx, device):
    """Log-probabilités (T, V) par phrase, sans les trames de padding."""
    if hasattr(model, "get_inputs"):   # onnxruntime : une phrase à la fois (export sans masque d'attention)
        key, out = model.get_inputs()[0].name, []
        for i in idx:
            x = read_audio(paths[i])
            if key == "input_features":   # processor = bancs mel et fenêtre (fbank.npz)
                x = fbank(x, processor["mel_filters"], processor["window"])
            else:
                x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)   # do_normalize du feature extractor
            logits = model.run(None, {key: x[None].astype(np.float32)})[0][0]
            out.append(logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True))
        return out
    import torch
    with torch.no_grad():
        return _torch_logits(model, processor, paths, idx, device)


def _torch_logits(model, processor, paths, idx, device):
    import torch
    fe = processor.feature_extractor
    key = fe.model_input_names[0]          # input_features (w2v-BERT) / input_values (Omni)
    features = [fe(read_audio(paths[i]), sampling_rate=16000)[key][0] for i in idx]
    batch = fe.pad([{key: f} for f in features], padding=True, return_attention_mask=True, return_tensors="pt")
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
        logits = model(**batch).logits
    lengths = model._get_feat_extract_output_lengths(batch["attention_mask"].sum(-1))
    logp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
    return [logp[j, :int(n)] for j, n in enumerate(lengths)]


def greedy(labels, logp):
    """Greedy CTC : répétitions fusionnées, blank et inconnu retirés (comme batch_decode)."""
    texts = []
    for lp in logp:
        ids = lp.argmax(-1)
        ids = ids[np.r_[True, ids[1:] != ids[:-1]]]
        texts.append(" ".join("".join(labels[k] for k in ids if labels[k] != "⁇").split()))
    return texts


def transcribe(model, processor, labels, paths, device, batch_size=8, max_seconds=90.0, decoder=None, beam=32,
               greedy_texts=None):
    """Décodage avec LM si `decoder`, sinon greedy. `greedy_texts` (liste) reçoit aussi le greedy."""
    durations = np.array([sf.info(p).duration for p in paths])
    texts, started = [""] * len(paths), time.time()
    batches = batches_by_duration(durations, batch_size, max_seconds)
    for number, idx in enumerate(batches, 1):
        logp = logits_of(model, processor, paths, idx, device)
        out = [decoder.decode(lp, beam_width=beam) for lp in logp] if decoder else greedy(labels, logp)
        for i, text in zip(idx, out):
            texts[i] = text
        if greedy_texts is not None:
            for i, text in zip(idx, out if decoder is None else greedy(labels, logp)):
                greedy_texts[i] = text
        if device == "cuda" and (number % 50 == 0 or number == len(batches)):
            print(f"  lot {number}/{len(batches)}  {(time.time() - started) / 60:.1f} min", flush=True)
    return texts, float(durations.sum()), time.time() - started


def ctc_logp(lp, texts, labels):
    """log P_CTC exact (forward) de chaque texte, en numpy (sans torch) : même résultat que ensemble.ctc_logp."""
    index = {c: i for i, c in enumerate(labels) if c}
    blank, unk = labels.index(""), labels.index("⁇")
    targets = [[index.get(c, unk) for c in t] for t in texts]
    n = np.array([len(t) for t in targets])
    ext = np.full((len(texts), 2 * n.max(initial=0) + 1), blank)   # blank, c1, blank, c2, ..., blank
    for k, t in enumerate(targets):
        ext[k, 1:2 * len(t):2] = t
    skip = np.zeros(ext.shape, bool)
    skip[:, 3::2] = ext[:, 3::2] != ext[:, 1:-2:2]                 # saut du blank entre deux labels différents
    a = np.full(ext.shape, -np.inf)
    a[:, :2] = lp[0][ext[:, :2]]
    pad = np.full((len(texts), 2), -np.inf)
    for t in range(1, len(lp)):
        prev1 = np.concatenate([pad[:, :1], a[:, :-1]], 1)         # a[s - 1]
        prev2 = np.where(skip, np.concatenate([pad, a[:, :-2]], 1), -np.inf)   # a[s - 2] si saut permis
        a = np.logaddexp(np.logaddexp(a, prev1), prev2) + lp[t][ext]
    rows = np.arange(len(texts))
    end = np.logaddexp(a[rows, 2 * n], np.where(n > 0, a[rows, np.maximum(2 * n - 1, 0)], -np.inf))
    return np.nan_to_num(end, neginf=-1e30)   # trop long pour les trames : comme ensemble.ctc_logp


def lm_logp(lm, text):
    """Score LM brut (ln) comme LanguageModel.score de pyctcdecode avec alpha=1, beta=0 (réutilisé par ensemble.py)."""
    import kenlm
    state, total, words = lm.get_start_state(), 0.0, text.split()
    for k, word in enumerate(words):
        out = kenlm.State()
        s = lm._kenlm_model.BaseScore(state, word, out)
        if (lm._unigram_set and word not in lm._unigram_set) or word not in lm._kenlm_model:
            s += lm.unk_score_offset
        if k == len(words) - 1:
            s += lm._get_raw_end_score(out)
        total, state = total + s, out
    return total / np.log10(np.e)


def transcribe2(m1, m2, paths, device, batch_size, decoders, weights, alpha, beta, beam, nbest, cascade):
    """Re-score à deux modèles (comme kaggle/ensemble.py) : candidats = N-best LM + greedy de chaque modèle,
    score w1·logP_CTC1 + alpha·logP_LM + w2·logP_CTC2 + beta·nb_mots. m = (modèle, processor, labels).
    Cascade : modèle 2 seulement si l'écart de score (pyctcdecode) entre les 2 meilleurs beams du modèle 1
    est < cascade ; sinon on garde le meilleur beam du modèle 1 (= décodage LM du modèle 1 seul)."""
    import unicodedata

    durations = np.array([sf.info(p).duration for p in paths])
    texts, sent, lm = [""] * len(paths), 0, decoders[0]._language_model
    for idx in batches_by_duration(durations, batch_size, 90.0):
        lp1 = dict(zip(idx, logits_of(m1[0], m1[1], paths, idx, device)))
        beams1 = {i: decoders[0].decode_beams(lp1[i], beam_width=beam)[:nbest] for i in idx}
        need = [i for i in idx if cascade is None or len(beams1[i]) > 1 and beams1[i][0][-1] - beams1[i][1][-1] < cascade]
        for i in set(idx) - set(need):
            texts[i] = beams1[i][0][0]
        sent += len(need)
        for i, lp2 in zip(need, logits_of(m2[0], m2[1], paths, need, device) if need else []):
            lps = [lp1[i], lp2]
            cands = [b[0] for b in beams1[i]] + [b[0] for b in decoders[1].decode_beams(lp2, beam_width=beam)[:nbest]]
            cands += greedy(m1[2], [lp1[i]]) + greedy(m2[2], [lp2])
            cands = list(dict.fromkeys(unicodedata.normalize("NFD", " ".join(c.split())) for c in cands))
            score = sum(w * ctc_logp(lp, cands, m[2]) for w, lp, m in zip(weights, lps, (m1, m2)))
            score += alpha * np.array([lm_logp(lm, c) for c in cands]) + beta * np.array([len(c.split()) for c in cands])
            texts[i] = cands[int(np.argmax(score))]
    print(f"modèle 2 utilisé sur {sent}/{len(paths)} phrases ({sent / max(len(paths), 1):.0%})", file=sys.stderr)
    return texts


def load(model_dir, device, quantize):
    """(modèle, processor, labels CTC). model.int8.onnx présent et CPU -> onnxruntime, processor None."""
    import json
    onnx = Path(model_dir, "model.int8.onnx")
    if onnx.exists() and device == "cpu":
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False   # l'arène garderait le pic de la phrase la plus longue
        options.add_session_config_entry("session.disable_prepacking", "1")   # pré-empaquetage : ~0,5 Go de RAM
        model = ort.InferenceSession(str(onnx), options, providers=["CPUExecutionProvider"])
        tok = json.loads(Path(model_dir, "tokenizer_config.json").read_text(encoding="utf-8"))
        vocab = json.loads(Path(model_dir, "vocab.json").read_text(encoding="utf-8"))
        fb = Path(model_dir, "fbank.npz")   # w2v-BERT : bancs mel et fenêtre pour fbank()
        return model, dict(np.load(fb)) if fb.exists() else None, ctc_labels(vocab, model.get_outputs()[0].shape[-1], tok["pad_token"], tok["unk_token"],
                                       tok.get("word_delimiter_token", "|"))
    import torch
    from transformers import AutoModelForCTC, AutoProcessor
    from transformers.utils import logging as hf_logging
    hf_logging.disable_progress_bar()
    hf_logging.set_verbosity_error()
    processor = AutoProcessor.from_pretrained(model_dir)
    model = AutoModelForCTC.from_pretrained(model_dir).eval()
    if quantize:
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    tok = processor.tokenizer
    labels = ctc_labels(tok.get_vocab(), model.config.vocab_size, tok.pad_token, tok.unk_token,
                        tok.word_delimiter_token)
    return model.to(device), processor, labels


def import_syllabify(extra=None):
    here = SCRIPT.parent if SCRIPT else Path.cwd()
    for folder in [extra, here, here.parent, Path.cwd()]:
        if folder is not None and (Path(folder) / "syllabify.py").exists():
            sys.path.insert(0, str(folder))
            break
    from syllabify import syllabify
    return syllabify


def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="model")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--quantize", action="store_true", help="int8 dynamique sur les couches Linear")
    ap.add_argument("--syllabify", action="store_true", help="écrit ID,Target au lieu de id,transcription")
    ap.add_argument("--lm", help="dossier lm.bin + unigrams.txt (kaggle/build_lm.py) ; sinon greedy")
    ap.add_argument("--alpha", type=float, default=LM_ALPHA, help="poids du LM")
    ap.add_argument("--beta", type=float, default=LM_BETA, help="bonus par mot")
    ap.add_argument("--beam", type=int, default=LM_BEAM)
    ap.add_argument("--device", default="cpu", help="cuda pour les évaluations locales (pas la frugalité)")
    ap.add_argument("--model2", help="2e modèle : re-score des N-best des deux modèles (requiert --lm)")
    ap.add_argument("--weights", default="0.4,0.5", help="poids des logP_CTC des modèles 1 et 2")
    ap.add_argument("--nbest", type=int, default=32, help="beams gardés par modèle")
    ap.add_argument("--cascade", type=float, help="modèle 2 seulement si l'écart des 2 meilleurs beams du 1 < seuil")
    a = ap.parse_args()
    loaded = [load(m, a.device, a.quantize) for m in [a.model] + ([a.model2] if a.model2 else [])]
    if a.device == "cpu" and any(not hasattr(m, "get_inputs") for m, _, _ in loaded):
        import torch
        torch.set_num_threads(1)
    model, processor, labels = loaded[0]
    decoder = make_decoder(labels, a.lm, a.alpha, a.beta) if a.lm else None
    with open(a.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    paths = [os.path.join(a.root, r["audio_path"]) for r in rows]
    if a.model2:
        assert a.lm, "--model2 requiert --lm"
        decoders = [decoder, make_decoder(loaded[1][2], a.lm, a.alpha, a.beta)]
        texts = transcribe2(loaded[0], loaded[1], paths, a.device, a.batch_size, decoders,
                            [float(w) for w in a.weights.split(",")], a.alpha, a.beta, a.beam, a.nbest, a.cascade)
    else:
        texts, _, _ = transcribe(model, processor, labels, paths, a.device, a.batch_size, decoder=decoder,
                                 beam=a.beam)
    header = ["id", "transcription"]
    if a.syllabify:
        syllabify = import_syllabify()
        header, texts = ["ID", "Target"], [syllabify(t) for t in texts]
    with open(a.output, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([r["id"], t] for r, t in zip(rows, texts))


def kaggle():
    import re

    import pandas as pd
    import torch

    work, data = Path("/kaggle/working"), Path("/kaggle/temp/fongbe_test" if Path("/kaggle/temp").exists()
                                                 else "/tmp/fongbe_test")
    data.mkdir(parents=True, exist_ok=True)
    models = sorted(Path("/kaggle/input").glob("**/model/config.json"))
    metas = sorted(Path("/kaggle/input").glob("**/Train_reliable.csv"))
    assert len(models) == 1, f"un seul model/ attendu sous /kaggle/input : {models}"
    assert metas, "dataset `fongbe-meta` introuvable"
    model_dir, meta = models[0].parent, metas[0].parent
    reports = list(model_dir.parent.glob("train_report.json"))
    if reports:
        import json
        report = json.loads(reports[0].read_text(encoding="utf-8"))
        print("entraînement : fini =", report.get("finished"), "| meilleur", report.get("best"), flush=True)
    print("modèle :", model_dir, flush=True)

    for archive in ("audio_test_000.tar", "audio_test_001.tar"):
        request = urllib.request.Request(f"https://storage.googleapis.com/fongbe/{archive}",
                                         headers={"User-Agent": "kaggle-fongbe-asr"})
        with urllib.request.urlopen(request, timeout=120) as response, \
                tarfile.open(fileobj=response, mode="r|") as tar:
            tar.extractall(data, filter="data")
        print("  extrait :", archive, flush=True)

    test = pd.read_csv(meta / "Test.csv")
    paths = [str(data / p) for p in test.audio_path]
    missing = sum(not Path(p).exists() for p in paths)
    assert missing == 0, f"{missing} fichiers de test manquants"

    assert (meta / "lm.bin").exists(), "lm.bin absent de fongbe-meta : relancer kaggle/prepare_dataset.sh"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor, labels = load(model_dir, device, quantize=False)
    decoder = make_decoder(labels, meta, LM_ALPHA, LM_BETA)
    greedy_texts = [""] * len(paths)
    texts, audio_s, elapsed = transcribe(model, processor, labels, paths, device, decoder=decoder, beam=LM_BEAM,
                                         greedy_texts=greedy_texts)
    print(f"{len(paths)} phrases, {audio_s / 3600:.1f} h, {elapsed / 60:.1f} min sur {device} "
          f"(LM alpha={LM_ALPHA} beta={LM_BETA} beam={LM_BEAM})", flush=True)
    pd.DataFrame({"id": test.id, "transcription": texts}).to_csv(work / "test_plain_transcriptions.csv", index=False)

    syllabify = import_syllabify(meta)
    sample = pd.read_csv(meta / "SampleSubmission.csv")
    for name, hyps in (("submission.csv", texts), ("submission_greedy.csv", greedy_texts)):
        sub = pd.DataFrame({"ID": test.id, "Target": [syllabify(t or "") for t in hyps]})
        sub = sub.set_index("ID").reindex(sample.ID).rename_axis("ID").reset_index()
        assert sub.ID.tolist() == sample.ID.tolist() and sub.ID.is_unique and sub.Target.notna().all()
        assert all(re.fullmatch(r"[a-zɔɖɛ1-5 ]*", t) for t in sub.Target), "sortie non syllabifiée"
        sub.to_csv(work / name, index=False)
        print(f"{name} : {len(sub)} lignes, {(sub.Target == '').sum()} vides", flush=True)

    # frugalité : 20 phrases sur CPU, 1 thread, int8, via le mode ligne de commande de ce script
    size_mb = sum(p.stat().st_size for p in model_dir.rglob("*") if p.is_file()) / 1e6
    sample_csv = work / "frugality_sample.csv"
    test.head(20)[["id", "audio_path"]].to_csv(sample_csv, index=False)
    if SCRIPT is None:
        print("frugalité non mesurée : chemin du script inconnu")
        return
    started = time.time()
    result = subprocess.run([sys.executable, str(SCRIPT), "--csv", str(sample_csv),
                             "--root", str(data), "--output", str(work / "frugality_output.csv"),
                             "--model", str(model_dir), "--quantize", "--lm", str(meta)],
                            capture_output=True, text=True)
    seconds = sum(sf.info(p).duration for p in paths[:20])
    if result.returncode == 0:
        lm_mb = (meta / "lm.bin").stat().st_size / 1e6
        print(f"frugalité : {size_mb:.0f} Mo (fp32 ; int8 ≈ /4) + LM {lm_mb:.0f} Mo, RTF CPU int8 + LM 1 thread "
              f"{(time.time() - started) / seconds:.2f} (limite 1.0)", flush=True)
    else:
        print("mesure de frugalité en échec :", result.stderr[-2000:], flush=True)
    for path in (sample_csv, work / "frugality_output.csv"):
        path.unlink(missing_ok=True)


def selftest(audio="data/audio/train_reliable/rel_000082.wav", model="out/local_ft/model"):
    """python kaggle/fongbe_infer.py --selftest : CTC numpy = ensemble.ctc_logp (torch), fbank = HF."""
    import itertools

    from ensemble import ctc_logp as ctc_torch
    rng, labels = np.random.default_rng(0), ["a", "b", " ", "", "⁇"]
    lp = rng.normal(size=(30, 5))
    lp -= np.logaddexp.reduce(lp, axis=1, keepdims=True)
    texts = ["ab", "a a", "b", "", "aab bb", "abababababababababab", "aaaaaaaaaaaaaaaaaaaaaaaaaaa", "c"]
    got, ref = ctc_logp(lp, texts, labels), ctc_torch(lp, texts, labels)
    assert np.allclose(got, ref, atol=1e-3), (got, ref)
    assert got[-2] == -1e30 and got[0] > -1e30   # 27 "a" répétés : impossible en 30 trames
    print("CTC numpy = ensemble.ctc_logp : ok", list(itertools.islice(np.round(got, 3), 4)))
    if not Path(audio).exists():
        return print(f"{audio} absent : test fbank sauté")
    from transformers import AutoFeatureExtractor
    fe = AutoFeatureExtractor.from_pretrained(model)
    x = read_audio(audio)
    ref = fe(x, sampling_rate=16000, return_attention_mask=True)
    keep = int(ref["attention_mask"][0].sum())   # trames stackées valides (sans la trame de remplissage)
    got = fbank(x, fe.mel_filters, fe.window)
    diff = np.abs(got - ref["input_features"][0][:keep]).max()
    print(f"fbank numpy vs HF : {got.shape} / {ref['input_features'][0].shape}, écart max {diff:.2e}")
    assert len(got) == keep and diff < 1e-4


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        sys.path[:0] = [str(SCRIPT.parent), str(SCRIPT.parent.parent)]
        selftest()
    else:
        kaggle() if KAGGLE_MODE else cli()
