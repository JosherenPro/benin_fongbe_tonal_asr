#!/usr/bin/env python
"""Fongbe tonal ASR — inférence.

Deux usages :
  1. En ligne de commande (frugalité, test Zenodo) : CPU, un seul thread, int8 avec --quantize.
       python kaggle/fongbe_infer.py --csv Test.csv --root data --output plain.csv --model model --quantize [--syllabify]
     Si --model contient model.int8.onnx (kaggle/export_onnx.py), onnxruntime est utilisé sans
     importer torch ni transformers : c'est le mode frugal (≤ 2 Go de RAM).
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
LM_ALPHA, LM_BETA, LM_BEAM = 0.5, 2.0, 32   # réglés par kaggle/tune_lm.py (starter, 600 phrases reliable)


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


def logits_of(model, processor, paths, idx, device):
    """Log-probabilités (T, V) par phrase, sans les trames de padding."""
    if processor is None:   # onnxruntime : une phrase à la fois (export sans masque d'attention)
        out = []
        for i in idx:
            x = read_audio(paths[i])
            x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)   # do_normalize du feature extractor
            logits = model.run(None, {"input_values": x[None]})[0][0]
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


def load(model_dir, device, quantize):
    """(modèle, processor, labels CTC). model.int8.onnx présent et CPU -> onnxruntime, processor None."""
    import json
    onnx = Path(model_dir, "model.int8.onnx")
    if onnx.exists() and device == "cpu":
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False   # l'arène garderait le pic de la phrase la plus longue
        model = ort.InferenceSession(str(onnx), options, providers=["CPUExecutionProvider"])
        tok = json.loads(Path(model_dir, "tokenizer_config.json").read_text(encoding="utf-8"))
        vocab = json.loads(Path(model_dir, "vocab.json").read_text(encoding="utf-8"))
        return model, None, ctc_labels(vocab, model.get_outputs()[0].shape[-1], tok["pad_token"], tok["unk_token"],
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
    a = ap.parse_args()
    model, processor, labels = load(a.model, a.device, a.quantize)
    if a.device == "cpu" and processor is not None:
        import torch
        torch.set_num_threads(1)
    decoder = make_decoder(labels, a.lm, a.alpha, a.beta) if a.lm else None
    with open(a.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    texts, _, _ = transcribe(model, processor, labels, [os.path.join(a.root, r["audio_path"]) for r in rows],
                             a.device, a.batch_size, decoder=decoder, beam=a.beam)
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


if __name__ == "__main__":
    kaggle() if KAGGLE_MODE else cli()
