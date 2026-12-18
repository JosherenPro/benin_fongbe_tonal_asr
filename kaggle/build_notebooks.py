#!/usr/bin/env python3
"""Génère les notebooks Kaggle `train` et `infer` + leurs `kernel-metadata.json`.

    python kaggle/build_notebooks.py

Les `.ipynb` sont générés : modifier ce script, pas les notebooks à la main.
Les identifiants Kaggle sont `josheren/fongbe-train` et `josheren/fongbe-infer`.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
USER = "josheren"
TRAIN_ID = f"{USER}/fongbe-train"
INFER_ID = f"{USER}/fongbe-infer"
META_DATASET = f"{USER}/fongbe-meta"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _source(text: str) -> list[str]:
    text = text.strip("\n")
    return [line + "\n" for line in text.split("\n")]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _source(text)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _source(text),
    }


def notebook(cells: list[dict]) -> dict:
    for index, cell in enumerate(cells):
        cell["id"] = f"cell-{index:02d}"
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


# --------------------------------------------------------------------------- #
# TRAIN
# --------------------------------------------------------------------------- #
TRAIN_CONFIG = r'''
"""Frugal Tonal ASR for Fongbe — noyau d'entraînement.

Sorties écrites dans /kaggle/working :
    model/               Wav2Vec2BertForCTC + processor + tokenizer (poids fp32)
    infer.py             inférence CPU autonome (pour measure_frugality.py)
    syllabify.py         copie de l'outil officiel
    train_report.json    réglages, vocabulaire, scores de validation
    train_log.csv        courbe (loss, TSER)
"""
import math
import os
from pathlib import Path


def _env(name: str, default, cast=str):
    """Petit override par variable d'environnement (tests locaux / smoke test)."""
    value = os.environ.get(name)
    return default if value is None or value == "" else cast(value)


ON_KAGGLE = Path("/kaggle").exists()
WORK = Path(_env("FONGBE_WORK", "/kaggle/working" if ON_KAGGLE else "outputs"))
DATA = Path(_env("FONGBE_DATA", "/kaggle/temp/fongbe" if Path("/kaggle/temp").exists() else "/tmp/fongbe"))
_meta = _env("FONGBE_META", "")
META = Path(_meta) if _meta else None          # dossier des CSV + scripts officiels
DOWNLOAD_AUDIO = _env("FONGBE_DOWNLOAD", "1") == "1"
SMOKE_TEST = _env("FONGBE_SMOKE", "0") == "1"  # run court (~10 min) pour vérifier le pipeline

# ------------------------------------------------------------------ données
USE_RELIABLE = True            # Train_reliable.csv  (~106 h, tons validés)
USE_RELIGIOUS = True           # Train_religious.csv (~40 h, un seul lecteur)
USE_UNCERTAIN = False          # Train_uncertain.csv (~198 h, tons incertains)
UNCERTAIN_MAX_HOURS = 36.0     # plafond quand USE_UNCERTAIN=True (une archive ~= 18 h)
RELIGIOUS_VAL_BOOKS = ["JDG"]  # livre(s) mis de côté : même lecteur, texte jamais vu
VALID_MAX_UTTS = 300           # phrases de validation (réparties entre les deux parties)

# ------------------------------------------------------------------ modèle
BASE_MODEL = "facebook/w2v-bert-2.0"   # MIT, 600 M paramètres
MAX_SECONDS = 15.0                      # phrases d'entraînement plus longues ignorées
BATCH_SIZE = 4                          # par micro-lot (T4 16 Go)
GRAD_ACCUM = 8                          # lot effectif = 32
EPOCHS = 2.0
MAX_STEPS = None                        # None = EPOCHS * pas par époque
LEARNING_RATE = 5e-5
WARMUP_RATIO = 0.05
EVAL_EVERY_STEPS = 500
TIME_BUDGET_H = 9.5                     # arrêt propre avant la limite Kaggle de 12 h
SEED = 2026

WORK.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)
print("work :", WORK)
print("data :", DATA)
print("smoke:", SMOKE_TEST)
'''

TRAIN_INSTALL = r'''
!pip install -q "transformers==5.14.1" "soundfile>=0.12" "rapidfuzz==3.14.5"
'''

TRAIN_META = r'''
import sys

from transformers.utils import logging as hf_logging

# sorties propres : pas de barres de progression Hugging Face dans le notebook
hf_logging.disable_progress_bar()
hf_logging.set_verbosity_error()

def find_meta() -> Path:
    """CSV de la compétition + scripts officiels (dataset Kaggle `fongbe-meta`)."""
    if META is not None:
        return META
    if Path("Train_reliable.csv").exists():
        return Path(".").resolve()
    hits = sorted(Path("/kaggle/input").glob("**/Train_reliable.csv"))
    if not hits:
        raise FileNotFoundError(
            "Dataset `fongbe-meta` introuvable. Voir kaggle/README.md (kaggle datasets create)."
        )
    return hits[0].parent

META = find_meta()
sys.path.insert(0, str(META))
for name in ("syllabify.py", "normalize.py", "score.py", "Test.csv", "SampleSubmission.csv"):
    assert (META / name).exists(), f"fichier manquant dans {META}: {name}"
print("fichiers officiels :", META)
'''

TRAIN_DOWNLOAD = r'''
import shutil
import tarfile
import time
import urllib.request

AUDIO_BASE = "https://storage.googleapis.com/fongbe"
ARCHIVE_GROUPS = {
    "reliable":  [f"audio_train_reliable_{i:03d}.tar" for i in range(6)],
    "religious": [f"audio_train_religious_{i:03d}.tar" for i in range(3)],
    "uncertain": [f"audio_train_uncertain_{i:03d}.tar" for i in range(11)],
}


def selected_archives() -> list[str]:
    groups = []
    if USE_RELIABLE:
        groups.append(ARCHIVE_GROUPS["reliable"])
    if USE_RELIGIOUS:
        groups.append(ARCHIVE_GROUPS["religious"])
    if USE_UNCERTAIN:
        n = max(1, math.ceil(UNCERTAIN_MAX_HOURS / 18.0))
        groups.append(ARCHIVE_GROUPS["uncertain"][:n])
    if SMOKE_TEST:                       # une archive par groupe suffit pour tester
        return [group[0] for group in groups]
    return [archive for group in groups for archive in group]


class ProgressStream:
    """Flux HTTP avec une ligne de progression toutes les 10 s (sans fichier temporaire)."""

    def __init__(self, raw, label: str, total: int):
        self.raw, self.label, self.total = raw, label, total
        self.n, self.t0, self.next = 0, time.time(), 0.0

    def read(self, size: int = -1) -> bytes:
        block = self.raw.read(size)
        self.n += len(block)
        now = time.time()
        if now - self.next > 10:
            self.next = now
            mb = self.n / 1e6
            speed = mb / max(now - self.t0, 1e-9)
            pct = f" {100 * self.n / self.total:5.1f}%" if self.total else ""
            print(f"  {self.label}: {mb:7.1f} MB{pct}  {speed:5.1f} MB/s", flush=True)
        return block


def download_extract(archive: str) -> None:
    marker = DATA / (archive + ".done")
    if marker.exists():
        print("déjà extrait :", archive)
        return
    url = f"{AUDIO_BASE}/{archive}"
    print("téléchargement :", archive, flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "kaggle-fongbe-asr"})
    with urllib.request.urlopen(request, timeout=120) as response:
        total = int(response.headers.get("Content-Length") or 0)
        stream = ProgressStream(response, archive, total)
        with tarfile.open(fileobj=stream, mode="r|") as tar:   # streaming, pas de .tar sur disque
            try:
                tar.extractall(DATA, filter="data")
            except TypeError:                                   # Python < 3.12
                tar.extractall(DATA)
    marker.touch()
    print("  extrait dans", DATA, flush=True)


if DOWNLOAD_AUDIO:
    started = time.time()
    for archive in selected_archives():
        download_extract(archive)
    free = shutil.disk_usage(DATA).free / 1e9
    print(f"audio prêt en {(time.time() - started) / 60:.1f} min — {free:.1f} Go libres")
else:
    print("téléchargement désactivé (FONGBE_DOWNLOAD=0)")
'''

TRAIN_MANIFEST = r'''
import numpy as np
import pandas as pd
from normalize import tonal_target


def load_split(kind: str) -> pd.DataFrame:
    df = pd.read_csv(META / f"Train_{kind}.csv")
    df["target"] = df.transcription.fillna("").map(tonal_target)
    df["wav"] = df.audio_path.map(lambda p: str(DATA / p))
    df["source"] = kind
    return df


parts = []
if USE_RELIABLE:
    parts.append(load_split("reliable"))
if USE_RELIGIOUS:
    parts.append(load_split("religious"))
if USE_UNCERTAIN:
    parts.append(load_split("uncertain"))

all_df = pd.concat(parts, ignore_index=True)

# 1) phrases de validation : voix `recommended_validation=1` + livres religieux tenus à l'écart
val_mask = pd.Series(False, index=all_df.index)
if USE_RELIABLE:
    val_mask |= (all_df.source == "reliable") & (all_df.recommended_validation == 1)
if USE_RELIGIOUS:
    val_mask |= (all_df.source == "religious") & (all_df.book.isin(RELIGIOUS_VAL_BOOKS))

# 2) audio présent, transcription non vide et couple texte/audio plausible
exists = all_df.wav.map(lambda p: Path(p).exists())
missing = int((~exists).sum())
if missing:
    print(f"ATTENTION : {missing:,} fichiers audio manquants (archives incomplètes ?)")
usable = (all_df.duration >= 0.5) & (all_df.target.str.len() <= 25 * all_df.duration)
dropped = int((~usable).sum())
if dropped:
    print(f"{dropped} phrases écartées (trop courtes ou texte incohérent avec la durée)")
all_df = all_df[exists & usable & (all_df.target.str.len() > 0)].copy()
val_mask = val_mask.loc[all_df.index]

# 3) plafond des données incertaines (les premières heures, ordre aléatoire reproductible)
if USE_UNCERTAIN:
    unc = all_df[all_df.source == "uncertain"].sample(frac=1.0, random_state=SEED)
    keep = set(unc.index[unc.duration.cumsum() <= UNCERTAIN_MAX_HOURS * 3600])
    drop = all_df.index[(all_df.source == "uncertain") & (~all_df.index.isin(keep))]
    all_df = all_df.drop(index=drop)
    val_mask = val_mask.loc[all_df.index]

valid_all = all_df[val_mask].copy()
train_df = all_df[(~val_mask) & (all_df.duration <= MAX_SECONDS)].copy()

# validation stratifiée : la même part pour la partie générale et la partie religieuse
valid_parts = []
for source, group in valid_all.groupby("source"):
    n = min(len(group), max(1, VALID_MAX_UTTS // valid_all.source.nunique()))
    valid_parts.append(group.sample(n, random_state=SEED))
valid_df = pd.concat(valid_parts).reset_index(drop=True)

if SMOKE_TEST:
    train_df = train_df.sample(min(2000, len(train_df)), random_state=SEED).reset_index(drop=True)
    valid_df = valid_df.head(40).reset_index(drop=True)
    MAX_STEPS = 20
    EVAL_EVERY_STEPS = 10

train_df = train_df.reset_index(drop=True)

print(f"entraînement : {len(train_df):7,d} phrases  {train_df.duration.sum() / 3600:6.1f} h")
for source, group in train_df.groupby("source"):
    print(f"  - {source:10s} {len(group):7,d} phrases  {group.duration.sum() / 3600:6.1f} h")
print(f"validation   : {len(valid_df):7,d} phrases  {valid_df.duration.sum() / 3600:5.2f} h")
for source, group in valid_df.groupby("source"):
    print(f"  - {source:10s} {len(group):7,d} phrases")
train_df[["id", "source", "duration", "target"]].head()
'''

TRAIN_VOCAB = r'''
import json

from transformers import Wav2Vec2CTCTokenizer

# le texte est en NFD : chaque marque de ton est un symbole à part entière
chars = sorted({c for text in all_df.target for c in text if c != " "})
vocab = {c: i for i, c in enumerate(chars)}
vocab["|"] = len(vocab)          # séparateur de mots
vocab["[UNK]"] = len(vocab)
vocab["[PAD]"] = len(vocab)      # = blank CTC

(WORK / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
tokenizer = Wav2Vec2CTCTokenizer(
    str(WORK / "vocab.json"), unk_token="[UNK]", pad_token="[PAD]",
    word_delimiter_token="|", bos_token=None, eos_token=None,
)
print(f"{len(vocab)} symboles :", " ".join(chars))
'''

TRAIN_PIPELINE = r'''
import random

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertProcessor

feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(BASE_MODEL)
processor = Wav2Vec2BertProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)


def load_audio(path: str) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if sr != 16000:
        raise ValueError(f"{path}: {sr} Hz au lieu de 16 000 Hz")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio


class SpeechDataset(Dataset):
    def __init__(self, df: pd.DataFrame, with_labels: bool = True):
        self.paths = df.wav.tolist()
        self.targets = df.target.tolist() if with_labels else None

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict:
        item = {"input_features": feature_extractor(load_audio(self.paths[i]), sampling_rate=16000).input_features[0]}
        if self.targets is not None:
            item["labels"] = tokenizer(self.targets[i]).input_ids
        return item


def collate(items: list[dict]) -> dict:
    batch = processor.pad(
        [{"input_features": item["input_features"]} for item in items],
        padding=True, return_tensors="pt",
    )
    if "labels" in items[0]:
        labels = processor.pad(
            labels=[{"input_ids": item["labels"]} for item in items],
            padding=True, return_tensors="pt",
        )
        batch["labels"] = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
    return batch


class EpochBatchSampler:
    """Lots de phrases de longueur voisine (moins de padding), ordre des lots mélangé à chaque époque."""

    def __init__(self, durations, batch_size: int, seed: int = 0):
        self.durations = np.asarray(durations)
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return math.ceil(len(self.durations) / self.batch_size)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        order = np.argsort(self.durations)
        batches = [order[i:i + self.batch_size].tolist() for i in range(0, len(order), self.batch_size)]
        rng.shuffle(batches)
        self.epoch += 1
        yield from batches


NUM_WORKERS = min(4, os.cpu_count() or 1)
train_loader = DataLoader(
    SpeechDataset(train_df),
    batch_sampler=EpochBatchSampler(train_df.duration.values, BATCH_SIZE, SEED),
    collate_fn=collate,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
    persistent_workers=NUM_WORKERS > 0,
)
print("workers:", NUM_WORKERS, "| pas par époque:", len(train_loader))
'''

TRAIN_MODEL = r'''
import re
import subprocess
import sys

import torch
from transformers import Wav2Vec2BertForCTC

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True

model = Wav2Vec2BertForCTC.from_pretrained(
    BASE_MODEL,
    attention_dropout=0.0,
    hidden_dropout=0.0,
    feat_proj_dropout=0.0,
    mask_time_prob=0.0,          # pas de SpecAugment (recette validée du starter)
    layerdrop=0.0,
    ctc_loss_reduction="mean",
    ctc_zero_infinity=True,
    add_adapter=True,            # petit adaptateur de domaine au-dessus de l'encodeur
    pad_token_id=tokenizer.pad_token_id,
    vocab_size=len(tokenizer),
    ignore_mismatched_sizes=True,
).to(device)
model.gradient_checkpointing_enable()
model.train()
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f} M paramètres")

steps_per_epoch = math.ceil(len(train_df) / (BATCH_SIZE * GRAD_ACCUM))
max_steps = MAX_STEPS or int(round(EPOCHS * steps_per_epoch))
warmup_steps = max(1, int(WARMUP_RATIO * max_steps))
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01)


def cosine_schedule(current_step: int) -> float:
    """Warmup linéaire puis décroissance cosinus jusqu'à 0 (sans dépendre de transformers.optimization)."""
    if current_step < warmup_steps:
        return current_step / max(1, warmup_steps)
    progress = (current_step - warmup_steps) / max(1, max_steps - warmup_steps)
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, cosine_schedule)

use_bf16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and not use_bf16))
print(f"pas/époque {steps_per_epoch:,} | pas max {max_steps:,} | warmup {warmup_steps} | "
      f"{'bf16' if use_bf16 else 'fp16' if device == 'cuda' else 'fp32'}")


def autocast_ctx():
    return torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device == "cuda")


@torch.no_grad()
def predict(df: pd.DataFrame, batch_size: int = 8) -> list[str]:
    """Décodage CTC glouton, par lots de phrases de longueur voisine."""
    dataset = SpeechDataset(df, with_labels=False)
    texts = [""] * len(df)
    was_training = model.training
    model.eval()
    order = np.argsort(df.duration.values)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size].tolist()
        batch = collate([dataset[i] for i in idx])
        with autocast_ctx():
            logits = model(
                input_features=batch["input_features"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
        decoded = processor.batch_decode(logits.float().argmax(-1).cpu().numpy(), skip_special_tokens=True)
        for i, text in zip(idx, decoded):
            texts[i] = text
    model.train(was_training)
    return texts


def score_plain(df: pd.DataFrame, predictions: list[str], tag: str = "valid") -> tuple[float | None, float | None]:
    """Score officiel (score.py) sur des transcriptions NON syllabifiées. Renvoie (TSER, score)."""
    reference = WORK / f"{tag}_reference.csv"
    submission = WORK / f"{tag}_prediction.csv"
    df[["id", "transcription"]].to_csv(reference, index=False)
    pd.DataFrame({"id": df.id.values, "transcription": predictions}).to_csv(submission, index=False)
    result = subprocess.run(
        [sys.executable, str(META / "score.py"), "--reference", str(reference), "--submission", str(submission)],
        capture_output=True, text=True,
    )
    print(result.stdout.strip())
    if result.returncode != 0:
        print(result.stderr[-2000:])
        return None, None
    tser = re.search(r"TSER ([0-9.]+)", result.stdout)
    score = re.search(r"score ([0-9.]+)", result.stdout)
    return (float(tser.group(1)) if tser else None, float(score.group(1)) if score else None)
'''

TRAIN_LOOP = r'''
import csv
import time

log_path = WORK / "train_log.csv"
with open(log_path, "w", newline="", encoding="utf-8") as handle:
    csv.writer(handle).writerow(["step", "epoch", "loss", "lr", "elapsed_min", "val_tser", "val_score"])

best_tser = float("inf")
best_dir = WORK / "ckpt_best"
history: list[dict] = []
started = time.time()
step, micro, stop = 0, 0, False
running: list[float] = []


def log_row(epoch: int, tser, score) -> None:
    with open(log_path, "a", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow([
            step, epoch + 1, float(np.mean(running[-50:])) if running else "",
            scheduler.get_last_lr()[0], round((time.time() - started) / 60, 2),
            "" if tser is None else round(tser, 4), "" if score is None else round(score, 4),
        ])


def validate(epoch: int) -> None:
    global best_tser
    tser, score = score_plain(valid_df, predict(valid_df, batch_size=8))
    print(f"  >>> validation : TSER {tser if tser is None else round(tser, 4)} "
          f"(score {score if score is None else round(score, 4)})")
    history.append({"step": step, "epoch": epoch + 1, "val_tser": tser, "val_score": score})
    if tser is not None and tser < best_tser:
        best_tser = tser
        model.save_pretrained(best_dir)
        processor.save_pretrained(best_dir)
        print(f"  >>> meilleur modèle sauvegardé ({best_dir})")
    log_row(epoch, tser, score)


for epoch in range(math.ceil(EPOCHS)):
    if stop:
        break
    print(f"--- époque {epoch + 1}/{math.ceil(EPOCHS)} ---", flush=True)
    optimizer.zero_grad(set_to_none=True)
    micro = 0
    for batch in train_loader:
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        with autocast_ctx():
            loss = model(**batch).loss / GRAD_ACCUM
        if scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()
        running.append(loss.item() * GRAD_ACCUM)
        micro += 1
        if micro % GRAD_ACCUM:
            continue

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        step += 1

        if step % 50 == 0:
            elapsed = (time.time() - started) / 60
            print(f"pas {step:5d}/{max_steps}  époque {epoch + 1}  loss {np.mean(running[-50:]):.3f}  "
                  f"lr {scheduler.get_last_lr()[0]:.2e}  {elapsed:6.1f} min", flush=True)
        if step % EVAL_EVERY_STEPS == 0:
            validate(epoch)
        if step >= max_steps:
            stop = True
            break
        if (time.time() - started) / 3600 >= TIME_BUDGET_H:
            print("budget temps atteint : arrêt propre.")
            stop = True
            break

print(f"entraînement terminé : {step} pas en {(time.time() - started) / 60:.1f} min")
if not best_dir.exists():
    model.save_pretrained(best_dir)
    processor.save_pretrained(best_dir)
'''

TRAIN_FINAL_EVAL = r'''
from transformers import Wav2Vec2BertForCTC

# on évalue le meilleur modèle sauvegardé, pas forcément le dernier état
if (best_dir / "config.json").exists():
    del model
    torch.cuda.empty_cache()
    model = Wav2Vec2BertForCTC.from_pretrained(best_dir).to(device).eval()

predictions = predict(valid_df, batch_size=8)
final_scores = {}
for source in sorted(valid_df.source.unique()):
    mask = (valid_df.source == source).values
    subset = valid_df[mask]
    tser, score = score_plain(subset, [p for p, keep in zip(predictions, mask) if keep], tag=source)
    final_scores[source] = {"TSER": tser, "score": score, "utterances": int(mask.sum())}
tser_all, score_all = score_plain(valid_df, predictions, tag="all")
final_scores["all"] = {"TSER": tser_all, "score": score_all, "utterances": len(valid_df)}

print("\nexemples :")
for _, row in valid_df.head(5).iterrows():
    print("REF :", row.transcription)
    print("HYP :", predictions[row.name])
    print()
'''

TRAIN_ARTIFACTS = r'''
INFER_PY = r"""#!/usr/bin/env python
# Inférence CPU autonome — Frugal Tonal ASR for Fongbe.
#
#     python infer.py --csv Test.csv --root . --output submission.csv --model model [--syllabify]
#
# Lit un CSV `id, audio_path` (chemins relatifs à --root) et écrit `id, transcription`
# (ou `ID, Target` avec --syllabify). Un seul thread, sans GPU, sans réseau.
import argparse
import csv
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import soundfile as sf
import torch
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor
from transformers.utils import logging as hf_logging

hf_logging.disable_progress_bar()
hf_logging.set_verbosity_error()


def read_audio(path):
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if sr != 16000:
        raise ValueError(f"{path}: {sr} Hz au lieu de 16 000 Hz")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="model")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--quantize", action="store_true", help="int8 dynamique sur les couches Linear")
    parser.add_argument("--syllabify", action="store_true", help="écrit ID,Target (syllabify.py à côté)")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_grad_enabled(False)

    processor = Wav2Vec2BertProcessor.from_pretrained(args.model)
    model = Wav2Vec2BertForCTC.from_pretrained(args.model).eval()
    if args.quantize:
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)

    with open(args.csv, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    paths = [os.path.join(args.root, row["audio_path"]) for row in rows]
    durations = np.array([sf.info(path).duration for path in paths])
    texts = [""] * len(rows)

    order = np.argsort(durations)
    for start in range(0, len(order), args.batch_size):
        idx = order[start:start + args.batch_size].tolist()
        features = [processor(read_audio(paths[i]), sampling_rate=16000).input_features[0] for i in idx]
        batch = processor.pad([{"input_features": f} for f in features], padding=True, return_tensors="pt")
        logits = model(**batch).logits
        decoded = processor.batch_decode(logits.argmax(-1).numpy(), skip_special_tokens=True)
        for i, text in zip(idx, decoded):
            texts[i] = text

    if args.syllabify:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from syllabify import syllabify
        header, values = ["ID", "Target"], [syllabify(text) for text in texts]
    else:
        header, values = ["id", "transcription"], texts
    with open(args.output, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row, value in zip(rows, values):
            writer.writerow([row["id"], value])


if __name__ == "__main__":
    main()
"""

import shutil

final_dir = WORK / "model"
if final_dir.exists():
    shutil.rmtree(final_dir)
if (best_dir / "config.json").exists():
    shutil.copytree(best_dir, final_dir)
else:
    model.save_pretrained(final_dir)
processor.save_pretrained(final_dir)

(WORK / "infer.py").write_text(INFER_PY, encoding="utf-8")
for name in ("syllabify.py", "normalize.py"):
    shutil.copy2(META / name, WORK / name)

model_size_mb = sum(p.stat().st_size for p in final_dir.rglob("*") if p.is_file()) / 1e6
report = {
    "base_model": BASE_MODEL,
    "vocab_size": len(tokenizer),
    "vocab": vocab,
    "settings": {
        "max_seconds": MAX_SECONDS, "batch_size": BATCH_SIZE, "grad_accum": GRAD_ACCUM,
        "epochs": EPOCHS, "max_steps": max_steps, "learning_rate": LEARNING_RATE,
        "seed": SEED, "use_uncertain": USE_UNCERTAIN,
    },
    "data": {
        "train_utterances": int(len(train_df)),
        "train_hours": round(float(train_df.duration.sum() / 3600), 2),
        "validation_utterances": int(len(valid_df)),
        "validation_sources": {k: int(v) for k, v in valid_df.source.value_counts().items()},
    },
    "best_step_tser": best_tser,
    "final_scores": final_scores,
    "history": history,
    "model_size_mb": round(model_size_mb, 1),
}
(WORK / "train_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

# on ne garde que le modèle final (limite de 20 Go en sortie de kernel)
for path in (best_dir, WORK / "ckpt_last"):
    if path.exists():
        shutil.rmtree(path)
for path in WORK.glob("*_reference.csv"):
    path.unlink()
for path in WORK.glob("*_prediction.csv"):
    path.unlink()
if (WORK / "__pycache__").exists():
    shutil.rmtree(WORK / "__pycache__")

print(f"modèle : {final_dir}  ({model_size_mb:.0f} Mo)")
print(f"TSER validation : {final_scores}")
print("fichiers :", sorted(p.name for p in WORK.iterdir()))
'''

TRAIN_NEXT = r'''
## Suite

1. **Inférence** : pousser `kaggle/infer` (voir `kaggle/README.md`). Le kernel récupère `model/`
   automatiquement via `kernel_sources`, transcrit `Test.csv`, applique `syllabify()` et écrit
   `submission.csv` dans sa sortie.
2. **Plus de données** : passer `USE_UNCERTAIN=True` (tons incertains) ou augmenter `EPOCHS`.
   Une seconde passe à faible learning rate sur `Train_uncertain` est souvent meilleure qu'un
   mélange direct : garder le modèle, relancer avec `USE_RELIABLE=False`, `USE_UNCERTAIN=True`,
   `LEARNING_RATE=1e-5`.
3. **Frugalité** (éliminatoire pour les prix) : `infer.py` fait déjà l'inférence CPU 1 thread,
   avec `--quantize` (int8 dynamique). Vérifier taille / RTF / RAM avec le script officiel :

```bash
python measure_frugality.py --weights model/ \
    --command "python infer.py --csv {csv} --root {root} --output {output} --model model --quantize" \
    --csv Train_reliable.csv --limit 300
```

4. **Pistes de score** : KenLM construit uniquement sur les transcriptions d'entraînement +
   `pyctcdecode` ; moyennage de checkpoints ; données incertaines filtrées par confiance.
'''


TRAIN_CELLS = [
    md("""
# Fongbe tonal ASR — entraînement (Kaggle GPU)

Fine-tuning de `facebook/w2v-bert-2.0` (600 M, licence MIT) avec une tête CTC sur les caractères.
Le texte est en **NFD** : chaque marque de ton est un symbole séparé, exactement comme dans le score officiel.

- **Données** : `Train_reliable` (~106 h) + `Train_religious` (~40 h).
  Les voix `recommended_validation = 1` et le livre `JDG` sont mis de côté pour valider sur des
  voix et des textes jamais vus (comme le test).
- **Sortie** : `/kaggle/working/model` (poids + processor), `infer.py` (CPU, pour
  `measure_frugality.py`), `train_report.json`, `train_log.csv`.
- **Durée** : ~9 h sur un T4 (2 époques, ~130 h d'audio). `SMOKE_TEST=True` fait un run de ~10 min.

Règles : données confidentielles (kernel **privé**, pas de partage). L'entraînement est libre
(GPU autorisé) ; seule l'inférence finale doit être frugale (≤ 1 Go de poids, RTF ≤ 1 sur un
cœur CPU, ≤ 2 Go de RAM, hors ligne).
"""),
    md("## 0. Réglages\n\nTout se règle dans la cellule suivante."),
    code(TRAIN_CONFIG),
    md("## 1. Dépendances"),
    code(TRAIN_INSTALL),
    md("""
## 2. Fichiers de la compétition

Les CSV et les scripts officiels viennent du dataset Kaggle privé `fongbe-meta`
(créé une fois avec `kaggle/prepare_dataset.sh`, voir `kaggle/README.md`).
"""),
    code(TRAIN_META),
    md("""
## 3. Audio

Les 22 archives sont téléchargées **en flux** depuis le bucket public
`https://storage.googleapis.com/fongbe/` et extraites directement dans `/kaggle/temp`
(pas de `.tar` conservé : ~40 Go d'audio au total, on ne prend que les groupes utiles).
Une archive déjà extraite est ignorée (fichier `.done`).
"""),
    code(TRAIN_DOWNLOAD),
    md("""
## 4. Manifestes et découpage

- `Train_reliable` : les voix `recommended_validation = 1` (~5,3 h) ne servent jamais à l'entraînement.
- `Train_religious` : le livre `JDG` est retiré (même lecteur, texte inédit — comme le test religieux).
- Les phrases de plus de `MAX_SECONDS` sont ignorées à l'entraînement (mémoire) ; elles restent
  transcrites à l'inférence.
"""),
    code(TRAIN_MANIFEST),
    md("""
## 5. Vocabulaire

Le vocabulaire est construit sur **toutes** les transcriptions disponibles (y compris la validation),
pour que `[UNK]` reste exceptionnel. `|` sépare les mots, `[PAD]` est le blank CTC.
"""),
    code(TRAIN_VOCAB),
    md("""
## 6. Pipeline audio

`SeamlessM4TFeatureExtractor` (le frontal officiel de w2v-BERT 2.0) calcule les mel-spectrogrammes
dans les workers du `DataLoader`. Les lots regroupent des phrases de longueur voisine.
"""),
    code(TRAIN_PIPELINE),
    md("""
## 7. Modèle

Tête CTC initialisée aléatoirement, adaptateur de domaine (`add_adapter=True`), gradient
checkpointing pour tenir sur un T4 16 Go, AdamW + warmup/cosinus, fp16 (bf16 si le GPU le permet).
"""),
    code(TRAIN_MODEL),
    md("""
## 8. Entraînement

Boucle avec accumulation de gradient, évaluation périodique sur les voix tenues à l'écart,
sauvegarde du meilleur modèle et arrêt propre au bout de `TIME_BUDGET_H`.
"""),
    code(TRAIN_LOOP),
    md("## 9. Validation finale\n\nScore officiel (`score.py`) sur les voix et le livre tenus à l'écart."),
    code(TRAIN_FINAL_EVAL),
    md("""
## 10. Artefacts

Écrit `model/`, `infer.py`, `syllabify.py`, `train_report.json` dans `/kaggle/working`.
Les checkpoints intermédiaires sont supprimés pour rester sous la limite de 20 Go.
"""),
    code(TRAIN_ARTIFACTS),
    md(TRAIN_NEXT),
]


# --------------------------------------------------------------------------- #
# INFER
# --------------------------------------------------------------------------- #
INFER_CONFIG = r'''
"""Frugal Tonal ASR for Fongbe — inférence et soumission.

Récupère `model/` dans la sortie du kernel `josheren/fongbe-train` (via `kernel_sources`),
télécharge l'audio de test, transcrit, applique `syllabify()` et écrit `submission.csv`.
"""
import math
import os
from pathlib import Path


def _env(name: str, default, cast=str):
    value = os.environ.get(name)
    return default if value is None or value == "" else cast(value)


ON_KAGGLE = Path("/kaggle").exists()
WORK = Path(_env("FONGBE_INFER_WORK", "/kaggle/working" if ON_KAGGLE else "outputs_infer"))
DATA = Path(_env("FONGBE_TEST_DATA", "/kaggle/temp/fongbe_test" if Path("/kaggle/temp").exists() else "/tmp/fongbe_test"))
DOWNLOAD_AUDIO = _env("FONGBE_DOWNLOAD", "1") == "1"

BATCH_SIZE = 8              # phrases par lot
MAX_BATCH_SECONDS = 90.0    # plafond de durée par lot (mémoire GPU)
USE_INT8_CPU = False        # True = chemin frugal (CPU, int8) ; plus lent
CHECK_FRUGALITY = True      # mesure RTF/taille sur quelques fichiers avec infer.py
FRUGALITY_UTTS = 20
SEED = 2026

WORK.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)
print("work :", WORK)
print("data :", DATA)
'''

INFER_INSTALL = r'''
!pip install -q "transformers==5.14.1" "soundfile>=0.12" "rapidfuzz==3.14.5"
'''

INFER_LOCATE = r'''
import sys

from transformers.utils import logging as hf_logging

hf_logging.disable_progress_bar()
hf_logging.set_verbosity_error()


def find_model() -> Path:
    hits = sorted(Path("/kaggle/input").glob("**/model/config.json"))
    if hits:
        return hits[0].parent
    if Path("model/config.json").exists():
        return Path("model").resolve()
    raise FileNotFoundError("model/ introuvable sous /kaggle/input — le kernel train a-t-il terminé ?")


def find_meta() -> Path:
    if Path("Train_reliable.csv").exists():
        return Path(".").resolve()
    hits = sorted(Path("/kaggle/input").glob("**/Train_reliable.csv"))
    if hits:
        return hits[0].parent
    raise FileNotFoundError("CSV de la compétition introuvables — attacher le dataset `fongbe-meta`.")


MODEL_DIR = find_model()
META = find_meta()
sys.path.insert(0, str(META))
for name in ("syllabify.py", "Test.csv", "SampleSubmission.csv"):
    assert (META / name).exists(), f"manquant : {META / name}"
print("modèle :", MODEL_DIR)
print("fichiers officiels :", META)
'''

INFER_DOWNLOAD = r'''
import tarfile
import time
import urllib.request

TEST_ARCHIVES = ["audio_test_000.tar", "audio_test_001.tar"]
AUDIO_BASE = "https://storage.googleapis.com/fongbe"


class ProgressStream:
    def __init__(self, raw, label: str, total: int):
        self.raw, self.label, self.total = raw, label, total
        self.n, self.t0, self.next = 0, time.time(), 0.0

    def read(self, size: int = -1) -> bytes:
        block = self.raw.read(size)
        self.n += len(block)
        now = time.time()
        if now - self.next > 10:
            self.next = now
            mb = self.n / 1e6
            pct = f" {100 * self.n / self.total:5.1f}%" if self.total else ""
            print(f"  {self.label}: {mb:7.1f} MB{pct}  {mb / max(now - self.t0, 1e-9):5.1f} MB/s", flush=True)
        return block


def download_extract(archive: str) -> None:
    marker = DATA / (archive + ".done")
    if marker.exists():
        print("déjà extrait :", archive)
        return
    print("téléchargement :", archive, flush=True)
    request = urllib.request.Request(f"{AUDIO_BASE}/{archive}", headers={"User-Agent": "kaggle-fongbe-asr"})
    with urllib.request.urlopen(request, timeout=120) as response:
        total = int(response.headers.get("Content-Length") or 0)
        stream = ProgressStream(response, archive, total)
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            try:
                tar.extractall(DATA, filter="data")
            except TypeError:
                tar.extractall(DATA)
    marker.touch()
    print("  extrait dans", DATA, flush=True)


if DOWNLOAD_AUDIO:
    for archive in TEST_ARCHIVES:
        download_extract(archive)
else:
    print("téléchargement désactivé (FONGBE_DOWNLOAD=0)")
'''

INFER_MODEL = r'''
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor

torch.manual_seed(SEED)
np.random.seed(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cpu":
    torch.set_num_threads(1)
print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

processor = Wav2Vec2BertProcessor.from_pretrained(MODEL_DIR)
model = Wav2Vec2BertForCTC.from_pretrained(MODEL_DIR).eval()
if USE_INT8_CPU:
    device = "cpu"
    model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    torch.set_num_threads(1)
model.to(device)


def read_audio(path: str) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if sr != 16000:
        raise ValueError(f"{path}: {sr} Hz au lieu de 16 000 Hz")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio


def batches_by_duration(durations, batch_size: int, max_seconds: float):
    """Lots de phrases de longueur voisine, avec un plafond de durée totale."""
    order = np.argsort(durations)
    batches, current, longest = [], [], 0.0
    for i in order:
        duration = float(durations[i])
        if current and (len(current) >= batch_size or max(longest, duration) * (len(current) + 1) > max_seconds):
            batches.append(current)
            current, longest = [], 0.0
        current.append(int(i))
        longest = max(longest, duration)
    if current:
        batches.append(current)
    return batches


@torch.no_grad()
def transcribe(df: pd.DataFrame, batch_size: int = BATCH_SIZE, max_seconds: float = MAX_BATCH_SECONDS):
    texts = [""] * len(df)
    paths = df.wav.tolist()
    batches = batches_by_duration(df.duration.values, batch_size, max_seconds)
    started = time.time()
    for number, idx in enumerate(batches, 1):
        features = [processor(read_audio(paths[i]), sampling_rate=16000).input_features[0] for i in idx]
        batch = processor.pad([{"input_features": f} for f in features], padding=True, return_tensors="pt")
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(**batch).logits
        decoded = processor.batch_decode(logits.float().argmax(-1).cpu().numpy(), skip_special_tokens=True)
        for i, text in zip(idx, decoded):
            texts[i] = text
        if number % 25 == 0 or number == len(batches):
            done = sum(len(b) for b in batches[:number])
            print(f"  lot {number:4d}/{len(batches)}  {done:5d}/{len(df)} phrases  "
                  f"{(time.time() - started) / 60:5.1f} min", flush=True)
    return texts
'''

INFER_RUN = r'''
import time

test = pd.read_csv(META / "Test.csv")
test["wav"] = test.audio_path.map(lambda p: str(DATA / p))
missing = (~test.wav.map(lambda p: Path(p).exists())).sum()
assert missing == 0, f"{missing} fichiers de test manquants : vérifier le téléchargement"

test["duration"] = test.wav.map(lambda p: sf.info(p).duration)
print(f"{len(test):,} phrases de test — {test.duration.sum() / 3600:.1f} h")

started = time.time()
test["transcription"] = transcribe(test)
elapsed = time.time() - started
rtf = elapsed / test.duration.sum()
print(f"transcription : {elapsed / 60:.1f} min — RTF {rtf:.3f} sur {device}")

test[["id", "transcription"]].to_csv(WORK / "test_plain_transcriptions.csv", index=False)
'''

INFER_SUBMISSION = r'''
import re

from syllabify import syllabify

sample = pd.read_csv(META / "SampleSubmission.csv")
submission = pd.DataFrame({"ID": test.id, "Target": test.transcription.fillna("").map(syllabify)})
submission = submission.set_index("ID").reindex(sample.ID).rename_axis("ID").reset_index()

assert list(submission.columns) == ["ID", "Target"], submission.columns
assert len(submission) == len(sample), (len(submission), len(sample))
assert submission.ID.tolist() == sample.ID.tolist(), "l'ordre des ID diffère de SampleSubmission.csv"
assert submission.ID.is_unique
assert submission.Target.notna().all()
assert all(re.fullmatch(r"[a-zɔɖɛ1-5 ]*", text) for text in submission.Target), "sortie non syllabifiée"

submission.to_csv(WORK / "submission.csv", index=False)
print(f"{len(submission):,} lignes — {(submission.Target == '').sum()} transcriptions vides")
print(submission.head(8).to_string(index=False))
print("\nà téléverser sur Zindi :", WORK / "submission.csv")
'''

INFER_FRUGALITY = r'''
if CHECK_FRUGALITY:
    import subprocess
    import sys

    sample_rows = test.head(FRUGALITY_UTTS)[["id", "audio_path"]]
    sample_csv = WORK / "frugality_sample.csv"
    output_csv = WORK / "frugality_output.csv"
    sample_rows.to_csv(sample_csv, index=False)
    infer_script = MODEL_DIR.parent / "infer.py"
    if not infer_script.exists():
        infer_script = MODEL_DIR / "infer.py"

    model_size_mb = sum(p.stat().st_size for p in MODEL_DIR.rglob("*") if p.is_file()) / 1e6
    print(f"taille du modèle : {model_size_mb:.0f} Mo (limite : 1000 Mo)")
    if infer_script.exists():
        command = [
            sys.executable, str(infer_script), "--csv", str(sample_csv), "--root", str(DATA),
            "--output", str(output_csv), "--model", str(MODEL_DIR), "--quantize", "--syllabify",
        ]
        print("mesure CPU 1 thread (int8) sur", FRUGALITY_UTTS, "phrases...")
        started = time.time()
        result = subprocess.run(command, capture_output=True, text=True,
                                env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        elapsed = time.time() - started
        if result.returncode != 0:
            print("échec de infer.py :\n", result.stderr[-3000:])
        else:
            audio_seconds = float(test.head(FRUGALITY_UTTS).duration.sum())
            print(f"RTF CPU estimé : {elapsed / audio_seconds:.2f} (limite : 1.0) — "
                  f"{elapsed:.0f} s pour {audio_seconds:.0f} s d'audio")
            print("pic RAM à vérifier avec measure_frugality.py (limite : 2 Go)")
    else:
        print("infer.py non trouvé dans la sortie du kernel train")
else:
    print("mesure de frugalité désactivée (CHECK_FRUGALITY=False)")
'''

INFER_NEXT = r'''
## Suite

- `submission.csv` est dans la sortie du kernel : `kaggle kernels output josheren/fongbe-infer -p out/`.
- Pour le contrôle final hors ligne, utiliser le script officiel sur une machine Linux :

```bash
python measure_frugality.py --weights model/ \
    --command "python infer.py --csv {csv} --root {root} --output {output} --model model --quantize" \
    --csv Train_reliable.csv --limit 300
```

- Si le RTF dépasse 1, réduire le coût CPU : quantification int8 (déjà proposée), élagage des
  couches hautes, ou distillation vers un encodeur plus petit (`wav2vec2-xls-r-300m`).
- Le classement reste le WER syllabes : un modèle plus gros (mais non frugal) peut être conservé
  pour le score, la contrainte de frugalité ne conditionne que les prix.
'''


INFER_CELLS = [
    md("""
# Fongbe tonal ASR — inférence et soumission

Ce kernel récupère le modèle du kernel `josheren/fongbe-train` (`kernel_sources`), télécharge
l'audio de test, transcrit en lots, applique **`syllabify()`** (obligatoire) et écrit
`submission.csv` au format `ID, Target`.

Il mesure aussi la taille du modèle et un RTF CPU approximatif (int8, 1 thread) pour anticiper
le contrôle de frugalité.
"""),
    md("## 0. Réglages"),
    code(INFER_CONFIG),
    md("## 1. Dépendances"),
    code(INFER_INSTALL),
    md("## 2. Modèle et fichiers officiels"),
    code(INFER_LOCATE),
    md("## 3. Audio de test\n\n2 archives (~2,4 Go) téléchargées en flux depuis le bucket public."),
    code(INFER_DOWNLOAD),
    md("## 4. Modèle et transcription"),
    code(INFER_MODEL),
    md("## 5. Transcription du test"),
    code(INFER_RUN),
    md("## 6. Syllabification et fichier de soumission"),
    code(INFER_SUBMISSION),
    md("## 7. Contrôle de frugalité (indicatif)"),
    code(INFER_FRUGALITY),
    md(INFER_NEXT),
]


# --------------------------------------------------------------------------- #
# metadata
# --------------------------------------------------------------------------- #
def kernel_metadata(kernel_id: str, title: str, code_file: str, sources: list[str]) -> dict:
    return {
        "id": kernel_id,
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [META_DATASET],
        "competition_sources": [],
        "kernel_sources": sources,
        "model_sources": [],
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    write_json(HERE / "train" / "train.ipynb", notebook(TRAIN_CELLS))
    write_json(
        HERE / "train" / "kernel-metadata.json",
        kernel_metadata(TRAIN_ID, "fongbe-train", "train.ipynb", []),
    )
    write_json(HERE / "infer" / "infer.ipynb", notebook(INFER_CELLS))
    write_json(
        HERE / "infer" / "kernel-metadata.json",
        kernel_metadata(INFER_ID, "fongbe-infer", "infer.ipynb", [TRAIN_ID]),
    )
    print("écrit :")
    for path in sorted(HERE.rglob("*")):
        if path.is_file() and path.suffix in {".ipynb", ".json"}:
            print(" ", path.relative_to(HERE.parent))


if __name__ == "__main__":
    main()
