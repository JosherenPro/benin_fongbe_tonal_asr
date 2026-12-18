import glob, os
os.environ.update({'FONGBE_ARCH': 'omni', 'FONGBE_SESSION': '1', 'FONGBE_SEED': '7', 'FONGBE_ADAFACTOR': '1', 'FONGBE_FREEZE': '24', 'FONGBE_LR': '5e-5', 'FONGBE_STEPS': '1500', 'FONGBE_WARMUP': '150', 'FONGBE_SWITCH': '0', 'FONGBE_UNC_KEEP': 'unc_keep.csv', 'FONGBE_SPEED': '0.9,1.1', 'FONGBE_EMA': '0.999', 'FONGBE_EVAL_EVERY': '500', 'FONGBE_CKPT_INPLACE': '1', 'FONGBE_CKPT_MIN': '120', 'FONGBE_STOP_H': '10.6', 'FONGBE_CUDNN_BENCH': '0'})
# Omni CTC 1B v2 converti HF (dataset josheren/omniasr-ctc-1b-v2-hf) : 48 couches, hidden 1280, ffn 5120, 20 têtes
# (logs/convert_1b.log) -> FONGBE_FREEZE 24 = moitié basse de l'encodeur + projection CNN figées, une seule session GPU T4
os.environ['FONGBE_BASE'] = [p for p in glob.glob('/kaggle/input/**/config.json', recursive=True) if 'omniasr-ctc-1b' in p.lower() or '1B' in p][0][:-12]
#!/usr/bin/env python
"""Fongbe tonal ASR — w2v-BERT 2.0 (ou Omnilingual CTC 300M v2, ARCH = "omni") + CTC sur TOUTES les données,
entraîné en plusieurs sessions Kaggle.

Un seul plan d'apprentissage (TOTAL_STEPS pas, warmup + cosinus) découpé en sessions de ~11 h :
chaque session reprend l'état exact (poids, AdamW, GradScaler, pas) écrit par la précédente.
`python kaggle/build_scripts.py` génère kaggle/train_s1..s4 (ce script avec SESSION = 1..4) ;
la session k lit la sortie de la session k-1 via `kernel_sources`.

Données : Train_reliable + Train_religious + Train_uncertain (344 h). Mélange pondéré par source,
puis uncertain (tons incertains) retiré après SWITCH_STEP : la fin du plan, à LR décroissant,
ne voit que des tons fiables.
Trois validations tenues à l'écart (locuteurs/livre + textes retirés du train) :
  reliable  : voix recommended_validation=1 (14 locuteurs)  -> choisit le meilleur modèle
  religious : livre JDG                                     -> surveillance
  uncertain : 8 locuteurs tenus à l'écart                   -> surveillance (sans tons)

Local (smoke test) :
  FONGBE_META=. FONGBE_DATA=data FONGBE_DOWNLOAD=0 FONGBE_SMOKE=1 FONGBE_WORK=/tmp/w python kaggle/fongbe_train.py
"""
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

T0 = time.time()
SESSION = 1  # remplacé par build_scripts.py
ON_KAGGLE = Path("/kaggle/input").exists()
if ON_KAGGLE or Path("/content").exists():   # Kaggle ou Colab
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.14.1",
                    "soundfile>=0.12", "rapidfuzz==3.14.5"], check=True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from transformers import (AutoFeatureExtractor, AutoModelForCTC, AutoProcessor, Wav2Vec2BertProcessor,  # noqa: E402
                          Wav2Vec2CTCTokenizer, Wav2Vec2Processor)
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.disable_progress_bar()
hf_logging.set_verbosity_error()


def env(name, default, cast=str):
    value = os.environ.get(name)
    return default if value in (None, "") else cast(value)


# ------------------------------------------------------------------ réglages
SMOKE = env("FONGBE_SMOKE", "0") == "1"           # run minuscule pour vérifier le pipeline
SESSION = env("FONGBE_SESSION", SESSION, int)       # Colab : 2 dès qu'on reprend un ckpt
SYNC = Path(env("FONGBE_SYNC", ".")) if env("FONGBE_SYNC", "") else None   # Colab : copie sur Drive (VM jetable)
WORK = Path(env("FONGBE_WORK", "/kaggle/working" if ON_KAGGLE else "outputs"))
DATA = Path(env("FONGBE_DATA", "/kaggle/temp/fongbe" if Path("/kaggle/temp").exists() else "/tmp/fongbe"))
DOWNLOAD = env("FONGBE_DOWNLOAD", "1") == "1"
ARCH = "w2vbert"  # remplacé par build_scripts.py --arch
ARCH = env("FONGBE_ARCH", ARCH)
OMNI = ARCH == "omni"       # Omnilingual ASR CTC 300M v2 (Apache 2.0) converti en HF, sinon w2v-BERT 2.0 (MIT)
MMS = ARCH == "mms"         # MMS-1b-all (CC-BY-NC 4.0) : seuls l'adaptateur fon et la tête CTC sont appris
WAV2VEC = OMNI or MMS       # audio brut, CNN figé, réglages d'origine (dropout, SpecAugment)


def find_base() -> str:
    if os.environ.get("FONGBE_BASE"):
        return os.environ["FONGBE_BASE"]
    if MMS:
        return "facebook/mms-1b-all"
    if not OMNI:
        return "facebook/w2v-bert-2.0"
    hits = sorted(c for c in Path("/kaggle/input").glob("**/config.json") if "omniasr-ctc-300m" in str(c).lower())
    if not hits:
        raise FileNotFoundError("modèle Omni converti (omniASR-CTC-300M-v2/) introuvable sous /kaggle/input")
    return str(hits[0].parent)


BASE_MODEL = find_base()
SEED = env("FONGBE_SEED", 2026, int)   # graine d'échantillonnage/vitesse : à changer d'un tour à l'autre (sinon mêmes lots rejoués)
SPLIT_SEED = 42

MAX_SECONDS = 15.0          # phrases plus longues écartées (8 % d'uncertain, ~0 % ailleurs)
BATCH_SIZE = env("FONGBE_BATCH", 4, int)       # phrases par micro-lot (T4 16 Go, comme le starter)
GRAD_ACCUM = env("FONGBE_ACCUM", 8, int)       # lot effectif 32
TOTAL_STEPS = env("FONGBE_STEPS", 8000, int)   # plan complet (≈ 2 époques-équivalent, ≈ 3 sessions de 11 h)
SWITCH_STEP = env("FONGBE_SWITCH", 5000, int)  # à partir d'ici : uncertain retiré (0 = jamais vu)
WARMUP_STEPS = env("FONGBE_WARMUP", 500, int)
# 2e passe (locale) : repart des poids d'un modèle fini, optimiseur et plan neufs
INIT = env("FONGBE_INIT", "")                  # ex. out/train_s2/model
SPECAUG = env("FONGBE_SPECAUG", 0.0, float)    # w2v-BERT : mask_time_prob (0 = recette du starter ; conseillé 0.03-0.05)
SPEED = [float(x) for x in env("FONGBE_SPEED", "").split(",") if x]   # ex. "0.9,1.1" : vitesse ~U[min,max], train seulement
EMA = env("FONGBE_EMA", 0.0, float)            # ex. 0.999 : moyenne des poids appris, fp32 sur GPU (+2,4 Go w2v-BERT 600M)
UNC_KEEP = env("FONGBE_UNC_KEEP", "")          # CSV id (kaggle/score_uncertain.py) : seules ces phrases uncertain restent
WITH_VAL = env("FONGBE_WITH_VAL", "0") == "1"  # entraînement final : validations reliable/religious dans le train
DROPOUT = env("FONGBE_DROPOUT", 0.0, float)    # w2v-BERT : dropouts cachés / attention / projection
ADAM8 = env("FONGBE_ADAM8", "0") == "1"        # bitsandbytes AdamW8bit : tient sur 8 Go
ADAFACTOR = env("FONGBE_ADAFACTOR", "0") == "1"  # TPU / Omni 1B : état d'optimiseur factorisé, quasi nul
FREEZE = env("FONGBE_FREEZE", 0, int)          # w2v-BERT : projection + N premières couches figées (mémoire)
XLA = env("FONGBE_XLA", "0") == "1"           # TPU (torch_xla) : formes fixes, bf16, sans GradScaler ni checkpointing
PSEUDO = env("FONGBE_PSEUDO", "")              # pseudo.csv (kaggle/pseudo_label.py) -> source « pseudo »
PSEUDO_CONF = env("FONGBE_PSEUDO_CONF", 0.95, float)
PSEUDO_MIX = env("FONGBE_PSEUDO_MIX", 0.25, float)
RELABEL = env("FONGBE_RELABEL", "")            # id,transcription : uncertain réétiqueté par un modèle -> source « relabel »
RELABEL_MIX = env("FONGBE_RELABEL_MIX", 0.3, float)
LEARNING_RATE = env("FONGBE_LR", 1e-3 if MMS else 5e-5, float)   # adaptateur MMS : 1e-3 (recette MMS)
MIN_LR_RATIO = 0.04         # cosinus jusqu'à 2e-6
# probabilité de tirer un micro-lot dans chaque source
MIX_PHASE1 = {"reliable": 0.37, "religious": 0.08, "uncertain": 0.55}
MIX_PHASE2 = {"reliable": 0.80, "religious": 0.20}
if PSEUDO:                  # poids relatifs : le sampler renormalise
    MIX_PHASE2["pseudo"] = PSEUDO_MIX / (1 - PSEUDO_MIX)
if RELABEL:
    MIX_PHASE2["relabel"] = RELABEL_MIX / (1 - RELABEL_MIX)
EVAL_EVERY = env("FONGBE_EVAL_EVERY", 1000, int)   # validations rapides (3 × ~300 phrases)
FAST_PER_SOURCE = 300
CKPT_INPLACE = env("FONGBE_CKPT_INPLACE", "0") == "1"   # ancien ckpt supprimé avant d'écrire le nouveau (disque 20 Go)
CKPT_EVERY_MIN = env("FONGBE_CKPT_MIN", 60, float)   # sauvegarde complète (≈ 7 Go, Omni ≈ 3,6 Go)
STOP_TRAIN_H = env("FONGBE_STOP_H", 10.6, float)      # depuis le lancement : laisse le temps de sauvegarder
MAX_SESSION_STEPS = env("FONGBE_MAX_SESSION_STEPS", 0, int)   # 0 = illimité (tests de reprise)
UNC_VAL_SPEAKERS = ["UNC_S010", "UNC_S015", "UNC_S028", "UNC_S058",
                    "UNC_S059", "UNC_S063", "UNC_S069", "UNC_S072"]
RELIGIOUS_VAL_BOOKS = ["JDG"]
# bucket GCS fermé le 27/11 : dataset HF officiel, à accès accepté -> jeton HF (secret Kaggle HF_TOKEN)
AUDIO_BASE = env("FONGBE_AUDIO_BASE", "https://huggingface.co/datasets/JaimeMaLangue/JML-Hackathon-fon-asr-data/resolve/main")
ARCHIVES = {
    "reliable": [f"audio_train_reliable_{i:03d}.tar" for i in range(6)],
    "religious": [f"audio_train_religious_{i:03d}.tar" for i in range(3)],
    "uncertain": [f"audio_train_uncertain_{i:03d}.tar" for i in range(11)],
}

if SMOKE:
    TOTAL_STEPS, SWITCH_STEP, WARMUP_STEPS, EVAL_EVERY = 12, 6, 2, 6
    BATCH_SIZE, GRAD_ACCUM, FAST_PER_SOURCE = 2, 2, 8
    STOP_TRAIN_H, CKPT_EVERY_MIN = 1.0, 10_000

WORK.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)
CKPT = WORK / "ckpt"
BEST = WORK / "model"
print(f"session {SESSION} | work {WORK} | data {DATA} | smoke {SMOKE}", flush=True)
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), flush=True)


# ------------------------------------------------------------------ fichiers officiels
def find_meta() -> Path:
    if os.environ.get("FONGBE_META"):
        return Path(os.environ["FONGBE_META"]).resolve()
    hits = sorted(Path("/kaggle/input").glob("**/Train_reliable.csv"))
    if not hits:
        raise FileNotFoundError("dataset `fongbe-meta` introuvable sous /kaggle/input")
    return hits[0].parent


META = find_meta()
sys.path.insert(0, str(META))
from normalize import tonal_target  # noqa: E402
from score import measure  # noqa: E402

print("fichiers officiels :", META, flush=True)


# ------------------------------------------------------------------ reprise
def find_resume():
    """Dossier ckpt/ de la session précédente (FONGBE_RESUME en local, sinon kernel_sources)."""
    if os.environ.get("FONGBE_RESUME"):
        return Path(os.environ["FONGBE_RESUME"])
    hits = sorted(Path("/kaggle/input").glob("**/ckpt/state.pt")) if ON_KAGGLE else []
    return hits[0].parent if hits else None


RESUME = find_resume()
if SESSION > 1 and RESUME is None:
    raise FileNotFoundError(f"session {SESSION} : ckpt/state.pt de la session précédente introuvable "
                            "(la session précédente est-elle COMPLETE ?)")
if SESSION == 1 and RESUME is not None:
    raise RuntimeError("session 1 avec un checkpoint en entrée : retirer kernel_sources")
state = torch.load(RESUME / "state.pt", map_location="cpu", weights_only=False) if RESUME else None
start_step = state["step"] if state else 0
print("reprise :", RESUME, "| pas", start_step, flush=True)


# ------------------------------------------------------------------ découpage train / validations
df = pd.concat([pd.read_csv(META / f"Train_{k}.csv").assign(source=k)
                for k in ("reliable", "religious", "uncertain")], ignore_index=True)
df["target"] = df.transcription.fillna("").map(tonal_target)
ok = (df.duration.between(0.5, MAX_SECONDS) & (df.target.str.len() > 0)
      & (df.target.str.len() <= 25 * df.duration))
val_rel = (df.source == "reliable") & (df.recommended_validation == 1)
val_rlg = (df.source == "religious") & df.book.isin(RELIGIOUS_VAL_BOOKS)
val_unc = (df.source == "uncertain") & df.speaker_id.isin(UNC_VAL_SPEAKERS)
pool = (val_rel | val_rlg | val_unc) & ok                              # évaluation finale complète
train_mask = ok & ~(val_rel | val_rlg | val_unc) & ~df.target.isin(set(df.target[pool]))  # anti-fuite
if WITH_VAL:                # seuls les locuteurs uncertain de validation (et leurs textes) restent hors train
    train_mask = ok & ~val_unc & ~df.target.isin(set(df.target[val_unc & ok]))
    print("FONGBE_WITH_VAL : validations reliable/religious dans le train (scores biaisés)", flush=True)


# ------------------------------------------------------------------ audio (FLAC sans perte : 42 Go -> ~20 Go)
def hf_token() -> str:   # lu une seule fois, hors threads (le client des secrets Kaggle échoue en parallèle)
    if not os.environ.get("HF_TOKEN") and ON_KAGGLE:
        from kaggle_secrets import UserSecretsClient
        for attempt in range(1, 6):
            try:
                os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
                break
            except Exception as error:
                print(f"secret HF_TOKEN : essai {attempt}/5 ({error})", flush=True)
                time.sleep(10)
        else:
            raise RuntimeError("secret HF_TOKEN illisible : le cocher dans Add-ons > Secrets du kernel")
    return os.environ.get("HF_TOKEN", "")


def convert_archive(archive: str) -> None:
    marker = DATA / f"{archive}.done"
    if marker.exists():
        return
    for attempt in range(1, 4):
        try:
            started, n = time.time(), 0
            headers = {"User-Agent": "kaggle-fongbe-asr"}
            if hf_token():
                headers["Authorization"] = f"Bearer {hf_token()}"
            request = urllib.request.Request(f"{AUDIO_BASE}/{archive}", headers=headers)
            with urllib.request.urlopen(request, timeout=120) as response, \
                    tarfile.open(fileobj=response, mode="r|") as tar:
                for member in tar:
                    parts = Path(member.name).parts
                    if not member.isfile() or not member.name.endswith(".wav"):
                        continue
                    if member.name.startswith("/") or ".." in parts:
                        raise ValueError(f"chemin suspect dans {archive}: {member.name}")
                    audio, sr = sf.read(io.BytesIO(tar.extractfile(member).read()), dtype="int16")
                    dest = DATA / Path(member.name).with_suffix(".flac")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(dest, audio, sr, format="FLAC", subtype="PCM_16")
                    n += 1
            marker.touch()
            print(f"  {archive}: {n} fichiers en {time.time() - started:.0f} s", flush=True)
            return
        except Exception as error:  # réseau, archive tronquée : on recommence l'archive
            print(f"  {archive}: échec essai {attempt}/3 ({error!r})", flush=True)
            time.sleep(15)
    raise RuntimeError(f"téléchargement impossible : {archive}")


if DOWNLOAD:
    archives = [group[0] for group in ARCHIVES.values()] if SMOKE else sum(ARCHIVES.values(), [])
    hf_token()
    print(f"audio : {len(archives)} archives — {shutil.disk_usage(DATA).free / 1e9:.0f} Go libres", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool_ex:   # libsndfile relâche le GIL
        list(pool_ex.map(convert_archive, archives))
    print(f"audio prêt en {(time.time() - T0) / 60:.1f} min — "
          f"{shutil.disk_usage(DATA).free / 1e9:.0f} Go libres", flush=True)


def audio_file(rel: str) -> str:
    path = DATA / rel
    flac = path.with_suffix(".flac")
    return str(flac) if flac.exists() else str(path) if path.exists() else ""


df["wav"] = df.audio_path.map(audio_file)
needed = train_mask | pool
missing = int((needed & (df.wav == "")).sum())
if missing:
    if not SMOKE and env("FONGBE_ALLOW_MISSING", "0") != "1":
        raise FileNotFoundError(f"{missing} fichiers audio manquants (archives incomplètes)")
    print(f"ATTENTION : {missing} fichiers audio manquants ignorés", flush=True)
have = df.wav != ""
train_df = df[train_mask & have]
if UNC_KEEP:                # filtre par confiance CTC : uncertain réduit aux id listés (relabel non touché)
    if not Path(UNC_KEEP).exists():   # Kaggle : cherché par son nom dans les datasets en entrée
        hits = sorted(Path("/kaggle/input").glob(f"**/{Path(UNC_KEEP).name}"))
        if not hits:
            raise FileNotFoundError(f"FONGBE_UNC_KEEP introuvable : {UNC_KEEP}")
        UNC_KEEP = str(hits[0])
    keep = set(pd.read_csv(UNC_KEEP, usecols=["id"]).id)
    unc = train_df.source == "uncertain"
    train_df = train_df[~unc | train_df.id.isin(keep)]
    kept = int((train_df.source == "uncertain").sum())
    # part d'uncertain en phase 1 réduite d'autant (mêmes époques sur le sous-ensemble), les autres
    # sources reprennent le reste ; somme toujours 1 (le décompte d'époques ci-dessous en dépend)
    p1 = MIX_PHASE1["uncertain"]
    q1 = p1 * kept / max(1, int(unc.sum()))
    MIX_PHASE1 = {k: (q1 if k == "uncertain" else v * (1 - q1) / (1 - p1)) for k, v in MIX_PHASE1.items()}
    print(f"uncertain gardé ({UNC_KEEP}) : {kept:,}/{int(unc.sum()):,} phrases, "
          f"poids phase 1 -> {MIX_PHASE1['uncertain']:.3f}", flush=True)
if SMOKE:
    if train_df.empty:          # local : seul l'audio de validation est présent, il suffit pour tester le pipeline
        train_df = df[val_rel & ok & have]
    train_df = train_df.groupby("source", group_keys=False).head(64)
if PSEUDO:                  # test transcrit par un modèle (pas d'annotation humaine), filtré sur la confiance
    p = pd.read_csv(PSEUDO).query("conf >= @PSEUDO_CONF").merge(pd.read_csv(META / "Test.csv"), on="id")
    p = p.assign(source="pseudo", target=p.transcription.fillna("").map(tonal_target), wav=p.audio_path.map(audio_file))
    p = p[p.duration.between(0.5, MAX_SECONDS) & (p.target.str.len() > 0) & (p.wav != "")]
    train_df = pd.concat([train_df, p.head(64) if SMOKE else p], ignore_index=True)
if RELABEL:                 # Train_uncertain réétiqueté automatiquement (tons du modèle) ; mêmes exclusions que uncertain
    u = df[(df.source == "uncertain") & train_mask & have].drop(columns=["transcription", "target"])
    r = pd.read_csv(RELABEL, usecols=["id", "transcription"]).merge(u, on="id").assign(source="relabel")
    r["target"] = r.transcription.fillna("").map(tonal_target)
    r = r[r.target.str.len() > 0]
    train_df = pd.concat([train_df, r.head(64) if SMOKE else r], ignore_index=True)
    print(f"relabel : {len(r):,} phrases {r.duration.sum() / 3600:.1f} h", flush=True)


def pick(mask, n, by):
    """~n phrases (textes distincts) stratifiées par `by` ; reproductible (SPLIT_SEED)."""
    d = df[mask].drop_duplicates("target")
    if d.empty:                 # local : source sans audio
        return d
    return d.groupby(by, group_keys=False).sample(frac=min(1.0, n / len(d)), random_state=SPLIT_SEED)


# validations rapides (pendant l'entraînement) et pools complets (évaluation finale)
fast = {"reliable": pick(val_rel & ok & have, FAST_PER_SOURCE, "speaker_id"),
        "religious": pick(val_rlg & ok & have, FAST_PER_SOURCE, "chapter"),
        "uncertain": pick(val_unc & ok & have, FAST_PER_SOURCE, ["speaker_id", "protocol"])}
pools = {"reliable": df[val_rel & pool & have], "religious": df[val_rlg & pool & have],
         "uncertain": df[val_unc & pool & have]}
if SMOKE:
    fast = {k: v.head(FAST_PER_SOURCE) for k, v in fast.items()}
    pools = {k: v.head(16) for k, v in pools.items()}
fast = {k: v.reset_index(drop=True) for k, v in fast.items()}
pools = {k: v.reset_index(drop=True) for k, v in pools.items()}

print("entraînement :", flush=True)
for source, group in train_df.groupby("source"):
    print(f"  {source:10s} {len(group):7,d} phrases  {group.duration.sum() / 3600:6.1f} h", flush=True)
for name, sets in (("validation rapide", fast), ("évaluation finale", pools)):
    print(f"{name} : " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()), flush=True)
for source in ("reliable", "religious", "uncertain"):
    draws = (MIX_PHASE1.get(source, 0) * SWITCH_STEP + MIX_PHASE2.get(source, 0) * (TOTAL_STEPS - SWITCH_STEP))
    seen = draws * GRAD_ACCUM * BATCH_SIZE
    print(f"  {source:10s} ≈ {seen / max(1, (train_df.source == source).sum()):.1f} époques sur le plan", flush=True)


# ------------------------------------------------------------------ vocabulaire (fixe : tous les textes)
chars = sorted({c for text in df.target for c in text if c != " "})
vocab = {c: i for i, c in enumerate(chars)}
vocab.update({"|": len(vocab), "[UNK]": len(vocab) + 1, "[PAD]": len(vocab) + 2})
if state is not None and state["vocab"] != vocab:
    raise RuntimeError("le vocabulaire diffère de la session précédente")
(WORK / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
tokenizer = Wav2Vec2CTCTokenizer(str(WORK / "vocab.json"), unk_token="[UNK]", pad_token="[PAD]",
                                 word_delimiter_token="|", bos_token=None, eos_token=None)
feature_extractor = AutoFeatureExtractor.from_pretrained(BASE_MODEL, return_attention_mask=True)
INPUT = feature_extractor.model_input_names[0]     # input_features (w2v-BERT) / input_values (Omni)
processor = (Wav2Vec2Processor if WAV2VEC else Wav2Vec2BertProcessor)(feature_extractor=feature_extractor,
                                                                    tokenizer=tokenizer)
print(f"{len(vocab)} symboles : {' '.join(chars)}", flush=True)


# ------------------------------------------------------------------ données -> lots
def load_audio(path: str) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if sr != 16000:
        raise ValueError(f"{path}: {sr} Hz au lieu de 16 000 Hz")
    return audio.mean(axis=1) if audio.ndim > 1 else audio


def speed_perturb(audio: np.ndarray, lo: float, hi: float, seed: list, max_len: int) -> np.ndarray:
    """Vitesse ~U[lo,hi] (tempo + hauteur) par interpolation linéaire ; tirage fixé par `seed`.
    Facteur relevé si besoin pour ne pas dépasser max_len échantillons."""
    factor = max(np.random.default_rng(seed).uniform(lo, hi), len(audio) / max_len)
    n = max(1, int(round(len(audio) / factor)))
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


class SpeechDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, labels: bool = True):
        self.paths = frame.wav.tolist()
        self.targets = frame.target.tolist() if labels else None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        k = None
        if isinstance(i, tuple):    # (position, micro-lot) : vient de MixSampler, donc entraînement
            i, k = i
        audio = load_audio(self.paths[i])
        if SPEED and k is not None:  # graine (SEED, micro-lot, position) : reprise exacte sans RNG à sauvegarder
            audio = speed_perturb(audio, SPEED[0], SPEED[-1], [SEED, k, i], int(MAX_SECONDS * 16000))
        item = {INPUT: feature_extractor(audio, sampling_rate=16000)[INPUT][0]}
        if self.targets is not None:
            item["labels"] = tokenizer(self.targets[i]).input_ids
        return item


PER_SEC = 16000 if WAV2VEC else 50     # longueur d'entrée par seconde (onde brute / trames w2v-BERT)


def pad_to(t, length, value):
    return torch.nn.functional.pad(t, (0, 0) * (t.dim() - 2) + (0, length - t.shape[1]), value=value)


def collate(items):
    batch = feature_extractor.pad([{INPUT: x[INPUT]} for x in items], padding=True, return_tensors="pt")
    if "labels" in items[0]:
        labels = tokenizer.pad([{"input_ids": x["labels"]} for x in items], padding=True, return_tensors="pt")
        batch["labels"] = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
    if XLA:     # formes fixes : paliers de 5 s, cibles à 25 car./s max -> 3 graphes compilés au lieu d'un par lot
        n = 5 * PER_SEC * math.ceil(batch[INPUT].shape[1] / (5 * PER_SEC))
        batch[INPUT] = pad_to(batch[INPUT], n, 0.0)
        batch["attention_mask"] = pad_to(batch["attention_mask"], n, 0)
        if "labels" in batch:
            batch["labels"] = pad_to(batch["labels"], int(25 * MAX_SECONDS), -100)
    return batch


train_df = train_df.reset_index(drop=True)
SOURCES = sorted(train_df.source.unique())
# positions (dans train_df) triées par durée, par source : un micro-lot = phrases de durée voisine
by_source = {s: train_df.index[train_df.source == s][np.argsort(train_df.duration[train_df.source == s].values)]
             .to_numpy() for s in SOURCES}


class MixSampler:
    """Micro-lot k déterminé par (SEED, k) seulement : la reprise reproduit exactement la suite."""

    def __init__(self, first: int, last: int):
        self.first, self.last = first, last

    def __len__(self):
        return self.last - self.first

    def __iter__(self):
        for k in range(self.first, self.last):
            rng = np.random.default_rng([SEED, k])
            mix = MIX_PHASE1 if k // GRAD_ACCUM < SWITCH_STEP else MIX_PHASE2
            names = [s for s in SOURCES if mix.get(s, 0) > 0]
            weights = np.array([mix[s] for s in names]) / sum(mix[s] for s in names)
            order = by_source[names[rng.choice(len(names), p=weights)]]
            i = int(rng.integers(0, max(1, len(order) - BATCH_SIZE + 1)))
            batch = order[i:i + BATCH_SIZE].tolist()
            yield [(j, k) for j in batch] if SPEED else batch


# ------------------------------------------------------------------ modèle, optimiseur
device = "cuda" if torch.cuda.is_available() else "cpu"
if XLA:
    import torch_xla.core.xla_model as xm
    device = xm.xla_device()
torch.manual_seed(SEED)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = os.environ.get('FONGBE_CUDNN_BENCH', '1') == '1'  # 0 : évite le ré-autotune sur longueurs variables (V100 : 4x plus rapide)


def omni_head(old: torch.nn.Linear) -> torch.nn.Linear:
    """Tête CTC sur notre vocabulaire, initialisée avec les lignes de la tête d'origine pour les mêmes symboles."""
    if MMS:   # vocabulaire de l'adaptateur fon ; blank CTC = <pad>
        omni_vocab = AutoProcessor.from_pretrained(BASE_MODEL, target_lang="fon").tokenizer.get_vocab()
        alias = {"[PAD]": "<pad>", "[UNK]": "<unk>"}
    else:     # <s> = blank CTC d'Omni
        omni_vocab = json.loads(Path(BASE_MODEL, "vocab.json").read_text(encoding="utf-8"))
        alias = {"|": " ", "[PAD]": "<s>", "[UNK]": "<unk>"}
    new = torch.nn.Linear(old.in_features, len(vocab))
    missing = [c for c in vocab if alias.get(c, c) not in omni_vocab]
    with torch.no_grad():
        for c, i in vocab.items():
            if c not in missing:
                j = omni_vocab[alias.get(c, c)]
                new.weight[i], new.bias[i] = old.weight[j], old.bias[j]
    print(f"tête Omni : {len(vocab) - len(missing)}/{len(vocab)} lignes reprises, nouvelles : {missing}", flush=True)
    return new


# w2v-BERT : recette validée du starter (sans dropout ni masquage) ; Omni : réglages d'origine (dropout 0.1, SpecAugment)
extra = {} if WAV2VEC else dict(attention_dropout=DROPOUT, hidden_dropout=DROPOUT, feat_proj_dropout=DROPOUT,
                             mask_time_prob=SPECAUG, layerdrop=0.0, add_adapter=True)
if INIT and RESUME is None:
    if json.loads(Path(INIT, "vocab.json").read_text(encoding="utf-8")) != vocab:
        raise RuntimeError(f"vocabulaire de {INIT} différent")
    print("poids de départ :", INIT, flush=True)
fresh_omni = WAV2VEC and RESUME is None        # tête Omni gardée au chargement, remplacée juste après
head = {} if fresh_omni else dict(pad_token_id=tokenizer.pad_token_id, vocab_size=len(tokenizer),
                                  ignore_mismatched_sizes=True)
if MMS and RESUME is None:
    extra["target_lang"] = "fon"            # charge l'adaptateur fon et sa tête
model = AutoModelForCTC.from_pretrained(str(RESUME / "model") if RESUME else INIT or BASE_MODEL,
                                        ctc_loss_reduction="mean", ctc_zero_infinity=True, **extra, **head)
if fresh_omni:
    model.lm_head = omni_head(model.lm_head)
    model.config.vocab_size, model.config.pad_token_id = len(vocab), tokenizer.pad_token_id
if MMS:
    model.freeze_base_model()               # tout figé sauf adaptateurs et tête (≈ 2 M + tête)
    for name, p in model.named_parameters():
        p.requires_grad = "adapter_layer" in name or name.startswith("lm_head")
if FREEZE:
    frozen = ("feature_projection.",) + tuple(f"encoder.layers.{i}." for i in range(FREEZE))
    for name, p in model.named_parameters():
        if any(f in name for f in frozen):
            p.requires_grad = False
if WAV2VEC:
    model.freeze_feature_encoder()          # CNN sur l'onde brute : figé, comme d'usage pour wav2vec2
if getattr(model.config, "mask_feature_prob", 0) > 0:   # 0 partout (w2v-BERT, Omni) : masque temporel seul
    print(f"ATTENTION : masque fréquentiel actif (mask_feature_prob {model.config.mask_feature_prob})", flush=True)
model = model.to(device)
if not XLA:   # le checkpointing non réentrant cherche torch.xla et plante ; MMS (adaptateurs seuls) tient sans
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})   # grads vers les adaptateurs
model.train()
if ADAM8:
    import bitsandbytes as bnb
AdamW = bnb.optim.AdamW8bit if ADAM8 else torch.optim.AdamW
trainable = [p for p in model.parameters() if p.requires_grad]
if ADAFACTOR:
    from transformers.optimization import Adafactor
    optimizer = Adafactor(trainable, lr=LEARNING_RATE, scale_parameter=False, relative_step=False, warmup_init=False, weight_decay=0.01)
else:
    optimizer = AdamW(trainable, lr=LEARNING_RATE, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01)
use_bf16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda" and not use_bf16)
if state is not None:
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])


def ema_update(ema: list, params: list, decay: float) -> None:
    """ema <- decay * ema + (1 - decay) * p, en fp32."""
    with torch.no_grad():
        for e, p in zip(ema, params):
            e.lerp_(p.detach().float(), 1 - decay)


def swap_ema() -> None:
    """Échange poids appris <-> EMA (sans copie) ; deux appels rétablissent l'état."""
    for i, p in enumerate(trainable):
        p.data, ema[i] = ema[i], p.data


# EMA fp32 sur GPU : w2v-BERT 600M ≈ 2,4 Go de plus, acceptable sur T4 16 Go ; sauvegardé dans state.pt
ema = None
if EMA:
    ema = ([e.to(device) for e in state["ema"]] if state is not None and state.get("ema") is not None
           else [p.detach().float().clone() for p in trainable])
print(f"{device} {torch.cuda.get_device_name(0) if device == 'cuda' else ''} | "
      f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f} M paramètres "
      f"({sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f} M appris) | "
      f"{'bf16' if use_bf16 else 'fp16' if device == 'cuda' else 'fp32'}", flush=True)


def lr_at(step: int) -> float:
    """Warmup linéaire puis cosinus jusqu'à MIN_LR_RATIO, sur le plan complet (indépendant des sessions)."""
    if step < WARMUP_STEPS:
        return LEARNING_RATE * (step + 1) / WARMUP_STEPS
    progress = min(1.0, (step - WARMUP_STEPS) / max(1, TOTAL_STEPS - WARMUP_STEPS))
    return LEARNING_RATE * (MIN_LR_RATIO + (1 - MIN_LR_RATIO) * 0.5 * (1 + math.cos(math.pi * progress)))


def autocast():
    if XLA:
        return torch.autocast("xla", dtype=torch.bfloat16)
    return torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device == "cuda")


@torch.no_grad()
def predict(frame: pd.DataFrame, batch_size: int = 8) -> list:
    dataset, texts = SpeechDataset(frame, labels=False), [""] * len(frame)
    model.eval()
    order = np.argsort(frame.duration.values)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size].tolist()
        batch = collate([dataset[i] for i in idx])
        with autocast():
            logits = model(**{INPUT: batch[INPUT].to(device)}, attention_mask=batch["attention_mask"].to(device)).logits
        for i, text in zip(idx, processor.batch_decode(logits.float().argmax(-1).cpu().numpy(),
                                                        skip_special_tokens=True)):
            texts[i] = text
    model.train()
    return texts


def evaluate(sets: dict) -> dict:
    out = {}
    for name, frame in sets.items():
        if len(frame) == 0:
            continue
        r = measure(list(zip(frame.transcription.fillna(""), predict(frame))))
        out[name] = {"score": round(r["score"], 4), "TSER": round(r["TSER"], 4),
                     "TER_cond": round(r["TER_conditional"], 4),
                     "SER_sans_tons": round(r["segmental_SER_without_tones"], 4), "n": len(frame)}
    return out


def save_model(path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    processor.save_pretrained(tmp)
    shutil.rmtree(path, ignore_errors=True)
    tmp.rename(path)


def save_checkpoint() -> None:
    """Écriture atomique : ckpt.tmp complet, puis remplacement de ckpt."""
    tmp, old = WORK / "ckpt.tmp", WORK / "ckpt.old"
    shutil.rmtree(tmp, ignore_errors=True)
    if CKPT_INPLACE:   # Kaggle : /kaggle/working limité à 20 Go, deux ckpt (≈ 9 Go chacun) + model/ ne tiennent pas
        shutil.rmtree(CKPT, ignore_errors=True)   # fenêtre sans ckpt pendant l'écriture (≈ 2 min) : accepté
    tmp.mkdir()
    model.save_pretrained(tmp / "model")
    (xm.save if XLA else torch.save)({"step": step, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "vocab": vocab, "best": best, "history": history, "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if device == "cuda" else [],
                "ema": [e.cpu() for e in ema] if ema is not None else None}, tmp / "state.pt")
    if CKPT.exists():
        CKPT.rename(old)
    tmp.rename(CKPT)
    shutil.rmtree(old, ignore_errors=True)
    print(f"  checkpoint pas {step} écrit ({(time.time() - T0) / 3600:.2f} h)", flush=True)
    sync()


def sync() -> None:
    """Copie ckpt/, model/ et le rapport vers SYNC (Drive) : copie .tmp complète, puis remplacement.
    ckpt/ absent en local (plan terminé) -> retiré de SYNC, pour ne pas reprendre un plan fini."""
    if SYNC is None:
        return
    SYNC.mkdir(parents=True, exist_ok=True)
    for name in ("ckpt", "model", "model_final", "train_report.json"):
        src, dst, tmp = WORK / name, SYNC / name, SYNC / f"{name}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        if src.is_dir():
            shutil.copytree(src, tmp)
        elif src.exists():
            shutil.copy(src, tmp)
        elif name != "ckpt":
            continue
        if dst.is_dir():
            shutil.rmtree(dst)
        elif dst.exists():
            dst.unlink()
        if tmp.exists():
            tmp.rename(dst)
    print(f"  copié vers {SYNC}", flush=True)


# le meilleur modèle des sessions précédentes suit dans la sortie
best = state["best"] if state else {"score": float("inf"), "step": None}
history = state["history"] if state else []
if RESUME is not None and (RESUME.parent / "model" / "config.json").exists() and not BEST.exists():
    shutil.copytree(RESUME.parent / "model", BEST)


# ------------------------------------------------------------------ boucle
def validate() -> None:
    global best
    if ema is not None:         # validation et model/ sur les poids EMA
        swap_ema()
    scores = evaluate(fast)
    history.append({"step": step, "lr": lr_at(step), "loss": float(np.mean(running[-200:])), **scores})
    print(f"  >>> pas {step} : " + " | ".join(f"{k} {v['score']} (sans tons {v['SER_sans_tons']})"
                                                for k, v in scores.items()) + (" [EMA]" if ema is not None else ""),
          flush=True)
    if WITH_VAL:                # validations dans le train : pas de « meilleur », on garde le dernier
        save_model(BEST)
        print(f"  >>> FONGBE_WITH_VAL : dernier modèle (pas {step}) -> {BEST} (scores ci-dessus biaisés)", flush=True)
    elif "reliable" in scores and scores["reliable"]["score"] < best["score"]:
        best = {"score": scores["reliable"]["score"], "step": step}
        save_model(BEST)
        print(f"  >>> meilleur modèle (reliable {best['score']}) -> {BEST}", flush=True)
    if ema is not None:
        swap_ema()


step = start_step
end_step = TOTAL_STEPS if not MAX_SESSION_STEPS else min(TOTAL_STEPS, start_step + MAX_SESSION_STEPS)
loader = DataLoader(SpeechDataset(train_df), batch_sampler=MixSampler(step * GRAD_ACCUM, end_step * GRAD_ACCUM),
                    collate_fn=collate, num_workers=min(4, os.cpu_count() or 1),
                    pin_memory=device == "cuda", persistent_workers=False)
running, micro, t_loop, last_ckpt = [], 0, time.time(), time.time()
optimizer.zero_grad(set_to_none=True)
print(f"entraînement : pas {step} -> {end_step} (plan {TOTAL_STEPS})", flush=True)
batches = iter(loader)          # tire la graine des workers : AVANT de restaurer l'état aléatoire
if state is not None:           # dropouts actifs (final_dropout, conformer_conv_dropout) : reprise exacte
    torch.set_rng_state(state["rng_cpu"])
    if device == "cuda" and len(state["rng_cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state["rng_cuda"])
for batch in batches:
    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    with autocast():
        loss = model(**batch).loss / GRAD_ACCUM
    scaler.scale(loss).backward() if scaler.is_enabled() else loss.backward()
    if XLA:
        xm.mark_step()          # exécute le graphe du micro-lot (sinon il grossit sur tout l'accumulé)
    running.append(loss.item() * GRAD_ACCUM)
    micro += 1
    if micro % GRAD_ACCUM:
        continue
    for group in optimizer.param_groups:
        group["lr"] = lr_at(step)
    if scaler.is_enabled():
        scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if scaler.is_enabled():
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if ema is not None:
        ema_update(ema, trainable, EMA)
    if XLA:
        xm.mark_step()
    step += 1

    done = step - start_step
    if step % 50 == 0 or SMOKE:
        per_step = (time.time() - t_loop) / done
        print(f"pas {step:5d}/{TOTAL_STEPS}  loss {np.mean(running[-400:]):.3f}  lr {lr_at(step - 1):.2e}  "
              f"{per_step:4.1f} s/pas  {(time.time() - T0) / 3600:5.2f} h", flush=True)
    if done == 200:
        per_step = (time.time() - t_loop) / done
        left = (TOTAL_STEPS - step) * per_step / 3600
        print(f"  débit {per_step:.1f} s/pas : reste ≈ {left:.1f} h de GPU, "
              f"≈ {math.ceil(left / (STOP_TRAIN_H - 0.6))} session(s) en comptant celle-ci", flush=True)
    if step % EVAL_EVERY == 0 or step == TOTAL_STEPS:
        validate()
    if step >= end_step:
        break
    if (time.time() - T0) / 3600 >= STOP_TRAIN_H:
        print("budget de la session atteint : arrêt propre", flush=True)
        break
    if (time.time() - last_ckpt) / 60 >= CKPT_EVERY_MIN:
        save_checkpoint()
        last_ckpt = time.time()

finished = step >= TOTAL_STEPS
if not BEST.exists() or WITH_VAL:   # aucune validation encore / WITH_VAL : dernier état
    if ema is not None:
        swap_ema()
    save_model(BEST)
    if ema is not None:
        swap_ema()
if finished:   # garde aussi le modèle du dernier pas (poids EMA), pas seulement le meilleur de la val rapide
    if ema is not None:
        swap_ema()
    save_model(WORK / "model_final")
    if ema is not None:
        swap_ema()
    print(f"  modèle du dernier pas ({step}) -> {WORK / 'model_final'}", flush=True)
report = {"session": SESSION, "start_step": start_step, "end_step": step, "finished": finished,
          "hours": round((time.time() - T0) / 3600, 2), "best": best, "history": history,
          "train_hours": {s: round(float(g.duration.sum() / 3600), 1) for s, g in train_df.groupby("source")}}

if finished:
    # évaluation finale du meilleur modèle sur les pools complets (≈ 5 900 phrases)
    del model, optimizer, batch, loss, trainable   # l'optimiseur tient encore les poids : sans ça, OOM sur 8 Go
    ema = None
    torch.cuda.empty_cache()
    model = AutoModelForCTC.from_pretrained(str(BEST)).to(device).eval()
    report["final"] = evaluate(pools)
    print("évaluation finale :", json.dumps(report["final"], ensure_ascii=False), flush=True)
    shutil.rmtree(CKPT, ignore_errors=True)       # plan terminé : l'état AdamW (≈ 5 Go) ne sert plus
else:
    save_checkpoint()
    print(f"session {SESSION} terminée au pas {step}/{TOTAL_STEPS} : pousser la session {SESSION + 1}", flush=True)
(WORK / "train_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
sync()
print("sortie :", sorted(p.name for p in WORK.iterdir()), flush=True)
