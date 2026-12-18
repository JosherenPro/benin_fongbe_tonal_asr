import os, glob
os.environ.update({'FONGBE_TRAIN_H': '8', 'FONGBE_LR': '1e-4', 'FONGBE_WARMUP': '300', 'FONGBE_INIT': glob.glob('/kaggle/input/**/model/state.pt', recursive=True)[0]})
#!/usr/bin/env python
"""Fine-tuning CTC de whettenr/asr-fon-with-diacritics (SpeechBrain, conformer 100 M, Apache-2.0)
sur les fichiers de la compétition uniquement (reliable + religious + uncertain filtré unc_keep.csv).

Même découpage train / validations que kaggle/fongbe_train.py. Plan de LR au TEMPS (cosinus sur
TRAIN_H heures) : la vitesse du GPU n'a pas besoin d'être connue. Écrit /kaggle/working/model/
(state.pt + hyperparams + tokenizer) ; le meilleur point selon la val reliable (greedy).

Local (smoke) : FONGBE_META=. FONGBE_DATA=data FONGBE_DOWNLOAD=0 FONGBE_SMOKE=1 FONGBE_WORK=/tmp/sbw \
  FONGBE_BASE=out/whettenr python kaggle/sb_fon_train.py
"""
import io
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

T0 = time.time()
ON_KAGGLE = Path("/kaggle/input").exists()
if ON_KAGGLE:   # --no-deps : le résolveur pip s'enlise avec torch de l'image
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "speechbrain==1.1.2",
                    "hyperpyyaml==1.2.3", "ruamel.yaml==0.18.16", "ruamel.yaml.clib==0.2.14", "sentencepiece", "rapidfuzz==3.14.5"], check=True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sentencepiece as spm  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def env(name, default, cast=str):
    v = os.environ.get(name)
    return default if v in (None, "") else cast(v)


SMOKE = env("FONGBE_SMOKE", "0") == "1"
WORK = Path(env("FONGBE_WORK", "/kaggle/working" if ON_KAGGLE else "outputs"))
DATA = Path(env("FONGBE_DATA", "/kaggle/temp/fongbe" if Path("/kaggle/temp").exists() else "/tmp/fongbe"))
DOWNLOAD = env("FONGBE_DOWNLOAD", "1") == "1"
TRAIN_H = env("FONGBE_TRAIN_H", 4.0, float)          # durée du plan de LR (heures d'entraînement)
LR = env("FONGBE_LR", 1.5e-4, float)
WARMUP = env("FONGBE_WARMUP", 400, int)
BATCH_SEC = env("FONGBE_BATCH_SEC", 160.0, float)     # secondes d'audio (rembourrées) par lot
EVAL_EVERY_MIN = env("FONGBE_EVAL_MIN", 25, float)
CUT_UNC = env("FONGBE_CUT_UNC", 0.7, float)           # fraction du temps après laquelle uncertain est retiré
SPEED = (0.9, 1.1)
MAX_SECONDS = 15.0
SPLIT_SEED = 42
UNC_VAL_SPEAKERS = ["UNC_S010", "UNC_S015", "UNC_S028", "UNC_S058", "UNC_S059", "UNC_S063", "UNC_S069", "UNC_S072"]
AUDIO_BASE = env("FONGBE_AUDIO_BASE",
                 "https://huggingface.co/datasets/JaimeMaLangue/JML-Hackathon-fon-asr-data/resolve/main")
ARCHIVES = {
    "reliable": [f"audio_train_reliable_{i:03d}.tar" for i in range(6)],
    "religious": [f"audio_train_religious_{i:03d}.tar" for i in range(3)],
    "uncertain": [f"audio_train_uncertain_{i:03d}.tar" for i in range(11)],
}
if SMOKE:
    TRAIN_H, EVAL_EVERY_MIN, BATCH_SEC, WARMUP = 0.03, 0.4, 40.0, 5
WORK.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)
BEST = WORK / "model"
print(f"work {WORK} | data {DATA} | smoke {SMOKE} | cuda {torch.cuda.is_available()}", flush=True)


# ------------------------------------------------------------------ fichiers officiels
def find_meta() -> Path:
    if os.environ.get("FONGBE_META"):
        return Path(os.environ["FONGBE_META"]).resolve()
    hits = sorted(Path("/kaggle/input").glob("**/Train_reliable.csv"))
    if not hits:
        raise FileNotFoundError("dataset `fongbe-meta` introuvable")
    return hits[0].parent


META = find_meta()
sys.path.insert(0, str(META))
from normalize import tonal_target  # noqa: E402
from score import measure  # noqa: E402

# ------------------------------------------------------------------ modèle de base (HF, Apache-2.0)
BASE = os.environ.get("FONGBE_BASE")
if not BASE:
    from huggingface_hub import snapshot_download
    BASE = snapshot_download("whettenr/asr-fon-with-diacritics", local_dir="/kaggle/temp/whettenr")
from speechbrain.inference.ASR import EncoderASR  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
asr = EncoderASR.from_hparams(source=BASE, savedir=str(WORK / "sb_cache"), run_opts={"device": dev})
net = asr.mods.encoder          # fbank -> norm -> CNN -> conformer -> FFN -> CTC lin -> log_softmax
for p_ in net.parameters():     # Pretrained fige tout (inférence) : on réactive les gradients
    p_.requires_grad_(True)
INIT = os.environ.get("FONGBE_INIT")   # reprise : poids déjà fine-tunés (state.pt d'un run précédent)
if INIT:
    net.load_state_dict(torch.load(INIT, map_location=dev))
    print("reprise depuis", INIT, flush=True)
sp = spm.SentencePieceProcessor()
sp.load(str(Path(BASE) / "tokenizer.ckpt"))
print(f"modèle : {sum(p.numel() for p in net.parameters()) / 1e6:.0f} M paramètres", flush=True)


def label_text(t: str) -> str:
    """cible : tonal_target (NFD) -> NFC, la forme que connaît le tokenizer du modèle."""
    return unicodedata.normalize("NFC", tonal_target(t))


# ------------------------------------------------------------------ découpage (identique à fongbe_train.py)
df = pd.concat([pd.read_csv(META / f"Train_{k}.csv").assign(source=k)
                for k in ("reliable", "religious", "uncertain")], ignore_index=True)
df["target"] = df.transcription.fillna("").map(tonal_target)
ok = df.duration.between(0.5, MAX_SECONDS) & (df.target.str.len() > 0) & (df.target.str.len() <= 25 * df.duration)
val_rel = (df.source == "reliable") & (df.recommended_validation == 1)
val_rlg = (df.source == "religious") & df.book.isin(["JDG"])
val_unc = (df.source == "uncertain") & df.speaker_id.isin(UNC_VAL_SPEAKERS)
pool = (val_rel | val_rlg | val_unc) & ok
train_mask = ok & ~(val_rel | val_rlg | val_unc) & ~df.target.isin(set(df.target[pool]))


def hf_token() -> str:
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
            raise RuntimeError("secret HF_TOKEN illisible : le cocher dans Add-ons > Secrets")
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
        except Exception as error:
            print(f"  {archive}: échec essai {attempt}/3 ({error!r})", flush=True)
            time.sleep(15)
    raise RuntimeError(f"téléchargement impossible : {archive}")


if DOWNLOAD:
    archives = [g[0] for g in ARCHIVES.values()] if SMOKE else sum(ARCHIVES.values(), [])
    hf_token()
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(convert_archive, archives))
    print(f"audio prêt en {(time.time() - T0) / 60:.1f} min", flush=True)


def audio_file(rel: str) -> str:
    p = DATA / rel
    flac = p.with_suffix(".flac")
    return str(flac) if flac.exists() else str(p) if p.exists() else ""


df["wav"] = df.audio_path.map(audio_file)
have = df.wav != ""
train_df = df[train_mask & have]
unc_keep = next(iter(sorted(Path("/kaggle/input").glob("**/unc_keep.csv"))), None) if ON_KAGGLE else META / "unc_keep.csv"
if unc_keep is not None and Path(unc_keep).exists():
    keep = set(pd.read_csv(unc_keep, usecols=["id"]).id)
    unc = train_df.source == "uncertain"
    train_df = train_df[~unc | train_df.id.isin(keep)]
if SMOKE and train_df.empty:
    train_df = df[val_rel & ok & have]
train_df = train_df.reset_index(drop=True)
# cibles trop longues pour le débit de sortie (40 ms/trame) : écartées
train_df["lab"] = train_df.target.map(lambda t: sp.encode(label_text(t)))
train_df = train_df[train_df.lab.map(len) <= 0.95 * train_df.duration * 25].reset_index(drop=True)
nunk = np.mean([0 in l for l in train_df.lab])
print(f"train {len(train_df):,} phrases {train_df.duration.sum() / 3600:.1f} h | phrases avec <unk> : {nunk:.3%}", flush=True)
for s, g in train_df.groupby("source"):
    print(f"  {s:10s} {len(g):7,d} {g.duration.sum() / 3600:6.1f} h", flush=True)

fast_val = df[val_rel & ok & have].drop_duplicates("target").sample(frac=1.0, random_state=SPLIT_SEED).head(60 if SMOKE else 400)
fast_val = fast_val.reset_index(drop=True)


# ------------------------------------------------------------------ lots
def load_audio(path):
    a, sr = sf.read(path, dtype="float32", always_2d=False)
    assert sr == 16000, path
    return a.mean(axis=1) if a.ndim > 1 else a


class DS(torch.utils.data.Dataset):
    def __init__(self, frame, train):
        self.p, self.l, self.train = frame.wav.tolist(), (frame.lab.tolist() if "lab" in frame else None), train

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        a = load_audio(self.p[i])
        if self.train:
            f = random.uniform(*SPEED)
            n = max(1, int(round(len(a) / f)))
            a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)
        return a, (self.l[i] if self.l is not None else None), i


def collate(items):
    n = max(len(a) for a, _, _ in items)
    wav = torch.zeros(len(items), n)
    for k, (a, _, _) in enumerate(items):
        wav[k, :len(a)] = torch.from_numpy(a)
    rel = torch.tensor([len(a) / n for a, _, _ in items])
    labs = [l for _, l, _ in items]
    return wav, rel, labs, [i for _, _, i in items]


def batches(frame, shuffle=True):
    """lots par durée rembourrée <= BATCH_SEC (tri par blocs de 1500 phrases)."""
    idx = list(range(len(frame)))
    if shuffle:
        random.shuffle(idx)
    dur = frame.duration.values * (1.1 if shuffle else 1.0)
    out = []
    for s in range(0, len(idx), 1500):
        chunk = sorted(idx[s:s + 1500], key=lambda i: dur[i])
        cur, mx = [], 0.0
        for i in chunk:
            if cur and max(mx, dur[i]) * (len(cur) + 1) > BATCH_SEC:
                out.append(cur)
                cur, mx = [], 0.0
            cur.append(i)
            mx = max(mx, dur[i])
        if cur:
            out.append(cur)
    if shuffle:
        random.shuffle(out)
    return out


def loader(frame, shuffle, train):
    return torch.utils.data.DataLoader(DS(frame, train), batch_sampler=batches(frame, shuffle), collate_fn=collate,
                                       num_workers=0 if SMOKE else 4, prefetch_factor=None if SMOKE else 4)


def greedy_text(logp, lens):
    ids = logp.argmax(-1).cpu().numpy()
    out = []
    for row, L in zip(ids, lens):
        row = row[:L]
        keep = [int(t) for k, t in enumerate(row) if t != 0 and (k == 0 or t != row[k - 1])]
        out.append(sp.decode(keep))
    return out


@torch.no_grad()
def evaluate(frame):
    net.eval()
    hyps = [""] * len(frame)
    for wav, rel, _, idx in loader(frame, False, False):
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            lp = net(wav.to(dev), rel.to(dev))
        lens = torch.round(rel * lp.shape[1]).int().tolist()
        for i, h in zip(idx, greedy_text(lp.float(), lens)):
            hyps[i] = h
    net.train()
    return measure(list(zip(frame.transcription.fillna(""), hyps)))["score"]


# ------------------------------------------------------------------ entraînement
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
scaler = torch.amp.GradScaler(enabled=dev == "cuda")
budget = TRAIN_H * 3600
t_train = time.time()
net.train()
step, best, last_eval, epoch = 0, 9.0, time.time(), 0
done = False
print(f"entraînement : plan de LR sur {TRAIN_H} h, pic {LR}", flush=True)
while not done:
    epoch += 1
    frame = train_df if (time.time() - t_train) < CUT_UNC * budget else train_df[train_df.source != "uncertain"].reset_index(drop=True)
    for wav, rel, labs, _ in loader(frame, True, True):
        el = time.time() - t_train
        if el > budget:
            done = True
            break
        lr = LR * min(1.0, (step + 1) / WARMUP) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * el / budget)))
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            lp = net(wav.to(dev), rel.to(dev))
        T = lp.shape[1]
        in_len = torch.clamp(torch.round(rel * T).long(), 1, T)
        tgt = torch.cat([torch.tensor(l) for l in labs])
        tgt_len = torch.tensor([len(l) for l in labs])
        loss = F.ctc_loss(lp.float().transpose(0, 1), tgt, in_len.cpu(), tgt_len, blank=0, reduction="sum",
                          zero_infinity=True) / len(labs)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        if step % 50 == 0:
            print(f"pas {step} ep {epoch} {el / 60:.0f} min lr {lr:.2e} loss {loss.item():.1f}", flush=True)
        if time.time() - last_eval > EVAL_EVERY_MIN * 60 or SMOKE and step % 6 == 0:
            s = evaluate(fast_val)
            last_eval = time.time()
            print(f"VAL pas {step} score reliable {s:.4f} (meilleur {min(best, s):.4f})", flush=True)
            if s < best:
                best = s
                BEST.mkdir(exist_ok=True)
                torch.save(net.state_dict(), BEST / "state.pt")
    if SMOKE and step >= 12:
        break
s = evaluate(fast_val)
print(f"VAL final pas {step} score reliable {s:.4f}", flush=True)
if s < best or not (BEST / "state.pt").exists():
    BEST.mkdir(exist_ok=True)
    torch.save(net.state_dict(), BEST / "state.pt")
    best = s
for f in ("hyperparams.yaml", "tokenizer.ckpt", "normalize.ckpt"):
    shutil.copy(Path(BASE) / f, BEST / f)
print(f"terminé : meilleur {best:.4f}, {(time.time() - T0) / 3600:.2f} h", flush=True)
