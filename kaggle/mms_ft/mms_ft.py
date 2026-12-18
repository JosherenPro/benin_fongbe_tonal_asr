"""Fine-tune MMS-1b-all (adaptateurs + tete CTC, vocabulaire NFD tonal) puis valide et transcrit le test."""
import json, math, os, random, shutil, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rapidfuzz==3.14.5", "soundfile"], check=True)
import numpy as np, pandas as pd, soundfile as sf, torch
from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2ForCTC, Wav2Vec2FeatureExtractor

DATA, OUT = Path("/tmp/fongbe"), Path("/kaggle/working")
DATA.mkdir(parents=True, exist_ok=True)
TRAIN_ARCHIVES = [f"audio_train_reliable_00{i}.tar" for i in range(3)]   # 000 = validation du starter
TEST_ARCHIVES = ["audio_test_000.tar", "audio_test_001.tar"]
MAX_STEPS, BS, ACCUM, LR, WARMUP, MAX_SEC, BUDGET_H, SEED = 2000, 8, 2, 1e-3, 200, 15.0, 4.5, 2026
T0 = time.time()
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

META = next(Path("/kaggle/input").glob("**/Train_reliable.csv")).parent
for f in ["Train_reliable.csv", "Test.csv", "SampleSubmission.csv", "normalize.py", "syllabify.py", "score.py"]:
    shutil.copyfile(META / f, DATA / f)
sys.path.insert(0, str(DATA))
from normalize import tonal_target
from syllabify import syllabify

def fetch(arc):
    with urllib.request.urlopen(f"https://storage.googleapis.com/fongbe/{arc}") as s, open(DATA / arc, "wb") as d:
        shutil.copyfileobj(s, d, 1 << 20)
    with tarfile.open(DATA / arc) as t:
        t.extractall(DATA, filter="data")
    (DATA / arc).unlink(); print("ok", arc, flush=True)
for a in TRAIN_ARCHIVES: fetch(a)

df = pd.read_csv(DATA / "Train_reliable.csv")
df["wav"] = df.audio_path.map(lambda p: str(DATA / p))
df["target"] = df.transcription.map(tonal_target).str.strip()
av = df[df.wav.map(lambda p: Path(p).exists()) & (df.target != "")]
train = av[(av.recommended_validation == 0) & (av.duration <= MAX_SEC)]
valid = av[av.recommended_validation == 1]
valid = valid.sample(min(300, len(valid)), random_state=SEED).copy()   # identique au starter et au zero-shot
print(f"train {len(train)} phrases {train.duration.sum()/3600:.1f} h | valid {len(valid)}", flush=True)

chars = sorted(set("".join(train.target)) - {" "})
vocab = {c: i for i, c in enumerate(chars)}
vocab["|"] = len(vocab); vocab["[UNK]"] = len(vocab); vocab["[PAD]"] = len(vocab)
(OUT / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
tok = Wav2Vec2CTCTokenizer(str(OUT / "vocab.json"), unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|")
fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True, return_attention_mask=True)

model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all", vocab_size=len(vocab), pad_token_id=tok.pad_token_id,
        ctc_loss_reduction="mean", ctc_zero_infinity=True, layerdrop=0.0, ignore_mismatched_sizes=True)
model.init_adapter_layers()
model.freeze_feature_encoder()
for n, p in model.named_parameters():
    p.requires_grad = "adapter_layer" in n or "lm_head" in n
tr = [p for p in model.parameters() if p.requires_grad]
print("parametres entraines:", sum(p.numel() for p in tr) / 1e6, "M", flush=True)
model.gradient_checkpointing_enable(); model.cuda()

def load(p):
    a, _ = sf.read(p, dtype="float32")
    return a if a.ndim == 1 else a.mean(1)

def collate(rows):
    feats = fe([load(r.wav) for r in rows], sampling_rate=16000, padding=True, return_tensors="pt")
    b = {"input_values": feats.input_values, "attention_mask": feats.attention_mask}
    if hasattr(rows[0], "target"):
        ids = [tok(r.target.replace(" ", "|")).input_ids for r in rows]
        m = max(map(len, ids))
        b["labels"] = torch.tensor([i + [-100] * (m - len(i)) for i in ids])
    return b

def batches(d, bs, shuffle):
    idx = np.argsort(d.duration.values); bl = [idx[i:i + bs] for i in range(0, len(idx), bs)]
    if shuffle: random.shuffle(bl)
    return bl

@torch.no_grad()
def transcribe(d):
    model.eval(); out = [""] * len(d); rows = list(d.itertuples())
    for ix in batches(d, 8, False):
        b = collate([rows[i] for i in ix])
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(input_values=b["input_values"].cuda(), attention_mask=b["attention_mask"].cuda()).logits
        for i, t in zip(ix, tok.batch_decode(lg.argmax(-1).cpu())): out[i] = t
    return out

opt = torch.optim.AdamW(tr, lr=LR, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / WARMUP, max(0.0, (MAX_STEPS - s) / (MAX_STEPS - WARMUP))))
scaler = torch.amp.GradScaler()
rows_tr = list(train.itertuples()); step = micro = 0; loss_acc = 0.0; done = False
model.train()
while not done:
    for ix in batches(train, BS, True):
        b = {k: v.cuda() for k, v in collate([rows_tr[i] for i in ix]).items()}
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(**b).loss / ACCUM
        scaler.scale(loss).backward(); loss_acc += loss.item(); micro += 1
        if micro % ACCUM: continue
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(tr, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step(); step += 1
        if step % 50 == 0:
            print(f"step {step} loss {loss_acc/50:.3f} {(time.time()-T0)/60:.0f} min", flush=True); loss_acc = 0.0
        if step >= MAX_STEPS or (time.time() - T0) / 3600 > BUDGET_H: done = True; break

torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, OUT / "trainable.pt")
valid["prediction"] = transcribe(valid)
valid[["id", "transcription"]].to_csv(OUT / "valid_reference.csv", index=False)
valid[["id", "prediction"]].rename(columns={"prediction": "transcription"}).to_csv(OUT / "valid_prediction.csv", index=False)
print(subprocess.run([sys.executable, str(DATA / "score.py"), "--reference", str(OUT / "valid_reference.csv"),
                      "--submission", str(OUT / "valid_prediction.csv")], capture_output=True, text=True).stdout, flush=True)
for _, r in valid.head(5).iterrows(): print("REF:", r.transcription, "\nHYP:", r.prediction, "\n")

for a in TEST_ARCHIVES: fetch(a)
test = pd.read_csv(DATA / "Test.csv"); test["wav"] = test.audio_path.map(lambda p: str(DATA / p))
test["duration"] = test.wav.map(lambda p: sf.info(p).duration)
test["transcription"] = transcribe(test)
test[["id", "transcription"]].to_csv(OUT / "test_plain_transcriptions.csv", index=False)
pd.DataFrame({"ID": test["id"], "Target": test.transcription.fillna("").map(syllabify)}).to_csv(OUT / "submission.csv", index=False)
print("done", (time.time() - T0) / 60, "min")
