"""Zero-shot MMS (facebook/mms-1b-all, adaptateur `fon`) sur la meme validation que le starter."""
import os, shutil, subprocess, sys, tarfile, urllib.request
from pathlib import Path
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rapidfuzz==3.14.5", "soundfile"], check=True)
import numpy as np, pandas as pd, soundfile as sf, torch
from transformers import AutoProcessor, Wav2Vec2ForCTC

DATA, OUT = Path("/tmp/fongbe"), Path("/kaggle/working")
DATA.mkdir(parents=True, exist_ok=True)
META = next(Path("/kaggle/input").glob("**/Train_reliable.csv")).parent
for f in ["Train_reliable.csv", "normalize.py", "syllabify.py", "score.py"]:
    shutil.copyfile(META / f, DATA / f)
sys.path.insert(0, str(DATA))
from normalize import tonal_target

arc = "audio_train_reliable_000.tar"          # meme archive que le starter
with urllib.request.urlopen(f"https://storage.googleapis.com/fongbe/{arc}") as s, open(DATA / arc, "wb") as d:
    shutil.copyfileobj(s, d, 1 << 20)
with tarfile.open(DATA / arc) as t:
    t.extractall(DATA, filter="data")
(DATA / arc).unlink()

df = pd.read_csv(DATA / "Train_reliable.csv")
df["wav"] = df.audio_path.map(lambda p: str(DATA / p))
df["target"] = df.transcription.map(tonal_target).str.strip()
av = df[df.wav.map(lambda p: Path(p).exists()) & (df.target != "")]
valid = av[av.recommended_validation == 1]
valid = valid.sample(min(300, len(valid)), random_state=2026).copy()   # identique au starter
print("validation:", len(valid), "phrases", flush=True)

proc = AutoProcessor.from_pretrained("facebook/mms-1b-all")
model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all", target_lang="fon", ignore_mismatched_sizes=True).cuda().half().eval()
proc.tokenizer.set_target_lang("fon")
print("vocab fon:", " ".join(proc.tokenizer.get_vocab().keys()), flush=True)

preds = []
with torch.no_grad():
    for p in valid.wav:
        a, _ = sf.read(p, dtype="float32")
        x = proc(a, sampling_rate=16000, return_tensors="pt").input_values.cuda().half()
        preds.append(proc.decode(model(x).logits.argmax(-1)[0]))
valid["prediction"] = preds
valid[["id", "transcription"]].to_csv(OUT / "valid_reference.csv", index=False)
valid[["id", "prediction"]].rename(columns={"prediction": "transcription"}).to_csv(OUT / "valid_prediction.csv", index=False)
print(subprocess.run([sys.executable, str(DATA / "score.py"), "--reference", str(OUT / "valid_reference.csv"),
                      "--submission", str(OUT / "valid_prediction.csv")], capture_output=True, text=True).stdout)
for _, r in valid.head(8).iterrows():
    print("REF:", r.transcription, "\nHYP:", r.prediction, "\n")
