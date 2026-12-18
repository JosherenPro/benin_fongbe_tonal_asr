# LM neuronal caractères (LSTM 2x768) sur le corpus build_lm (sans les textes de val) -> out/nlm/nlm.pt
# Usage : cd out/nlm && python ../../kaggle/nlm/train_nlm.py 6   (6 époques ; ~75 min sur RTX 2070)
import sys, unicodedata, random, torch, torch.nn as nn, time, os
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [R + "/kaggle", R]
from pathlib import Path
import build_lm
FULL = os.environ.get("NLM_FULL") == "1"  # variante avec les textes de val (pire en public : non utilisée)
norm = lambda s: unicodedata.normalize("NFD", s.lower()).strip()
txt = [norm(t) for t in build_lm.corpus(Path(R), with_val=FULL)]
chars = sorted({c for t in txt for c in t}); stoi = {c: i + 2 for i, c in enumerate(chars)}  # 0 pad, 1 bos/eos
class LM(nn.Module):
    def __init__(s, V):
        super().__init__(); s.e = nn.Embedding(V, 128); s.r = nn.LSTM(128, 768, 2, batch_first=True, dropout=0.2); s.o = nn.Linear(768, V)
    def forward(s, x): return s.o(s.r(s.e(x))[0])
if __name__ == "__main__":
    random.seed(0); random.shuffle(txt); dev, tr = txt[:2000], txt[2000:]
    V = len(chars) + 2; m = LM(V).cuda(); opt = torch.optim.AdamW(m.parameters(), 2e-3)
    def batch(ts):
        s = [torch.tensor([1] + [stoi.get(c, 1) for c in t] + [1]) for t in ts]; return nn.utils.rnn.pad_sequence(s, True).cuda()
    lossf = nn.CrossEntropyLoss(ignore_index=0); EP = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=EP * len(tr) // 64)
    t0 = time.time()
    for ep in range(EP):
        random.shuffle(tr); m.train()
        for i in range(0, len(tr) - 63, 64):
            x = batch(tr[i:i + 64])
            with torch.autocast("cuda", torch.float16):
                l = lossf(m(x[:, :-1]).float().reshape(-1, V), x[:, 1:].reshape(-1))
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1); opt.step(); sched.step()
        m.eval(); tot = n = 0
        with torch.no_grad():
            for i in range(0, len(dev), 128):
                x = batch(dev[i:i + 128]); tot += lossf(m(x[:, :-1]).float().reshape(-1, V), x[:, 1:].reshape(-1)).item(); n += 1
        print(f"ep {ep} dev bpc-nats {tot/n:.3f} {time.time()-t0:.0f}s", flush=True)
    torch.save(dict(sd=m.state_dict(), chars=chars), "nlm_full.pt" if FULL else "nlm.pt")
