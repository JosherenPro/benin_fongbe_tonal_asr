"""Test de faisabilité TPU : w2v-BERT 2.0 + CTC, quelques pas sur données aléatoires à formes fixes, bf16.

Mesure le temps par pas (lot 4, 5/10/15 s) après compilation, à comparer aux ~5 s/pas (accum 8) du T4.
"""
import os, subprocess, sys, time
if subprocess.run([sys.executable, "-c", "import torch_xla"]).returncode:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch_xla[tpu]"], check=True)
import torch
import torch_xla.core.xla_model as xm
from transformers import Wav2Vec2BertForCTC

dev = xm.xla_device()
model = Wav2Vec2BertForCTC.from_pretrained("facebook/w2v-bert-2.0", vocab_size=37, pad_token_id=36,
                                           ctc_loss_reduction="mean", ctc_zero_infinity=True, add_adapter=True,
                                           layerdrop=0.0, mask_time_prob=0.0, ignore_mismatched_sizes=True)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model = model.to(dev).train()
opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
B = 4
for sec in (5, 10, 15):
    T = sec * 50                                      # 50 trames de 160 dims par seconde (20 ms)
    x = torch.randn(B, T, 160, device=dev)
    mask = torch.ones(B, T, dtype=torch.long, device=dev)
    labels = torch.randint(0, 35, (B, sec * 12), device=dev)   # ~12 caractères/s
    times = []
    for i in range(6):
        t0 = time.time()
        with torch.autocast("xla", dtype=torch.bfloat16):
            loss = model(input_features=x, attention_mask=mask, labels=labels).loss
        loss.backward()
        opt.step(); opt.zero_grad()
        xm.mark_step(); xm.wait_device_ops()
        times.append(time.time() - t0)
        print(f"{sec:2d} s  pas {i}  {times[-1]:6.2f} s  loss {loss.item():.3f}", flush=True)
    print(f"==> {sec} s : {min(times[2:]):.2f} s par micro-lot après compilation", flush=True)
import torch_xla.debug.metrics as met
print([l for l in met.short_metrics_report().splitlines() if "aten::" in l or "Compile" in l][:20])
