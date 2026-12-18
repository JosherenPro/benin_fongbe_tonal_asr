#!/usr/bin/env python
"""Exporte un modèle CTC HF (Omni : audio brut, ou w2v-BERT 2.0 : filterbanks) en ONNX int8, pour l'inférence frugale.

    python kaggle/export_onnx.py --model out/omni_s2/model --out my_system/model
    python kaggle/export_onnx.py --selftest

`--out` reçoit model.int8.onnx et les fichiers du tokenizer ; fongbe_infer.py --model <out> l'utilise
alors via onnxruntime (1 thread, sans torch ni transformers : ~0,5 Go de RAM au lieu de 4,7).
Pour w2v-BERT (entrée input_features : 80 bancs mel empilés par 2 -> 160), --out reçoit aussi fbank.npz
(bancs mel et fenêtre du SeamlessM4TFeatureExtractor) : fongbe_infer calcule les filterbanks en numpy.
"""
import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoFeatureExtractor, AutoModelForCTC


def conv_to_keep(graph_model, max_params=100_000):
    """Conv gardées en fp32 (ConvInteger dégrade et est lent) : les petites seulement, le budget de 1000 Mo
    étant serré à deux modèles + LM. Omni : 1re conv sur l'audio brut (5k) ; w2v-BERT : depthwise (32k)."""
    dims = {t.name: list(t.dims) for t in graph_model.graph.initializer}
    return [n.name for n in graph_model.graph.node if n.op_type == "Conv"
            and int(np.prod(dims.get(n.input[1], [10 ** 9]))) < max_params]


if sys.argv[1:] == ["--selftest"]:   # python kaggle/export_onnx.py --selftest
    from onnx import TensorProto, helper
    w = [helper.make_tensor(f"w{k}", TensorProto.FLOAT, d, np.zeros(np.prod(d))) for k, d in
         enumerate([(512, 1, 10), (512, 512, 3), (1024, 1, 31), (2048, 1024, 1)])]
    nodes = [helper.make_node("Conv", ["x", f"w{k}"], ["y"], name=f"c{k}") for k in range(4)]
    g = helper.make_graph(nodes + [helper.make_node("MatMul", ["x", "w0"], ["z"], name="m")], "t", [], [], w)
    assert conv_to_keep(helper.make_model(g)) == ["c0", "c2"]
    sys.exit(print("conv_to_keep : ok"))
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--fp32-conv", type=int, default=100_000,
                help="Conv de moins de N paramètres gardées en fp32 ; 1000000 = tout l'encodeur audio d'Omni (+13 Mo), 0 = tout int8")
a = ap.parse_args()
src, out = Path(a.model), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():
    if f.is_file() and f.suffix not in (".safetensors", ".bin", ".pt"):
        shutil.copy(f, out / f.name)

model = AutoModelForCTC.from_pretrained(src, attn_implementation="eager").eval()
key = model.main_input_name   # input_values (Omni) / input_features (w2v-BERT)
assert key in ("input_values", "input_features"), key
if key == "input_features":
    fe = AutoFeatureExtractor.from_pretrained(src)
    np.savez(out / "fbank.npz", mel_filters=fe.mel_filters, window=fe.window)
    dummy, check = torch.randn(1, 200, 160), np.random.default_rng(0).standard_normal((1, 300, 160))
else:
    dummy, check = torch.randn(1, 16000 * 4), np.random.default_rng(0).standard_normal((1, 16000 * 6))
with tempfile.TemporaryDirectory() as tmp:
    fp32 = f"{tmp}/model.onnx"   # > 2 Go pour w2v-BERT : poids en données externes dans tmp
    torch.onnx.export(model, (dummy,), fp32, input_names=[key], output_names=["logits"],
                      dynamic_axes={key: {0: "b", 1: "t"}, "logits": {0: "b", 1: "f"}},
                      opset_version=17, dynamo=False)
    quantize_dynamic(fp32, out / "model.int8.onnx", weight_type=QuantType.QInt8,
                     nodes_to_exclude=conv_to_keep(onnx.load(fp32, load_external_data=False), a.fp32_conv))

# contrôle : accord greedy trame à trame entre torch fp32 et onnx int8 sur une entrée aléatoire (~6 s)
x = check.astype(np.float32)
with torch.no_grad():
    ref = model(torch.from_numpy(x)).logits[0].numpy().argmax(-1)
got = ort.InferenceSession(str(out / "model.int8.onnx"), providers=["CPUExecutionProvider"]).run(
    None, {key: x})[0][0].argmax(-1)
print(f"{out / 'model.int8.onnx'} : {(out / 'model.int8.onnx').stat().st_size / 1e6:.0f} Mo, "
      f"accord argmax torch/onnx {np.mean(ref == got):.1%}")
