#!/usr/bin/env python3
"""Génère les kernels Kaggle de type script (entraînement multi-sessions + soumission).

    python kaggle/build_scripts.py [--sessions 4] [--infer-from 2] [--arch omni]

--arch omni : kaggle/omni_s{k}/ (fongbe-omni-s{k}) et kaggle/omni_sub/ (fongbe-omni-sub) ; --arch mms : mms_s{k}/, mms_sub/.

kaggle/train_s{k}/ : fongbe_train.py avec SESSION = k ; la session k lit la sortie de k-1 (kernel_sources).
kaggle/sub/        : fongbe_infer.py, lit le modèle de la session --infer-from.
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
USER = "josheren"
META_DATASET = f"{USER}/fongbe-meta"
MARK = "SESSION = 1  # remplacé par build_scripts.py"
ARCH_MARK = 'ARCH = "w2vbert"  # remplacé par build_scripts.py --arch'
OMNI_DATASET = f"{USER}/omniasr-ctc-300m-v2-hf"   # privé : out/omni_hf/omniASR-CTC-300M-v2


def metadata(slug, code_file, sources):
    return {"id": f"{USER}/{slug}", "title": slug, "code_file": code_file, "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": [META_DATASET], "competition_sources": [],
            "kernel_sources": sources, "model_sources": []}


def write(folder, name, code, meta):
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(code, encoding="utf-8")
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("écrit :", folder.relative_to(HERE.parent), "->", meta["id"], "| sources", meta["kernel_sources"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--infer-from", type=int, default=2, help="session dont le modèle est soumis")
    ap.add_argument("--arch", choices=["w2vbert", "omni", "mms"], default="w2vbert")
    a = ap.parse_args()
    train = (HERE / "fongbe_train.py").read_text(encoding="utf-8")
    assert train.count(MARK) == 1 and train.count(ARCH_MARK) == 1, "marqueurs introuvables dans fongbe_train.py"
    train = train.replace(ARCH_MARK, f'ARCH = "{a.arch}"  # généré par build_scripts.py')
    # Omni : kernels à part (fongbe-omni-s{k}, omni-sub) et dataset privé du modèle converti
    prefix, extra, sub = {"omni": ("fongbe-omni-s", [OMNI_DATASET], "omni-sub"),
                          "mms": ("fongbe-mms-s", [], "mms-sub")}.get(a.arch, ("fongbe-train-s", [], "sub"))
    for k in range(1, a.sessions + 1):
        code = train.replace(MARK, f"SESSION = {k}  # généré par build_scripts.py")
        sources = [f"{USER}/{prefix}{k - 1}"] if k > 1 else []
        meta = metadata(f"{prefix}{k}", "train.py", sources)
        meta["dataset_sources"] += extra
        if a.arch == "omni":    # Omni 300M sur T4 : plan raccourci (déjà pré-entraîné sur le fon), ≈ 2-3 sessions
            code = "import os\nos.environ.update({'FONGBE_STEPS': '6000', 'FONGBE_SWITCH': '4000'})\n" + code
        write(HERE / f"{prefix.removeprefix('fongbe-').replace('-', '_')}{k}", "train.py", code, meta)
    if a.arch == "omni":        # Omni 1B sur TPU Kaggle (1 cœur, sessions de 9 h) : Adafactor, moitié basse figée
        tpu_env = dict(PJRT_DEVICE="TPU", FONGBE_XLA="1", FONGBE_ADAFACTOR="1", FONGBE_FREEZE="24",
                       FONGBE_STOP_H="8.2", FONGBE_EVAL_EVERY="500")
        head = ("import glob, os, subprocess, sys\n"
                "if subprocess.run([sys.executable, '-c', 'import torch_xla']).returncode:\n"
                "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'torch_xla[tpu]'], check=True)\n"
                f"os.environ.update({tpu_env!r})\n"
                "os.environ['FONGBE_BASE'] = [p for p in glob.glob('/kaggle/input/**/config.json', recursive=True)"
                " if 'omniasr-ctc-1b' in p.lower() or '1B' in p][0][:-12]\n")
        for k in range(1, a.sessions + 1):
            code = train.replace(MARK, f"SESSION = {k}  # généré par build_scripts.py (Omni 1B TPU)")
            meta = metadata(f"fongbe-omni1b-s{k}", "train.py", [f"{USER}/fongbe-omni1b-s{k - 1}"] if k > 1 else [])
            meta.update(enable_gpu=False, enable_tpu=True)
            meta["dataset_sources"] += [f"{USER}/omniasr-ctc-1b-v2-hf"]
            write(HERE / f"omni1b_s{k}", "train.py", head + code, meta)
    if a.arch == "w2vbert":     # 2e passe : repart du modèle fini de la session --infer-from (SpecAugment, LR bas)
        # conseils artifact : uncertain filtré (unc_keep.csv) puis fin sur données propres, vitesse 0.9-1.1, EMA
        ft_env = dict(FONGBE_SPECAUG="0.05", FONGBE_DROPOUT="0.05", FONGBE_LR="2e-5", FONGBE_STEPS="3000",
                      FONGBE_WARMUP="200", FONGBE_SWITCH="2000", FONGBE_EVAL_EVERY="500",
                      FONGBE_UNC_KEEP="unc_keep.csv", FONGBE_SPEED="0.9,1.1", FONGBE_EMA="0.999",
                      FONGBE_CKPT_INPLACE="1", FONGBE_CKPT_MIN="120")   # v5 planté : 2 ckpt + model > 20 Go
        head = (f"import glob, os\nos.environ.update({ft_env!r})\n"
                "os.environ['FONGBE_INIT'] = glob.glob('/kaggle/input/**/model/config.json', recursive=True)[0][:-12]\n")
        code = train.replace(MARK, "SESSION = 1  # généré par build_scripts.py (2e passe)")
        write(HERE / "ft", "train.py", head + code,
              metadata("fongbe-ft", "train.py", [f"{USER}/{prefix}{a.infer_from}"]))
        # run long : repart de fongbe-ft (v7), LR remonté, 7000 pas en ~2 sessions ; s{k} reprend le ckpt de s{k-1}
        long_env = dict(ft_env, FONGBE_LR="4e-5", FONGBE_STEPS="7000", FONGBE_WARMUP="500",
                        FONGBE_SWITCH="4500", FONGBE_EVAL_EVERY="1000")
        for k in (1, 2, 3):
            head = (f"import glob, os\nos.environ.update({long_env!r})\n"
                    "os.environ['FONGBE_INIT'] = glob.glob('/kaggle/input/**/model/config.json', recursive=True)[0][:-12]\n")
            code = train.replace(MARK, f"SESSION = {k}  # généré par build_scripts.py (run long)")
            src = [f"{USER}/fongbe-ft"] if k == 1 else [f"{USER}/fongbe-long-s{k - 1}"]
            write(HERE / f"long_s{k}", "train.py", head + code, metadata(f"fongbe-long-s{k}", "train.py", src))
    infer = (HERE / "fongbe_infer.py").read_text(encoding="utf-8")
    write(HERE / sub.replace("-", "_"), "sub.py", infer,
          metadata(f"fongbe-{sub}", "sub.py", [f"{USER}/{prefix}{a.infer_from}"]))


if __name__ == "__main__":
    main()
