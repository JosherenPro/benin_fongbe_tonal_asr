"""Génère `kaggle/starter/` : le starter notebook officiel, exécutable sur Kaggle.

Le notebook source (`starter_notebook.ipynb`, à la racine) est conservé intact. Deux
adaptations minimales sont appliquées, la recette (modèle, 2 000 pas, une archive) ne
change pas :

1. **Données.** Le dataset Hugging Face de la compétition est privé (401/404 sans
   autorisation). L'audio est donc téléchargé depuis le bucket public
   `https://storage.googleapis.com/fongbe/`, et les CSV + scripts officiels viennent du
   dataset privé `josheren/fongbe-meta` attaché au kernel.
2. **Planning de LR.** `from transformers import get_linear_schedule_with_warmup` importe
   `transformers.optimization`, qui échoue sur l'image Kaggle à cause de `peft`
   (`cannot import name 'HybridCache'`). La même formule linéaire est définie localement.

Usage : `python kaggle/build_starter.py`
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "starter_notebook.ipynb"
DEST = ROOT / "kaggle" / "starter"

DATASET_SOURCES = ["josheren/fongbe-meta"]
KERNEL_ID = "josheren/fongbe-starter"


def source(cell: dict) -> str:
    return "".join(cell["source"])


def set_source(cell: dict, text: str) -> None:
    lines = text.splitlines(keepends=True)
    cell["source"] = lines


def patch(cell: dict, old: str, new: str) -> None:
    text = source(cell)
    if text.count(old) != 1:
        raise SystemExit(f"motif introuvable ou ambigu :\n{old}")
    set_source(cell, text.replace(old, new))


DOWNLOAD_CELL = '''import os, shutil, tarfile, urllib.request
from pathlib import Path

# Audio: public Google Cloud bucket (no login). CSVs and official scripts: the private
# `fongbe-meta` dataset attached to this kernel. Nothing from the competition is public.
BUCKET = "https://storage.googleapis.com/fongbe"
_hits = list(Path("/kaggle/input").glob("**/Train_reliable.csv"))
META = _hits[0].parent if _hits else Path.cwd()   # cwd = local run from the repository

SMALL_FILES = ["Train_reliable.csv", "Train_uncertain.csv", "Train_religious.csv", "Test.csv",
               "SampleSubmission.csv", "conventions.md", "syllabify.py", "normalize.py",
               "score.py", "test_score.py", "measure_frugality.py"]
for f in SMALL_FILES:
    shutil.copyfile(META / f, DATA_DIR / f)

def get(filename):
    dest = DATA_DIR / filename
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print("downloading", filename, flush=True)
    with urllib.request.urlopen(f"{BUCKET}/{filename}") as src, open(dest, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    return dest

def download_and_extract(archive):
    marker = DATA_DIR / (archive + ".done")
    if marker.exists():
        print("already extracted:", archive); return
    path = get(archive)
    with tarfile.open(path) as tar:
        try:
            tar.extractall(DATA_DIR, filter="data")
        except TypeError:                  # Python < 3.12
            tar.extractall(DATA_DIR)
    path.unlink()                          # free the disk: the WAV files are kept
    marker.touch()
    print("ok:", archive, flush=True)

for archive in TRAIN_ARCHIVES + TEST_ARCHIVES:
    download_and_extract(archive)
'''

DOWNLOAD_MARKDOWN = '''## 2. Download and check the data

The audio comes from the public bucket `https://storage.googleapis.com/fongbe/` (no login); the CSV files and the
official scripts are in the private `fongbe-meta` dataset attached to this kernel. The competition data itself stays
private: do not share it. Nothing sensitive is written in this notebook.
'''

IMPORTS_OLD = '''from transformers import (SeamlessM4TFeatureExtractor, Wav2Vec2BertProcessor, Wav2Vec2BertForCTC,
                          get_linear_schedule_with_warmup)'''
IMPORTS_NEW = '''from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertProcessor, Wav2Vec2BertForCTC'''

SCHEDULER_OLD = '''scheduler = get_linear_schedule_with_warmup(optimizer, WARMUP_STEPS, MAX_STEPS)'''
SCHEDULER_NEW = '''# Same formula as transformers.get_linear_schedule_with_warmup, defined here because that
# import pulls in transformers.optimization, which conflicts with peft on the Kaggle image.
def linear_schedule(step):
    if step < WARMUP_STEPS:
        return step / max(1, WARMUP_STEPS)
    return max(0.0, (MAX_STEPS - step) / max(1, MAX_STEPS - WARMUP_STEPS))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, linear_schedule)'''


def main() -> None:
    nb = json.loads(SOURCE.read_text(encoding="utf-8"))
    cells = nb["cells"]

    # 1. Data source: public bucket + attached metadata dataset.
    if "## 2. Download and check the data" not in source(cells[5]):
        raise SystemExit("cellule 5 inattendue")
    set_source(cells[5], DOWNLOAD_MARKDOWN)
    if "hf_hub_download" not in source(cells[6]):
        raise SystemExit("cellule 6 inattendue")
    set_source(cells[6], DOWNLOAD_CELL)

    # 2. LR schedule without transformers.optimization.
    patch(cells[14], IMPORTS_OLD, IMPORTS_NEW)
    patch(cells[15], SCHEDULER_OLD, SCHEDULER_NEW)

    # Cell ids (nbformat 4.5) so the file validates and diffs stay stable.
    for i, cell in enumerate(cells):
        cell.setdefault("id", f"starter-{i:02d}")

    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "starter_notebook.ipynb").write_text(
        json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )

    metadata = {
        "id": KERNEL_ID,
        "title": "fongbe-starter",
        "code_file": "starter_notebook.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": DATASET_SOURCES,
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (DEST / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"écrit {DEST / 'starter_notebook.ipynb'} ({len(cells)} cellules)")
    print(f"écrit {DEST / 'kernel-metadata.json'} ({KERNEL_ID})")


if __name__ == "__main__":
    main()
