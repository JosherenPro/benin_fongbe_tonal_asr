#!/usr/bin/env python
"""Test externe sur le « Fongbe speech dataset » de Zenodo (Laleye 2022, CC-BY 4.0, 5,1 h, 3 179 phrases).

    python eval_zenodo.py --model out/starter/model --infer out/starter/infer.py [--limit 200]

Ce dataset sert UNIQUEMENT de test, jamais à l'entraînement. Seules 22 % de ses transcriptions
portent des tons, d'où deux mesures :
  - toutes les phrases : erreur syllabique SANS les tons (segmental_SER_without_tones de score.py) ;
  - phrases avec tons : score officiel complet (TSER + TER conditionnel).
Le temps d'inférence donne aussi un RTF (infer.py tourne sur un seul cœur).
"""
import argparse
import csv
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize import strip_tones, tonal_target  # noqa: E402
from score import id_and_text, measure, read_csv  # noqa: E402

DEFAULT_DATA = Path.home() / "Documents/internship_afriklang/fongbe_dataset/Fongbe_Speech_Dataset/fongbe_speech_audio_files"


def has_tones(text: str) -> bool:
    target = tonal_target(text)
    return strip_tones(target) != target


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="dossier du modèle (config.json, processor)")
    ap.add_argument("--infer", required=True, help="infer.py à utiliser (--csv --root --output --model)")
    ap.add_argument("--infer-args", default="", help='options en plus pour infer.py, ex. "--quantize"')
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA, help="dossier contenant wav/ et lab/")
    ap.add_argument("--limit", type=int, default=0, help="sous-échantillon aléatoire (0 = tout)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=Path("out/zenodo"))
    a = ap.parse_args()

    rows = []
    for lab in sorted((a.data / "lab").glob("*.txt")):
        wav = a.data / "wav" / (lab.stem + ".wav")
        text = lab.read_text(encoding="utf-8").strip()
        if not wav.exists() or not tonal_target(text):
            continue
        info = sf.info(str(wav))
        if info.samplerate != 16000:
            raise ValueError(f"{wav}: {info.samplerate} Hz au lieu de 16 000 Hz")
        rows.append({"id": lab.stem, "audio_path": f"wav/{wav.name}", "transcription": text,
                     "duration": info.duration})
    if a.limit:
        rows = random.Random(a.seed).sample(rows, min(a.limit, len(rows)))
    a.out.mkdir(parents=True, exist_ok=True)

    test_csv, hyp_csv = a.out / "zenodo_test.csv", a.out / "zenodo_prediction.csv"
    with open(test_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "audio_path"])
        w.writerows([r["id"], r["audio_path"]] for r in rows)
    with open(a.out / "zenodo_reference.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "transcription"])
        w.writerows([r["id"], r["transcription"]] for r in rows)

    audio_s = sum(r["duration"] for r in rows)
    print(f"{len(rows)} phrases, {audio_s / 3600:.2f} h d'audio — inférence en cours…", flush=True)
    started = time.time()
    subprocess.run([sys.executable, a.infer, "--csv", str(test_csv), "--root", str(a.data),
                    "--output", str(hyp_csv), "--model", a.model, *a.infer_args.split()], check=True)
    elapsed = time.time() - started

    hyp = dict(id_and_text(r) for r in read_csv(hyp_csv))
    pairs = [(r["transcription"], hyp.get(r["id"], "")) for r in rows]
    toned = [p for r, p in zip(rows, pairs) if has_tones(r["transcription"])]
    every, tonal = measure(pairs), measure(toned)
    report = {
        "model": a.model, "utterances": len(rows), "audio_hours": round(audio_s / 3600, 3),
        "rtf": round(elapsed / audio_s, 3),
        "all_SER_without_tones": round(every["segmental_SER_without_tones"], 4),
        "toned_utterances": len(toned),
        "toned_score": round(tonal["score"], 4), "toned_TSER": round(tonal["TSER"], 4),
        "toned_TER_conditional": round(tonal["TER_conditional"], 4),
        "toned_SER_without_tones": round(tonal["segmental_SER_without_tones"], 4),
    }
    (a.out / "zenodo_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"toutes ({len(rows)}) : erreur syllabique sans tons {report['all_SER_without_tones']:.4f}")
    print(f"avec tons ({len(toned)}) : score {report['toned_score']:.4f}  TSER {report['toned_TSER']:.4f}  "
          f"TER cond. {report['toned_TER_conditional']:.4f}")
    print(f"RTF {report['rtf']:.3f} (inclut le chargement du modèle) — rapport : {a.out / 'zenodo_report.json'}")


if __name__ == "__main__":
    main()
