# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Projet

Compétition Zindi « Frugal Tonal ASR for Fongbe » (ASR du fongbe tonal), clôturée le 13/12/2026. Le dépôt contient les scripts officiels (`score.py`, `normalize.py`, `syllabify.py`, `measure_frugality.py`, `starter_notebook.ipynb`, `conventions.md`), nos pipelines Kaggle dans `kaggle/` et le suivi dans `suivi/`. Pas de build ni de linter.

Dépôt public : **aucune donnée confidentielle de la compétition** (CSV, audio, soumissions, poids de modèles, LM) n'est versionnée ni conservée localement — voir `.gitignore` et `README.md`. Les données et artefacts ont été supprimés après la clôture ; pour reproduire, il faut re-télécharger les fichiers officiels (voir `dl.sh`, `kaggle/prepare_dataset.sh`).

## Commandes

```bash
python test_score.py                      # doit afficher "11/11 tests passed" (stdlib + rapidfuzz)
python syllabify.py                       # auto-test ; `python syllabify.py plain.csv submission.csv` -> colonnes ID,Target
python score.py --reference ref.csv --submission plain.csv   # score local (transcriptions NON syllabifiées)
python measure_frugality.py --weights my_system/ --command "python infer.py --csv {csv} --root {root} --output {output}" --csv Train_reliable.csv --limit 300

# Pipeline principal : kernels script, toutes les données, sessions enchaînées (voir kaggle/README.md)
python kaggle/build_scripts.py             # kaggle/train_s1..s4 + kaggle/sub depuis fongbe_train.py / fongbe_infer.py
kaggle kernels push -p kaggle/train_s1     # puis s2, s3 (chacune reprend l'état exact de la précédente)
kaggle kernels push -p kaggle/sub          # submission.csv (LM) + submission_greedy.csv
# LM KenLM 4-gram (lmplz compilé dans le scratchpad, env conda `kenlm` pour boost) -> lm/, puis prepare_dataset.sh
python kaggle/build_lm.py --lmplz <kenlm>/build/bin
python kaggle/tune_lm.py --model out/starter/model --lm lm --csv data/val_reliable.csv --root data --limit 600
bash kaggle/colab_train.sh start|status|fetch|stop   # même entraînement sur Colab (google-colab-cli), état sur Drive
python kaggle/export_onnx.py --model out/omni_s2/model --out my_system/model   # Omni -> ONNX int8 : fongbe_infer.py l'utilise sans torch (frugal)
python eval_zenodo.py --model out/train_s3/model --infer kaggle/fongbe_infer.py --infer-args="--quantize"  # test externe local

# Anciens notebooks Kaggle (CLI 2.0.0), kernels privés (données confidentielles)
python kaggle/build_notebooks.py           # régénère kaggle/train et kaggle/infer
python kaggle/build_starter.py             # régénère kaggle/starter (starter officiel adapté)
bash kaggle/prepare_dataset.sh             # dataset privé josheren/fongbe-meta (CSV + scripts)
kaggle kernels push -p kaggle/starter      # baseline officielle (~2 h 30 sur T4)
kaggle kernels output josheren/fongbe-starter -p out/starter
kaggle kernels push -p kaggle/train
kaggle kernels status josheren/fongbe-train
kaggle kernels output josheren/fongbe-train -p out/train
kaggle kernels push -p kaggle/infer        # après la fin du train (kernel_sources)
kaggle kernels output josheren/fongbe-infer -p out/infer
```

`kaggle/train/*.ipynb`, `kaggle/infer/*.ipynb`, `kaggle/starter/*.ipynb` et leurs
`kernel-metadata.json` sont **générés** par `kaggle/build_notebooks.py` (train/infer) et
`kaggle/build_starter.py` (starter) : modifier ces scripts, pas les `.ipynb` à la main.
Mode d'emploi détaillé et dépannage : `kaggle/README.md`.

## Architecture

- **Pipeline principal (scripts)** : `kaggle/fongbe_train.py` est la source unique. `build_scripts.py`
  le copie dans `train_s{k}/train.py` avec `SESSION = k` ; ne jamais éditer ces copies. Le plan est
  de 8000 pas sur reliable + religious + uncertain (uncertain retiré après le pas 5000), découpé en
  sessions de 10,6 h. `ckpt/` (poids, AdamW, scaler, RNG) passe d'une session à l'autre via
  `kernel_sources`, et la reprise est exacte au bit près. Trois validations : reliable
  (`recommended_validation=1`, choisit `model/`), religious (JDG) et uncertain (8 locuteurs listés
  dans le script) ; leurs textes sont retirés du train. L'audio est stocké en FLAC sans perte.
  `kaggle/fongbe_infer.py` sert à la fois d'`infer.py` CPU int8 en ligne de commande et de kernel
  `fongbe-sub`. `eval_zenodo.py` est un test externe local sur le dataset Zenodo de Laleye
  (5,1 h ; seules 22 % des phrases ont des tons, donc deux mesures : sans tons sur tout, score
  complet sur les phrases tonales). Il ne doit jamais servir à l'entraînement.
- **Starter officiel** : `kaggle/starter/` reprend `starter_notebook.ipynb` avec deux
  adaptations seulement — audio depuis le bucket public et CSV/scripts depuis
  `josheren/fongbe-meta` (le dataset HF de la compétition est privé), et planning de LR
  linéaire local (`get_linear_schedule_with_warmup` casse avec `peft` sur l'image Kaggle).
  Il sert de baseline de référence (~21 % WER syllabes).
- **Pipeline en deux kernels** : `fongbe-train` (w2v-BERT 2.0 + CTC sur caractères, tons NFD
  comme symboles séparés) écrit `/kaggle/working/model` + `infer.py` (CPU, int8) ;
  `fongbe-infer` lit `model/` via `kernel_sources` (`glob /kaggle/input/**/model/config.json`),
  transcrit le test, applique `syllabify()` et produit `submission.csv`.
- **Données** : l'audio (22 tar, ~40 Go) est téléchargé **en flux** depuis le bucket public
  `https://storage.googleapis.com/fongbe/<archive>` dans `/kaggle/temp` ; les CSV et scripts
  officiels viennent du dataset Kaggle privé `josheren/fongbe-meta` (`kaggle/dataset/`).
  Entraînement par défaut : `Train_reliable` + `Train_religious` (~130 h), validation sur les
  voix `recommended_validation=1` et le livre `JDG` ; `Train_uncertain` en option.
- **Métrique** : WER sur syllabes. Toute soumission (`ID,Target`) doit passer par `syllabify()`. Validation = voix `recommended_validation=1` de `Train_reliable.csv`.

## Règles de la compétition

- Données confidentielles : ne pas les partager ni les envoyer (kernels privés, suppression à la fin).
- Seul le texte biblique de `Train_religious.csv` est autorisé ; annotation manuelle interdite.
- Frugalité (éliminatoire pour les prix, pas pour le classement) : poids ≤ 1000 Mo, RTF ≤ 1 sur un seul cœur CPU, mémoire ≤ 2 Go, hors ligne, sans GPU. Aucune contrainte à l'entraînement. Le starter (≈21 % WER syllabes, 2h32 sur T4) n'est pas frugal : il faudra un `infer.py` CPU quantifié (int8).

## Suivi des expériences (`suivi/`)

- En début de session, lire `suivi/MEMORY.md` (historique des scores, calibrage, pièges) et `suivi/STATE.md`.
- Après chaque run ou soumission : ajouter une ligne à `suivi/experiment_ledger.md` (jamais effacer), mettre à jour `STATE.md`, et `MEMORY.md` si on a appris une règle.
- Prendre la prochaine expérience dans `suivi/ideas_backlog.md` (priorité high d'abord). Ne chercher de nouvelles idées (forums, articles) que quand la liste est vide ou que 3 runs de suite gagnent moins de 0,002 en val.
- Avant de croire un score ou de proposer une soumission : agent `eval-validator`.
- Aucune soumission sans l'accord explicite d'Eren.
