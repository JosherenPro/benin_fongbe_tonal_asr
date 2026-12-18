# Frugal Tonal ASR for Fongbe — Zindi 2026

Code, pipelines d'entraînement et journal d'expériences de notre participation à la compétition Zindi
**« Frugal Tonal ASR for Fongbe »** organisée par **J'aime Ma Langue** (Bénin).
La compétition s'est clôturée le 13/12/2026.

## Résultat

| Soumission finale | Système | Val reliable | WER public (syllabes) |
|---|---|---|---|
| `ThNzcoYp` | `ens8_nlm` (ensemble w2v-BERT + Omni 300M + KenLM 4-gram + LSTM caractères) | 0.1097 | **0.075987** (meilleur) |
| `u7kAbnfi` | `ens9_nlm` (variante avec un 2e run 20 couches) | 0.1097 | 0.076136 |

Historique complet des expériences et des scores : [`suivi/experiment_ledger.md`](suivi/experiment_ledger.md)
et [`suivi/STATE.md`](suivi/STATE.md).

## Approche

- **Modèles acoustiques** : `facebook/w2v-bert-2.0` (MIT) fine-tuné avec une tête CTC sur caractères
  (les tons sont des symboles NFD séparés), variante tronquée aux 20 premières couches, et
  OmniASR-CTC-300M-v2 (Apache-2.0) fine-tuné de la même façon. Entraînement multi-sessions sur Kaggle
  (reprise exacte au bit près : poids, AdamW, GradScaler, RNG).
- **Décodage** : N-best CTC + re-score par un **KenLM 4-gram** (`kaggle/build_lm.py`, `kaggle/ensemble.py`)
  et un petit **LSTM caractères** entraîné from scratch (`kaggle/nlm/train_nlm.py`).
- **Ensemble** : combinaison des log-probabilités CTC de plusieurs modèles (poids réglés sur la
  validation `recommended_validation=1`), optimisation des poids, de α/β du LM et du nombre de mots.
- **Post-traitement** : toutes les transcriptions passent par `syllabify()` avant soumission.
- **Métrique locale** : `zindi_score` (`kaggle/tune_lm.py`) — erreur d'édition syllabique normalisée par
  phrase et pondérée par √(nombre de syllabes de la référence).
- **Frugalité** : l'inférence CPU quantifiée int8 est implémentée (`kaggle/fongbe_infer.py`,
  `kaggle/export_onnx.py`, `measure_frugality.py`), mais l'ensemble final n'atteignait pas la contrainte
  RTF ≤ 1 sur un cœur CPU.

## Contenu du dépôt

```
├── kaggle/
│   ├── fongbe_train.py          # source unique d'entraînement (sessions, validations, reprise)
│   ├── fongbe_infer.py          # inférence CPU int8 / ONNX et kernel de soumission
│   ├── ensemble.py              # N-best + re-score LM, réglage des poids/α/β
│   ├── build_scripts.py         # génère les kernels train_s* / sub depuis les scripts sources
│   ├── build_notebooks.py       # génère les anciens notebooks train/infer
│   ├── build_starter.py         # génère le starter adapté
│   ├── build_lm.py              # LM KenLM 4-gram
│   ├── tune_lm.py               # réglage α/β et zindi_score
│   ├── ens8_nlm.py, ens9_nlm.py, ens10_sb.py   # pipelines d'ensemble finaux
│   ├── nlm/train_nlm.py         # LSTM caractères
│   ├── sb_fon*, mms*, omni*     # variantes et expériences
│   └── */                       # kernels générés (train_s*, sub, starter, long_*, ...)
├── suivi/                       # journal d'expériences, état, mémoire, backlog, déclaration
├── eval_zenodo.py               # évaluation externe (Zenodo, hors entraînement)
├── eval_omni_zeroshot.py        # évaluation zero-shot Omni
├── score.py, normalize.py, syllabify.py, test_score.py, measure_frugality.py   # outils officiels
├── conventions.md               # règles de la compétition
├── dl.sh                        # téléchargement de l'audio (à adapter)
├── requirements.txt
└── CLAUDE.md                    # notes de travail / commandes détaillées
```

Mode d'emploi détaillé du pipeline Kaggle : [`kaggle/README.md`](kaggle/README.md).

## Confidentialité des données

**Aucune donnée de la compétition n'est incluse dans ce dépôt.** Les données de J'aime Ma Langue
(CSV de train/test, audio, soumissions, poids de modèles, LM entraînés sur les transcriptions) sont
confidentielles et ne doivent être ni partagées ni redistribuées. Le dépôt ne contient que du code,
de la documentation et des résultats agrégés.

Pour reproduire, il faut obtenir les fichiers officiels auprès des organisateurs et les placer à la
racine (`Train_*.csv`, `Test.csv`, `SampleSubmission.csv`) et dans `data/` pour l'audio. Les chemins
`out/`, `lm/`, `lm_full/`, `logs/`, `a_soumettre/` et les soumissions sont ignorés par git.

## Démarrage rapide

```bash
pip install -r requirements.txt
python test_score.py               # tests des outils de scoring
python syllabify.py                # auto-test de la syllabification

# Pipeline Kaggle (après avoir placé les CSV officiels et préparé le dataset privé)
python kaggle/build_scripts.py     # régénère kaggle/train_s* et kaggle/sub
bash kaggle/prepare_dataset.sh     # crée/màj le dataset Kaggle privé fongbe-meta
```

Voir `CLAUDE.md` et `kaggle/README.md` pour les commandes d'entraînement, d'ensemble et de soumission.

## Outils officiels

`conventions.md`, `score.py`, `normalize.py`, `syllabify.py`, `test_score.py`,
`measure_frugality.py` et `starter_notebook.ipynb` proviennent des organisateurs de la compétition
(J'aime Ma Langue — MTDI, ASIN, IIDiA, Bénin).
