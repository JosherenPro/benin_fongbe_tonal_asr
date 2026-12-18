# Kaggle — entraînement et inférence

Trois kernels privés, générés par `build_notebooks.py` (train/infer) et `build_starter.py`
(baseline) :

| Kernel | Rôle | Sortie |
|---|---|---|
| `josheren/fongbe-train` | fine-tuning `facebook/w2v-bert-2.0` + CTC (GPU T4) | `model/`, `infer.py`, `train_report.json` |
| `josheren/fongbe-infer` | transcription du test + `syllabify()` | `submission.csv` |
| `josheren/fongbe-starter` | baseline officielle (optionnelle, ~2 h 30) | `submission.csv`, `model/` |

Le kernel d'inférence récupère automatiquement le modèle du kernel d'entraînement via
`kernel_sources` (pas de téléchargement manuel de poids).

---

## Pipeline principal : scripts, toutes les données, plusieurs sessions

Ce pipeline remplace les notebooks `train`/`infer`. Les sources sont `fongbe_train.py` et
`fongbe_infer.py`. `build_scripts.py` en dérive les kernels de type script ; ne pas modifier
les copies dans `train_s*/` et `sub/`.

```bash
python kaggle/build_scripts.py                 # train_s1..s4 (SESSION = 1..4) + sub (lit s3)
kaggle kernels push -p kaggle/train_s1         # ~11 h ; attendre COMPLETE
kaggle kernels status josheren/fongbe-train-s1
kaggle kernels push -p kaggle/train_s2         # reprend l'état exact de s1 (kernel_sources)
kaggle kernels push -p kaggle/train_s3         # le log indique s'il faut une session 4
kaggle kernels push -p kaggle/sub              # submission.csv + RTF CPU int8
kaggle kernels output josheren/fongbe-sub -p out/sub
```

Le log de chaque session indique soit « pousser la session k+1 », soit « évaluation finale ».
Si le plan se termine dans une autre session que la 3, régénérer avec `--infer-from k` avant de
pousser `sub`.

- **Plan unique** de 8000 pas (lot de 32, LR 5e-5, warmup 500, cosinus jusqu'à 2e-6). Chaque
  session s'arrête proprement à 10,6 h et écrit `ckpt/` (poids, AdamW, GradScaler, état aléatoire).
  La reprise est exacte au bit près : c'est vérifié en local, un run continu et le même run en
  3 sessions donnent des poids identiques.
- **Mélange** : reliable 37 %, religious 8 % et uncertain 55 % des micro-lots jusqu'au pas 5000.
  Ensuite reliable 80 % et religious 20 %, pour finir sur des tons fiables. Cela fait environ
  2,9, 2,2 et 1,5 époques.
- **Validations** (graine 42). Chaque phrase de validation retire aussi son texte du train :
  - reliable : voix `recommended_validation=1`, environ 300 phrases. Elle sert à choisir `model/`.
  - religious : livre JDG.
  - uncertain : 8 locuteurs tenus à l'écart.

  Pendant l'entraînement, chaque validation porte sur environ 300 phrases. À la fin du plan,
  les jeux complets (5932 phrases) sont évalués.
- **Audio** : les 20 archives (42 Go en WAV) sont converties en FLAC sans perte, soit environ
  20 Go, pendant le téléchargement.
- **Test externe** (local, Zenodo, jamais utilisé à l'entraînement) :
  `kaggle kernels output josheren/fongbe-train-s3 -p out/train_s3`, puis
  `python eval_zenodo.py --model out/train_s3/model --infer kaggle/fongbe_infer.py --infer-args="--quantize"`

Smoke test local avec un mini-modèle (voir l'en-tête de `fongbe_train.py`) :
`FONGBE_SMOKE=1`, `FONGBE_BASE=<mini-modèle>`, `FONGBE_MAX_SESSION_STEPS`, `FONGBE_RESUME=<ckpt>`.

---

## 0. Prérequis

```bash
kaggle --version                 # CLI configurée (~/.kaggle/kaggle.json)
kaggle datasets list -m          # doit lister vos datasets
```

Les notebooks sont **privés** (données confidentielles de la compétition) et utilisent
Internet pour télécharger l'audio depuis le bucket public et installer les dépendances.

## 1. Dataset `fongbe-meta` (une seule fois)

Les CSV et les scripts officiels (`syllabify.py`, `score.py`, `normalize.py`,
`measure_frugality.py`) sont embarqués dans un petit dataset Kaggle privé (~23 Mo).
L'audio n'y est **pas** : les notebooks le téléchargent en flux (aucun `.tar` stocké).

```bash
bash kaggle/prepare_dataset.sh
```

Le script crée `josheren/fongbe-meta` (ou en publie une nouvelle version s'il existe).
Vérifier ensuite :

```bash
kaggle datasets list -m | grep fongbe-meta
```

> Si vous préférez ne pas passer par ce dataset, remplacez `META = find_meta()` dans les
> notebooks par le chemin d'un dataset équivalent, ou montez les fichiers via un dataset
> Hugging Face + secret `HF_TOKEN`.

## 2. Entraînement

```bash
# (re)générer les notebooks après une modification de build_notebooks.py
python kaggle/build_notebooks.py

# lancer
kaggle kernels push -p kaggle/train

# suivre
kaggle kernels status josheren/fongbe-train
# (logs et avancement en direct : page Kaggle du kernel)

# récupérer les artefacts une fois terminé
kaggle kernels output josheren/fongbe-train -p out/train
```

Durée typique : **~9 h sur T4** (2 époques sur ~130 h d'audio, arrêt propre à `TIME_BUDGET_H`).
Le notebook écrit dans `/kaggle/working` :

- `model/` — poids fp32 + processor + tokenizer (chargé par le kernel d'inférence) ;
- `infer.py` — inférence CPU 1 thread, `--quantize` (int8), `--syllabify` ;
- `train_report.json` — réglages, vocabulaire, TSER par partie ;
- `train_log.csv` — loss / TSER au fil des pas.

## 3. Inférence et soumission

À lancer **après** la fin du train (sinon `model/` n'existe pas encore) :

```bash
kaggle kernels push -p kaggle/infer
kaggle kernels status josheren/fongbe-infer
kaggle kernels output josheren/fongbe-infer -p out/infer
```

La sortie contient `submission.csv` (colonnes `ID, Target`, syllabifiées et dans l'ordre de
`SampleSubmission.csv`) à téléverser sur Zindi. Le notebook vérifie aussi la taille du modèle
et estime un RTF CPU (int8, 1 thread).

---

## 3 bis. Baseline officielle (optionnel)

`kaggle/starter/` exécute le starter notebook de la compétition : ~2 h 30 sur T4, ~21 % WER
syllabes. Il sert de point de comparaison avant de lancer le vrai entraînement. Deux
adaptations seulement, appliquées par `kaggle/build_starter.py` (le fichier d'origine à la
racine reste intact) :

- **données** : audio depuis le bucket public, CSV/scripts depuis `josheren/fongbe-meta` — le
  dataset Hugging Face de la compétition est privé (401/404 même avec un jeton non autorisé) ;
- **planning de LR** : formule linéaire définie localement, car
  `get_linear_schedule_with_warmup` importe `transformers.optimization`, qui échoue avec
  `peft` sur l'image Kaggle.

```bash
python kaggle/build_starter.py
kaggle kernels push -p kaggle/starter
kaggle kernels status josheren/fongbe-starter
kaggle kernels output josheren/fongbe-starter -p out/starter
```

---

## Réglages utiles

Tout est dans la cellule **0. Réglages** de `kaggle/train/train.ipynb` (donc dans
`build_notebooks.py` si vous régénérez) :

| Réglage | Effet |
|---|---|
| `SMOKE_TEST = True` | run de ~10 min (2 000 phrases, 20 pas) pour valider le pipeline |
| `USE_UNCERTAIN = True` | ajoute `Train_uncertain` (tons incertains), plafonné par `UNCERTAIN_MAX_HOURS` |
| `EPOCHS` | nombre d'époques visées (le budget temps peut couper avant) |
| `BATCH_SIZE` / `GRAD_ACCUM` | si OOM : `BATCH_SIZE=2`, `GRAD_ACCUM=16` |
| `BASE_MODEL` | autre encodeur compatible CTC (ex. `facebook/wav2vec2-xls-r-300m`) |
| `RELIGIOUS_VAL_BOOKS` | livre(s) de `Train_religious` tenus à l'écart pour la validation |
| `TIME_BUDGET_H` | arrêt propre avant la limite Kaggle (12 h) |

Pour une **seconde passe** sur les tons incertains : réutiliser le modèle déjà entraîné
(`USE_RELIABLE=False`, `USE_RELIGIOUS=False`, `USE_UNCERTAIN=True`, `LEARNING_RATE=1e-5`),
en adaptant `BASE_MODEL` au dossier `model/` de la sortie précédente.

## Dépannage

| Symptôme | Cause / solution |
|---|---|
| `Dataset fongbe-meta introuvable` | lancer `bash kaggle/prepare_dataset.sh` |
| `model/ introuvable sous /kaggle/input` | le kernel train n'a pas terminé, ou `kernel_sources` absent du `kernel-metadata.json` |
| `CUDA out of memory` | `BATCH_SIZE=2`, `GRAD_ACCUM=16` ; `MAX_SECONDS=12` |
| Kernel arrêté vers 12 h | baisser `TIME_BUDGET_H` (9 h) et/ou `EPOCHS` |
| `pip install transformers==5.14.1` échoue | épingler une autre version 5.x disponible, le code n'utilise que l'API stable |
| Disque plein dans `/kaggle/temp` | désactiver un groupe (`USE_RELIGIOUS=False`) ou passer `USE_UNCERTAIN=False` |

## Confidentialité

Les données de la compétition ne doivent être ni partagées ni redistribuées. Les deux kernels
et le dataset `fongbe-meta` doivent rester **privés**. Supprimer les données et les poids à la
fin de la compétition.
