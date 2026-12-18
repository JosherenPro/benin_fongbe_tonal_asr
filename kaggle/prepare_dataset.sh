#!/usr/bin/env bash
# Construit le dataset Kaggle privé `fongbe-meta` : CSV de la compétition + scripts officiels (~23 Mo).
# L'audio n'est PAS inclus : les notebooks le téléchargent en flux depuis le bucket public.
#
#   bash kaggle/prepare_dataset.sh
#
# Prérequis : `kaggle` configuré (~/.kaggle/kaggle.json) et dataset privé.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/kaggle/dataset"
DATASET_ID="josheren/fongbe-meta"

FILES=(
  Train_reliable.csv
  Train_uncertain.csv
  Train_religious.csv
  Test.csv
  SampleSubmission.csv
  syllabify.py
  normalize.py
  score.py
  test_score.py
  measure_frugality.py
  conventions.md
)

for name in "${FILES[@]}"; do
  if [[ ! -f "$ROOT/$name" ]]; then
    echo "fichier manquant : $ROOT/$name" >&2
    exit 1
  fi
  cp -f "$ROOT/$name" "$DEST/$name"
done

# LM KenLM du décodage (kaggle/build_lm.py) : lm.bin + unigrams.txt
for name in lm.bin unigrams.txt; do
  if [[ ! -f "$ROOT/lm/$name" ]]; then
    echo "fichier manquant : $ROOT/lm/$name (lancer kaggle/build_lm.py)" >&2
    exit 1
  fi
  cp -f "$ROOT/lm/$name" "$DEST/$name"
done

# uncertain réétiqueté (id,transcription), facultatif : lu par le kernel fongbe-ft (FONGBE_RELABEL)
if [[ -f "$ROOT/out/relabel_unc/relabel_uncertain.csv" ]]; then
  cp -f "$ROOT/out/relabel_unc/relabel_uncertain.csv" "$DEST/relabel_uncertain.csv"
fi

echo "fichiers copiés dans $DEST :"
du -sh "$DEST"

if kaggle datasets list -m 2>/dev/null | awk 'NR > 1 {print $1}' | grep -qx "$DATASET_ID"; then
  echo "dataset existant -> nouvelle version"
  kaggle datasets version -p "$DEST" -m "mise à jour $(date +%F)"
else
  echo "création du dataset privé $DATASET_ID"
  kaggle datasets create -p "$DEST"
fi

echo
echo "Vérifier : kaggle datasets list -m | grep fongbe-meta"
