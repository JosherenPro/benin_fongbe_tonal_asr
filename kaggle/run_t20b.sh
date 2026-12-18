#!/usr/bin/env bash
# Pseudo-étiquetage du modèle long_t20b (encodeur tronqué à 20 couches) : val reliable puis test, avec LM `lm`.
# Prérequis : out/long_t20b/*/config.json (checkpoint entraîné). Sorties : out/ens_t20b_val, out/ens_t20b_test
set -e
cd "$(dirname "$0")/.."

# Dossier du modèle = celui qui contient le config.json trouvé sous out/long_t20b
MODEL=out/long_t20b/model   # meilleur modèle (val reliable), pas ckpt/model (dernier pas)
if [ ! -f "$MODEL/config.json" ]; then
  echo "ERREUR : aucun config.json sous out/long_t20b" >&2
  exit 1
fi
echo "modèle : $MODEL"

mkdir -p logs

# 1) Validation reliable (mesure du WER + log-probs pour l'ensemble)
python kaggle/pseudo_label.py --model "$MODEL" --csv data/val_reliable.csv --root data --lm lm \
  --out out/ens_t20b_val > logs/t20b_val.log 2>&1
echo FIN >> logs/t20b_val.log

# 2) Test (log-probs pour l'ensemble)
python kaggle/pseudo_label.py --model "$MODEL" --csv Test.csv --root data --lm lm \
  --out out/ens_t20b_test > logs/t20b_test.log 2>&1
echo FIN >> logs/t20b_test.log

echo TERMINE
