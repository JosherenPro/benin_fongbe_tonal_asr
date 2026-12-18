#!/usr/bin/env bash
# Pseudo-étiquetage du modèle long_t20 (encodeur tronqué à 20 couches) : val reliable puis test, avec LM `lm`.
# Prérequis : out/long_t20/*/config.json (checkpoint entraîné). Sorties : out/ens_t20_val, out/ens_t20_test
set -e
cd "$(dirname "$0")/.."

# Dossier du modèle = celui qui contient le config.json trouvé sous out/long_t20
MODEL=out/long_t20/model   # meilleur modèle (val reliable), pas ckpt/model (dernier pas)
if [ ! -f "$MODEL/config.json" ]; then
  echo "ERREUR : aucun config.json sous out/long_t20" >&2
  exit 1
fi
echo "modèle : $MODEL"

mkdir -p logs

# 1) Validation reliable (mesure du WER + log-probs pour l'ensemble)
python kaggle/pseudo_label.py --model "$MODEL" --csv data/val_reliable.csv --root data --lm lm \
  --out out/ens_t20_val > logs/t20_val.log 2>&1
echo FIN >> logs/t20_val.log

# 2) Test (log-probs pour l'ensemble)
python kaggle/pseudo_label.py --model "$MODEL" --csv Test.csv --root data --lm lm \
  --out out/ens_t20_test > logs/t20_test.log 2>&1
echo FIN >> logs/t20_test.log

echo TERMINE
