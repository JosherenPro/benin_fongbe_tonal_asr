#!/usr/bin/env bash
# Ensemble ens9 = ens7 (c4s2, c4, c3, Omni) + le nouveau modèle long_t20, à partir des log-probs en cache.
# Prérequis (kaggle/pseudo_label.py) : out/ens_c4s2_val, out/ens_c4_val, out/ens_c3_val,
#   out/ens_omni_val, out/ens_t20_val (logp.npz) + LM 4-gram lm/ + le vocab.json des 5 modèles.
# L'ordre des modèles est celui d'ens7 : c4s2, c4, c3, Omni, puis t20 en dernier (les poids se lisent dans cet ordre).
set -e
cd "$(dirname "$0")/.."
mkdir -p out/ens9_val

# --- Étape 1 : grille poids x alpha x beta sur la validation reliable (métrique Zindi) ---
# Chaque modèle est d'abord noté seul (repère), puis la grille ; le meilleur réglage est imprimé
# en dernière ligne utile du log, sous la forme --weights ... --alpha ... --beta ...
python kaggle/ensemble.py \
  --logp out/ens_c4s2_val/logp.npz out/ens_c4_val/logp.npz out/ens_c3_val/logp.npz \
         out/ens_omni_val/logp.npz out/ens_t20_val/logp.npz out/ens_t20b_val/logp.npz \
  --vocab out/long_c4s2/model/vocab.json out/long_c4/model/vocab.json \
          out/long_c3/model/vocab.json out/omni_resume/model/vocab.json \
          out/long_t20/model/vocab.json out/long_t20b/model/vocab.json \
  --lm lm --csv data/val_reliable.csv --tune --nbest 16 --workers 8 \
  --out out/ens9_val/plain.csv > logs/ens9_tune.log 2>&1
echo FIN_TUNE >> logs/ens9_tune.log

