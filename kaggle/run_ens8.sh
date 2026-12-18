#!/usr/bin/env bash
# Ensemble ens8 = ens7 (c4s2, c4, c3, Omni) + le nouveau modèle long_t20, à partir des log-probs en cache.
# Prérequis (kaggle/pseudo_label.py) : out/ens_c4s2_val, out/ens_c4_val, out/ens_c3_val,
#   out/ens_omni_val, out/ens_t20_val (logp.npz) + LM 4-gram lm/ + le vocab.json des 5 modèles.
# L'ordre des modèles est celui d'ens7 : c4s2, c4, c3, Omni, puis t20 en dernier (les poids se lisent dans cet ordre).
set -e
cd "$(dirname "$0")/.."
mkdir -p out/ens8_val

# --- Étape 1 : grille poids x alpha x beta sur la validation reliable (métrique Zindi) ---
# Chaque modèle est d'abord noté seul (repère), puis la grille ; le meilleur réglage est imprimé
# en dernière ligne utile du log, sous la forme --weights ... --alpha ... --beta ...
python kaggle/ensemble.py \
  --logp out/ens_c4s2_val/logp.npz out/ens_c4_val/logp.npz out/ens_c3_val/logp.npz \
         out/ens_omni_val/logp.npz out/ens_t20_val/logp.npz \
  --vocab out/long_c4s2/model/vocab.json out/long_c4/model/vocab.json \
          out/long_c3/model/vocab.json out/omni_resume/model/vocab.json \
          out/long_t20/model/vocab.json \
  --lm lm --csv data/val_reliable.csv --tune --nbest 16 --workers 8 \
  --out out/ens8_val/plain.csv > logs/ens8_tune.log 2>&1
echo FIN_TUNE >> logs/ens8_tune.log

# --- Étape 2 : soumission test, À NE LANCER QU'APRÈS le tune et après accord d'Eren ---
# Recopier le réglage gagnant de logs/ens8_tune.log (ligne « meilleur : ... ») dans POIDS/ALPHA/BETA.
# Rappel ens7 (5 modèles -> 6 ici) : --weights 0.444,0.111,0.222,0.222 --alpha 0.7 --beta 1
# Prérequis : les mêmes logp côté test (out/ens_c4s2_test, out/ens_c4_test, out/ens_c3_test,
#   out/ens_omni_test, out/ens_t20_test) ; sortie 9407 lignes ID,Target à contrôler avant tout dépôt.
#
# mkdir -p out/sub_ens8
# python kaggle/ensemble.py \
#   --logp out/ens_c4s2_test/logp.npz out/ens_c4_test/logp.npz out/ens_c3_test/logp.npz \
#          out/ens_omni_test/logp.npz out/ens_t20_test/logp.npz \
#   --vocab out/long_c4s2/model/vocab.json out/long_c4/model/vocab.json \
#           out/long_c3/model/vocab.json out/omni_resume/model/vocab.json \
#           out/long_t20/model/vocab.json \
#   --lm lm --csv Test.csv \
#   --weights POIDS --alpha ALPHA --beta BETA --nbest 16 --workers 8 --syllabify \
#   --out out/sub_ens8/submission.csv > logs/ens8_test.log 2>&1
# echo FIN >> logs/ens8_test.log
