#!/usr/bin/env bash
# Ensemble v7 + Omni sur le test avec lm_full (LM avec les textes de val), à partir des log-probs en cache.
# Prérequis : out/ens_v7_test, out/ens_omni_test (kaggle/pseudo_label.py). Sortie : out/sub_ens_full/submission.csv
cd "$(dirname "$0")/.."
mkdir -p out/sub_ens_full
python kaggle/ensemble.py --logp out/ens_v7_test/logp.npz out/ens_omni_test/logp.npz \
  --vocab out/ft7/model/vocab.json out/omni_resume/model/vocab.json --lm lm_full --csv Test.csv \
  --weights 0.667,0.333 --alpha 0.5 --beta 1 --nbest 16 --workers 8 --syllabify \
  --out out/sub_ens_full/submission.csv > logs/ens_test_full.log 2>&1
echo FIN >> logs/ens_test_full.log
