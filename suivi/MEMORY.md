# MEMORY : ce qu'on a appris (à lire en début de session)

## Historique des soumissions (score public Zindi, plus bas = mieux)
| Date | Système | Val reliable | Public | Changement clé |
|------|---------|-------------|--------|----------------|
| 26/11 | w2v-BERT 2.0 CTC 8000 pas (s2) + KenLM 4-gram α=0.5 β=2 beam 32 | 0.1093 | 0.0929 | 1re soumission |
| 27/11 | + 2e passe locale (FONGBE_INIT, 2000 pas, LR 2e-5, AdamW8bit, FREEZE=8) | ? | 0.0898 | fine-tune local |
| 28/11 | + 3e passe avec pseudo-étiquettes test (conf ≥ 0.95, 25 %) | 0.1225 | 0.0878 | pseudo-labels (règle non confirmée) |

Repères : 1er 0.062, 10e 0.075, 50e 0.086 (au 26/11).

## Règles apprises
- Calibrage : public ≈ val reliable − 0.016 ; gain public ≈ 2/3 du gain val.
- LM ≈ −2 points vs greedy sur reliable, neutre sur Zenodo.
- La métrique a changé le 25/11 (erreur par phrase, pondération √n) : utiliser `zindi_score` de `kaggle/tune_lm.py`, pas l'ancien `score.py` seul.
- Pseudo-étiquettes test : INTERDITES (staff 03/12, fils 36776/36801). Ne jamais sélectionner 3kHg1P7w (0.0878).
- Éval locale RTX 2070 (8 Go) : `--device cuda --batch-size 2`, sinon OOM.
- PC 15 Go RAM : jamais de test CPU lourd pendant un entraînement GPU (OOM des deux). Lancer avec `setsid`.

## Ne pas faire
- Comparer des scores de validations différentes (reliable / religious / uncertain / Zenodo).
- Entraîner sur Zenodo (test externe uniquement).
- Soumettre sans accord explicite d'Eren (5/jour, 100 au total).

- 29/11 : 0,1093 (avec LM) et 0,1225 (greedy) du ledger ne sont pas comparables. Comparer sur zindi_score avec LM, val reliable complète : s2 0,1330 ; local_ft 0,1280 ; pseudo_run 0,1276 ; ft(relabel) 0,1355. Relabel d'uncertain = inutile.
