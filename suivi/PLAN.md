# Plan actuel — run long (02/12/2026)

**Objectif** : se rapprocher du top 10. Le 10e est à 0,0683 public ; nous sommes à 0,0864 (rang 112). La compétition ferme le 13/12.
**Hypothèse testée** : il manque des pas d'entraînement. La v7 n'a fait que 3000 pas de 2e passe à LR 2e-5.

## Run en cours : `fongbe-long-s1..s3`

- Départ : modèle v7 (`josheren/fongbe-ft`, `model/`), via `FONGBE_INIT`.
- Hyperparamètres :

  | Réglage | Valeur |
  |---|---|
  | LR | 4e-5 |
  | Pas | 7000 |
  | Warmup | 500 |
  | Bascule | 4500 (uncertain retiré, fin sur données propres) |
  | Éval | tous les 1000 pas |
  | Inchangé depuis la v7 | SpecAug 0.05, dropout 0.05, `unc_keep.csv`, vitesse 0.9–1.1, EMA 0.999, `CKPT_INPLACE` |

- Vitesse : une session couvre environ 3800 pas (10,6 h à ~10 s/pas). Il faut donc 2 sessions, s3 en réserve.
- Généré par `kaggle/build_scripts.py` dans `kaggle/long_s1..s3/`. La session s{k} reprend `ckpt/state.pt` de s{k-1}.

| Session | Statut | Démarrage | Fin prévue |
|---|---|---|---|
| s1 (v2, éditeur, HF_TOKEN coché) | RUNNING | 02/12 07:06 | ~17:45 |
| s2 | à lancer après s1 | — | — |
| s3 | réserve | — | — |

## Points de décision

1. **Pas 1000 (~10:00)** : relire la val reliable rapide dans les logs Kaggle et la comparer à la v7 sur le même échantillon.
2. **Pas 2000–3000** :
   - Si la val baisse nettement, on continue avec s2.
   - Si elle stagne, on arrête et on utilise le quota GPU pour un plan B :
     - entraînement sur toutes les données, val incluse (`FONGBE_WITH_VAL=1`) ;
     - ou meilleur filtrage d'uncertain.
3. **Lancer s2** :
   1. `kaggle kernels push -p kaggle/long_s2`, puis annuler la version CLI, qui n'a pas le jeton.
   2. Eren coche HF_TOKEN dans l'éditeur.
   3. Save Version depuis l'éditeur.

## Après le run

1. Validation par l'agent `eval-validator` (val reliable + religious + uncertain, sans LM puis avec LM).
2. LM : retuner alpha et beta sur le nouveau modèle, `lm_full`.
3. Ensemble nouveau modèle + Omni, avec les poids à retuner (`kaggle/ensemble.py`, comme `run_ens_full.sh`).
4. Proposer une soumission à Eren. **Rien n'est soumis sans son accord.**

## Soumissions finales (2 choix)

- Garder **v7 seule** (ACSZeEK2, 0,0883) tant que la règle sur Omni n'est pas tranchée.
- Meilleure actuelle : **eLCSzsR2** (ensemble, 0,0864). Elle sera remplacée si le run long fait mieux.
- Calibrage : le gain public vaut environ 2/3 du gain en val.

## Contraintes permanentes

- Kernels et datasets privés (données confidentielles).
- Seul le texte biblique de `Train_religious` est autorisé ; pas d'annotation manuelle.
- Frugalité : comptée pour les prix seulement.
- Ne jamais saisir de token. HF_TOKEN est coché par Eren dans l'éditeur Kaggle.
