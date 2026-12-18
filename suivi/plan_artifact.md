# Plan : appliquer l'artifact « Pistes d'amélioration ASR fongbé » (30/11/2026)

Source : https://claude.ai/artifact/NdkfanCFS8MaAvMTdVYPxA (autre équipe, repères non garantis).
Clôture 13/12 : 13 jours. Aucune soumission sans l'accord d'Eren.

## État par conseil

| # | Conseil | Déjà fait ? | Reste à faire |
|---|---------|-------------|---------------|
| 1 | Rescoring N-best w2v + Omni (0,4·CTC1 + LM + 0,5·CTC2) | `ensemble.py` (nbest, poids, `--tune`) ; test 20 phrases seulement | Régler sur val reliable complète quand omni_local finit (pas 6000) |
| 2 | Régler α/β sur la nouvelle métrique | `zindi_score` ; β 2→1 | Regrille α/β sur le dernier modèle (I-03), val complète |
| 3 | LM avec textes de val + val réintégrée au train | `lm_full/` prévu | Construire `lm_full` pour la soumission finale seulement ; réentraînement avec val = optionnel, dernier |
| 4 | Meilleur checkpoint / EMA | best sur 14 voix ; `FONGBE_EMA` codé | EMA 0,999 dans fongbe-ft v4 |
| 5 | ONNX int8, sans pré-packing, fbank numpy | fait (950 Mo, 1,47 Go) | rien |
| 6 | Cascade : 2e modèle seulement si le 1er hésite | non | Seuil de confiance dans `fongbe_infer.py`, viser RTF ≤ 1 (actuel ~2,3) |
| 7 | Filtrer uncertain puis finir propre | `UNC_KEEP` + `score_uncertain.py` | **fongbe-ft v4 bloqué** : HF_TOKEN |
| 8 | Vitesse 0,9–1,1, masque temps 0,03–0,05, pas de masque fréquentiel | `SPEED`, `SPECAUG` | rien (dans v4 et omni_local) |
| 9 | Points faibles (locuteurs rapides, phrases longues, mots hors train) | non | Mesurer l'erreur par durée/locuteur sur val ; bas de priorité |
| ! | Livre de val religieuse identique pour les 2 modèles | OK : même script, `RELIGIOUS_VAL_BOOKS = ["JDG"]` pour w2v et Omni | rien |

Déjà testé sans gain chez eux (ne pas refaire) : ordre/discount du LM, fusion trame par trame, LM sur uncertain relabellisé, CR-CTC, tête auxiliaire sans tons, régularisation en finition. Chez nous le relabel d'uncertain est déjà confirmé inutile.

## Ordre d'exécution

1. **Maintenant** : débloquer fongbe-ft v4 (Kaggle > fongbe-ft > Add-ons > Secrets, cocher HF_TOKEN, puis Save & Run). Il tourne en parallèle d'omni_local sans conflit GPU local.
2. **Maintenant, sans GPU** : vérifier que omni_local garde JDG hors train (ligne « ! »).
3. **À la fin d'omni_local (~2,5 h)** : eval-validator sur val reliable complète (zindi LM), puis `ensemble.py --tune` (poids CTC 0,4/0,5, α, β). Gain attendu selon l'artifact : −8 % relatif.
4. **Fin de fongbe-ft v4** : eval-validator vs pseudo_run 0,1276. Garder le meilleur des deux comme modèle w2v.
5. **Cascade (RTF)** : seuil de confiance du modèle 1 ; mesurer avec `measure_frugality.py` ; objectif RTF ≤ 1 sur 1 cœur, RAM ≤ 2 Go.
6. **Finale (~J-3)** : `lm_full`, ré-export ONNX, une soumission proposée à Eren avec le score val validé. Garder 0,0898 en secours (pseudo-labels non confirmés, I-04).

## Journal
Ajouter une ligne au ledger après chaque étape ; mettre à jour STATE.md.
