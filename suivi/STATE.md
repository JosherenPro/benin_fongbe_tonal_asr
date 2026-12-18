# STATE (mis à jour à chaque étape)

- **Mis à jour** : 07/12/2026 (c4s2 et ens7 soumis, analyse chat/classement en cours)
- **Meilleur public** : 0.0864 (ensemble v7 + Omni, propre, 01/12) ; avant : 0.0878 (pseudo-labels), 0.0883 (v7 seul)
- **Clôture** : 13/12/2026 (15 jours)

## En cours
| Run | Avancement | Log |
|-----|-----------|-----|
| omni_local (Omni, reprise pas 2644 -> 6000, uncertain filtré + vitesse) | ~7,5 h, ~8 s/pas | logs/omni_local.log (partie 1 : logs/omni_local_part1.log) |

## Terminé
- fongbe-ft v7 : zindi LM 0.1276 (a=0.5 b=1.0, val reliable complète), égal à pseudo_run, sans pseudo-labels test -> modèle w2v retenu (out/ft7/model). Non soumis.
- fongbe-ft (relabel) : zindi LM 0.1355, pire que pseudo_run 0.1276 -> abandonné, pas de push kaggle/sub.

## Prochaine étape
- Proposer à Eren de soumettre v7 (+LM) ? (gain public attendu ~0.003 vs s2, pas mieux que 0.0878 pseudo). Accord requis.
- Fin omni_local : ensemble.py --tune w2v + Omni sur val, puis cascade pour RTF.
- lm_full/ (LM + textes val) : seulement pour la soumission finale ; Zenodo à relancer avec --batch-size 2.
- fongbe_infer.py : β passé de 2,0 à 1,0 (zindi_score).
- Frugalité : RTF w2v-BERT ONNX seul ~1,5 > 1 (à traiter avant les prix).
- À la fin d'omni_local : évaluer sur val reliable (eval-validator), puis comparer à s2.

## Reprise : ensemble v7 + Omni (01/12/2026)
- Val reliable (zindi) : v7 seul 0.1271, Omni seul 0.1427, **ensemble 0.1245** (poids 0.667,0.333 ; alpha 0.5 ; beta 1 ; nbest 16). Soumission v7 seule : public 0.0883 (ACSZeEK2).
- Déjà sauvegardé : out/ens_v7_val, out/ens_omni_val, out/ens_v7_test, out/ens_omni_test (logp.npz + pseudo.csv) ; modèles out/ft7/model (v7) et out/omni_resume/model (Omni 6000 pas, val reliable glouton 0.1571). Sauvegarde Kaggle du ckpt Omni : dataset josheren/fongbe-omni-ckpt3294 (pas 3294 seulement).
- Reste : l'étape ensemble sur le test (~30-40 min, rien d'écrit avant la fin). Commande :
  `python kaggle/ensemble.py --logp out/ens_v7_test/logp.npz out/ens_omni_test/logp.npz --vocab out/ft7/model/vocab.json out/omni_resume/model/vocab.json --lm lm --csv Test.csv --weights 0.667,0.333 --alpha 0.5 --beta 1 --nbest 16 --workers 8 --syllabify --out out/sub_ens/submission.csv`
- Puis : contrôler le fichier (9407 lignes, ID,Target, pas de vides), accord d'Eren avant tout dépôt.
- Ensuite : cascade pour RTF <= 1 (l'ensemble coûte 2 modèles), lm_full pour la version finale, choisir 2 soumissions finales sur Zindi (v7 0.0883 + une autre), question légalité pseudo-labels (I-04).

## Ménage disque (02/12/2026)
- Supprimé (~39 Go) : data/audio/train_uncertain, train_religious, train_reliable hors val (2396 fichiers val gardés) ; out/omni_hf, omni_local, starter, train_s2, local_ft, ft, pseudo_run, relabel_run, relabel_unc.
- Restent en local : audio test + val reliable ; modèles ft7, long_s1, omni_resume ; logp ens_* ; sub_*.
- Réentraîner en local demande de retélécharger l'audio depuis le bucket public (les marqueurs data/*.tar.done sont toujours là : les supprimer d'abord pour forcer le téléchargement).

## 05/12 : nouveau meilleur public 0,0817 (Z4zvuxA7, ens4 = long_c2 + Omni)
- long_c2 (compte josherenpro, weights-only depuis long_s1, 3400 pas, LR 3e-5 cosinus) : val reliable 0.1153 vs 0.1196. Piege : cudnn.benchmark=True ralentit la V100 (7,7 s/pas avec False). V100 agh-v100 en panne driver NVML.
- Reste pour le top 10 (0,0679) : ecart 0,0138. Prochain levier : 2e run sur compte josherenpro, repartir de out/long_c2/model.

## 05/12 soir : meilleur public 0,0803 (EL2wMBET, ens5 = c3 0,5 + c2 0,33 + Omni 0,17)
- long_c3 (2e tour depuis c2, LR 2e-5, sans uncertain) : val reliable 0.1134. c3 seul public 0,0839 ; ens5 val 0,1164 -> public 0,0803 (le transfert val->public est meilleur que 1:1 ici).
- Ecart restant : top 50 (0,0765) 0,0038 ; top 10 (0,0679) 0,0124. Rendements decroissants par tour (~-0,0014). Pistes : 3e tour, LM ordre 5-6, membre MMS/syllabes.

## 06/12 : meilleur public 0,0795 (knQCGpt5, ens6 = c4 0,444 + c3 0,333 + Omni 0,222)
- long_c4 s1 (pas 3000/8000, LR encore haut) : c4 seul public 0,0820 (c3 seul 0,0839). Modèle mi-parcours déjà meilleur que c3 fini.
- long_c4s2 poussée en CLI (reprise pas 4026 -> 8000), sur josherenpro : vérifier HF_TOKEN / statut. Ensuite : logp val+test, ensemble.py --tune, sub.
- Ecart top 50 (0,0765) : 0,003. Choix des 2 soumissions finales à faire avant le 13/12.

## 07/12 : plateau
- c4s2 seul 0,0820 (= c4 pas 3000) ; ens7 0,0798 (pas mieux qu'ens6 0,0795). Rang 106. Top 10 0,0657, top 50 0,0729.
- Staff 03/12 : test audio interdit pour tout entraînement/pseudo-étiquetage -> ne jamais sélectionner 3kHg1P7w. Omni autorisé.
- 2 soumissions finales pas encore sélectionnées sur Zindi. Déclaration des modèles (declaration_modeles.md) pas encore postée : à faire par Eren avant le 13/12.

- 07/12 : meilleur public = ens7+LM neuronal 0.077165 (1B7RaQnh). Sélection finale conseillée : 1B7RaQnh + ens6. Jamais 3kHg1P7w.
- 08/12 : nlmfull (ioiPYCLA) = 0.07766, moins bon que 1B7RaQnh 0.077165. Sélection finale inchangée : 1B7RaQnh + ens6. Ne pas sélectionner ioiPYCLA.
- 08/12 : I-11 (lm_full) et I-13 (MBR) abandonnés, 0 gain. Plus de piste post-traitement ; seul levier restant = nouveau modèle acoustique (I-12).
- 08/12 : long_t20 (I-12) poussé sur josheren (kaggle/long_t20, dataset josheren/fongbe-c4s2-t20). Eren doit cocher HF_TOKEN dans Add-ons > Secrets puis relancer (Save & Run All). ~10 h.
- 08/12 : long_t20 fini (best pas 4000). Fichiers prêts pour Eren : out/sub_t20, out/sub_ens8, out/sub_ens8_nlmfull (meilleur val 0,1097). Pas 4500 évalué : 0,1191, pire que le pas 4000 (0,1157).
- 08/12 : t20b poussé (josheren, graine 22). Compte josherenpro : quota épuisé. Omni 1B T4 : script en préparation par OpenCode, pas lancé (un seul compte). Prochain fichier : ens8 + nlm.pt (et non nlm_full, pire en public).
- 09/12 : /tmp vidé au redémarrage -> LSTM nlm.pt, caches et train_nlm.py perdus. train_nlm.py recréé dans kaggle/nlm/, LSTM réentraîné dans out/nlm/ (lancé 09/12, ~75 min), ens8_nlm.py pointe sur out/nlm (nlm.pt pour val ET test). Ne plus rien garder d important dans /tmp. Surveillance t20b : kaggle/watch_kernel.sh josheren/fongbe-long-t20b out/long_t20b.
- 09/12 : ens9(+LSTM) = 0.1097 = ens8+LSTM ; t20b inutile. Attente Omni 1B (watch logs/watch_omni1b.out -> out/omni1b_t4).
09/12 : Omni 1B terminé = val 0,2486, abandonné (pas de téléchargement). Plus aucun levier acoustique en cours ; fichiers à soumettre dans a_soumettre/.
09/12 : public ens8_nlm 0,075987 (ThNzcoYp) = meilleur ; ens9_nlm 0,076136 ; ens9 0,077599 ; t20b seul 0,082625. Finales proposées : ThNzcoYp + u7kAbnfi (ou 1B7RaQnh). Jamais 3kHg1P7w.
09/12 : declaration_modeles.md complétée (w2v-BERT 20 couches + LSTM caractères)
09/12 : déclaration du 7/12 déjà postée ; Eren ne poste pas l'ajout (LSTM caractères, w2v-BERT 20 couches).
12/12 : classement public Eren 100e (0.075987) ; top50 = 0.07101 (-6.6 %), top10 = 0.0643 (-15 %). Chat : rien de nouveau exploitable (pseudo-labels Train_uncertain = avis d'un pair seulement). Aucun levier restant faisable avant la clôture du 13/12.
12/12 16h40 : kernel josheren/fongbe-sb-fon poussé (fine-tuning whettenr/asr-fon-with-diacritics, 3,5 h de plan LR, kaggle/sb_fon). Eren doit cocher HF_TOKEN (Add-ons > Secrets) puis Save & Run All si le run ne démarre pas. Modèle NON déclaré sur Zindi ; zero-shot val 0,496.
13/12 02h : fine-tuning whettenr terminé (val glouton 0,1434). Ajouté comme score CTC au rééchelonnage N-best : val 0,1097 -> 0,1094 seulement (bruit). ABANDONNÉ ; rien à soumettre de plus. Finales proposées : ThNzcoYp (ens8_nlm) + u7kAbnfi (ens9_nlm), jamais 3kHg1P7w. Le modèle whettenr n est dans aucun fichier : pas de déclaration à faire.
13/12 : Eren confirme ses 2 finales = ThNzcoYp (ens8_nlm 0,075987) + u7kAbnfi (ens9_nlm 0,076136). Sélection à faire par Eren sur Zindi avant la clôture.
13/12 ~02h15 : Eren veut reprendre le fine-tuning (+ soumettre le modèle fine-tuné seul). Kernel josheren/fongbe-sb-fon2 poussé (kaggle/sb_fon2 : FONGBE_INIT = state.pt du run précédent via kernel_sources, LR 6e-5, plan 2,5 h). Eren doit cocher HF_TOKEN. Fichier modèle actuel : out/sub_sbft (décodage en cours).
13/12 ~02h25 : sb_fon2 repoussé en v2 : plan LONG 8 h (LR 1e-4, warmup 300, reprise de sb_fon/model/state.pt). Si le v1 (2,5 h) est encore en file, l'annuler dans l'UI.
13/12 : fichier out/sub_sbft/submission.csv prêt (whettenr fine-tuné seul, glouton sans LM, val 0,1434 sur 400 phrases) : 9407 lignes, 0 vide, IDs = Test.csv. NON soumis (Eren soumet). Modèle non déclaré sur Zindi.
- 13/12 ~11h45 UTC : kernel fon2 terminé, fichier out/sub_sbft2/submission.csv prêt (greedy, val 0,1367). Finales inchangées : ThNzcoYp + u7kAbnfi (jamais 3kHg1P7w). Modèle whettenr non déclaré -> ne pas le choisir en final sans déclaration Zindi.
