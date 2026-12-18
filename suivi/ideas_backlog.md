# Idées à tester (status : todo / running / done / dropped)

| id | Idée | Gain espéré | Coût / risque | Priorité | Status | Résultat |
|----|------|-------------|---------------|----------|--------|----------|
| I-01 | Modèle Omni (omni_local) puis ensemble avec w2v-BERT | diversité | 6000 pas locaux | high | running | - |
| I-02 | Ensemble de sorties (`kaggle/ensemble.py`, ROVER) w2v-BERT + Omni | moyen | inférence ×2, vérifier RTF ≤ 1 | high | todo | - |
| I-03 | Re-régler α/β du LM avec `zindi_score` sur le dernier modèle | faible | peu coûteux | medium | todo | - |
| I-04 | Demander aux organisateurs si les pseudo-labels test sont autorisés | sécurise 0.0878 | aucun | high | done | NON (staff 03/12, fil 36776) : 3kHg1P7w exclu de la sélection |
| I-10 | Rescoring N-best par petit LM neuronal (char/syllabes) sans val, CV 2 plis sur val complète (oracle N-best 0.0668 vs 0.1068) | 0 à -0.002 public | ~3 h local | high | todo | analyse 07/12 : n-grams (ordre, char LM, beam, a/b) tous nuls |
| I-11 | Vérifier si ens6/ens7 ont été décodés avec LM --with-val ; sinon redécoder (lmplz à recompiler : binaires disparus) | -0.0003 à -0.001 | 1-2 h | medium | dropped | - |
| I-12 | Run w2v-BERT diversifié (20 couches, uncertain filtré par c4s2) si quota T4 dispo J1-J2 | 0 à -0.002 | 10 h T4 | medium | running | gain supposé |
| I-13 | MBR top-10 sur l'ensemble, validé hors réglage | 0 à -0.0003 | 30 min CPU | low | dropped | -0.0005 sur 800 phr. |
| I-14 | Dropped : modèle de tons textuel (+0.0002 à +0.013), routage religieux vers Omni (Omni 0.0725 vs c4s2 0.042 sur JDG), post-traitement des nombres | - | - | - | dropped | analyse 07/12 |
