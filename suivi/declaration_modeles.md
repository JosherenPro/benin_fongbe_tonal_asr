# Déclaration (version du 7/12 postée sur le chat Zindi ; ajout LSTM + 20 couches NON posté, décision d'Eren le 09/12)

Titre : Declaration of pre-trained models and resources – josheren

Following section 5 of the conventions ("Allowed resources"), I declare the resources used in my solution:

1. Pre-trained models (freely accessible, licences allowing commercial use, counted in the system size):
   - facebook/w2v-bert-2.0 (MIT) — https://huggingface.co/facebook/w2v-bert-2.0 — fine-tuned with a CTC head on characters (tones as separate NFD symbols).
   - (same w2v-BERT 2.0, truncated to its first 20 transformer layers, fine-tuned the same way — a smaller variant, not a different pre-trained model.)
   - omniASR-CTC-300M-v2 by Meta (Apache-2.0) — https://huggingface.co/hf-audio/omniasr-ctc-300m-v2 — fine-tuned with a CTC head on the same characters.
2. Training data: only the files provided by the organisers (Train_reliable, Train_religious, Train_uncertain with automatic filtering/weighting of the uncertain part, speed perturbation 0.9–1.1 and SpecAugment). The `recommended_validation=1` voices are held out. No manual annotation or correction.
3. Language model: a KenLM 4-gram on words, built only from the transcriptions of the provided training CSVs (validation texts excluded). Used for N-best re-scoring (pyctcdecode + rescoring). KenLM is open source (LGPL).
3b. Neural character LM: a small character-level LSTM (2 layers x 768) trained from scratch (no pre-trained weights) only on the transcriptions of the provided training CSVs (validation texts excluded). It is one extra feature in the N-best re-scoring, next to the KenLM.
4. Not used: any other Fongbe Bible text, any J'aime Ma Langue data beyond the provided files, any external Fongbe data, and the test audio (no training, fine-tuning or pseudo-labelling on it).
5. Final system: an ensemble of fine-tuned checkpoints of the models above (N-best re-scoring). The size and frugality of the delivered system will be reported at code review.
