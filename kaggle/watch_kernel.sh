#!/usr/bin/env bash
# Usage : kaggle/watch_kernel.sh <kernel> <dossier sortie> : tente de récupérer model/ toutes les 15 min (max 14 h)
cd "$(dirname "$0")/.."
for i in $(seq 1 56); do
  kaggle kernels output "$1" -p "$2" --file-pattern '^model/' >/dev/null 2>&1
  if [ -s "$2/model/model.safetensors" ] && [ -s "$2/model/vocab.json" ]; then echo PRET; exit 0; fi
  sleep 900
done; echo DELAI; exit 1
