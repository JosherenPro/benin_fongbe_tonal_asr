#!/bin/bash
# télécharge + extrait chaque archive en flux (pas de tar stocké ; .done = reprise)
cd "$(dirname "$0")/data"
curl -s https://storage.googleapis.com/fongbe/ | grep -o '<Key>[^<]*' | sed 's/<Key>//' | while read f; do
  [ -f "$f.done" ] && continue
  curl -sf --retry 5 "https://storage.googleapis.com/fongbe/$f" | tar -x && touch "$f.done" && echo "ok $f" || echo "FAIL $f"
done
