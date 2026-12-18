#!/usr/bin/env bash
# Entraînement Omni (ou w2v-BERT) sur Colab avec le CLI officiel (uv tool install google-colab-cli).
#
#   bash kaggle/colab_train.sh start     # VM GPU (réutilisée si elle existe), CSV + modèle Omni envoyés sur
#                                        # Drive s'ils manquent, puis entraînement lancé (ou repris) en arrière-plan
#   bash kaggle/colab_train.sh status    # fin du journal (sur Drive : survit à la VM)
#   bash kaggle/colab_train.sh fetch     # rapatrie model/ et train_report.json dans out/colab/
#   bash kaggle/colab_train.sh stop      # libère la VM
#
# Variables : GPU (T4 par défaut ; A100/L4/H100 = Colab Pro), ARCH (omni), STOP_H (10.6), CKPT_MIN (60).
# Tout l'état vit sur Drive dans MyDrive/fongbe/run : ckpt/ (≈ 3,6 Go pour Omni), model/, train.log.
# Une VM coupée en route : relancer `start`, la session reprend au dernier ckpt (au plus CKPT_MIN perdues).
# Drive met les anciens ckpt à la corbeille : la vider si le quota (15 Go gratuits) se remplit.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
S=fongbe GPU=${GPU:-T4} ARCH=${ARCH:-omni} STOP_H=${STOP_H:-10.6} CKPT_MIN=${CKPT_MIN:-60}
D=/content/drive/MyDrive/fongbe
BASE=out/omni_hf/omniASR-CTC-300M-v2
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

remote() { colab exec -s "$S" --timeout 0; }    # code Python lu sur l'entrée standard ; pas de délai (copies longues)

send() {   # $1 local -> $2 sur la VM, en morceaux de 32 Mo (le serveur répond 500 au-delà de ~80 Mo)
  local f=$1 dst=$2 p
  rm -f "$TMP"/part.*; split -b 32M -d -a 3 "$f" "$TMP/part."
  echo "import os, shutil; shutil.rmtree('/content/parts', ignore_errors=True); os.makedirs('/content/parts')" | remote
  for p in "$TMP"/part.*; do
    for try in 1 2 3; do   # colab upload renvoie 0 même en échec : on lit son message
      colab upload -s "$S" "$p" "/content/parts/$(basename "$p")" 2>&1 | grep -q "Uploaded" && break
      [ "$try" = 3 ] && { echo "échec de l'envoi de $p"; exit 1; }
    done
    echo -n "."
  done
  echo
  echo "import os, subprocess; subprocess.run('cat /content/parts/part.* > $dst && rm -rf /content/parts', shell=True, check=True); n = os.path.getsize('$dst'); print('SIZE_OK' if n == $(stat -c %s "$f") else f'SIZE_BAD {n}')" \
    | remote | grep -q SIZE_OK || { echo "taille incorrecte pour $dst"; exit 1; }
  rm -f "$TMP"/part.*
}

push_data() {   # CSV officiels (+ modèle Omni converti) vers Drive, s'ils n'y sont pas déjà
  local check="import os; ok = os.path.exists('$D/meta/Train_reliable.csv') and ('$ARCH' != 'omni' or os.path.exists('$D/omniASR-CTC-300M-v2/model.safetensors')); print('DATA_OK' if ok else 'DATA_MISSING')"
  if echo "$check" | remote | grep -q DATA_OK; then
    echo "données déjà sur Drive"; return
  fi
  tar -cf "$TMP/meta.tar" -C kaggle/dataset .
  send "$TMP/meta.tar" /content/meta.tar
  if [ "$ARCH" = omni ]; then
    tar -cf "$TMP/base.tar" -C "$(dirname $BASE)" "$(basename $BASE)"
    send "$TMP/base.tar" /content/base.tar
  fi
  remote <<PY
import os, subprocess
os.makedirs("$D/meta", exist_ok=True)
subprocess.run("tar -xf /content/meta.tar -C $D/meta", shell=True, check=True)
if os.path.exists("/content/base.tar"):
    subprocess.run("tar -xf /content/base.tar -C $D", shell=True, check=True)
print(sorted(os.listdir("$D")), sorted(os.listdir("$D/meta")))
PY
}

case "${1:-}" in
start)
  if colab sessions 2>/dev/null | grep -q "^\[$S\]"; then
    echo "VM '$S' existante réutilisée"
  else
    colab new -s "$S" --gpu "$GPU"
    colab drivemount -s "$S"
  fi
  push_data
  colab upload -s "$S" kaggle/fongbe_train.py /content/train.py
  remote <<PY
import os, subprocess
run = "$D/run"; os.makedirs(run, exist_ok=True)
resume = os.path.exists(run + "/ckpt/state.pt")
env = dict(os.environ, FONGBE_ARCH="$ARCH", FONGBE_META="$D/meta", FONGBE_BASE="$D/omniASR-CTC-300M-v2",
           FONGBE_WORK="/content/work", FONGBE_DATA="/content/data", FONGBE_SYNC=run,
           FONGBE_SESSION="2" if resume else "1", FONGBE_STOP_H="$STOP_H", FONGBE_CKPT_MIN="$CKPT_MIN")
if "$ARCH" != "omni":
    del env["FONGBE_BASE"]
if resume:
    env["FONGBE_RESUME"] = run + "/ckpt"
subprocess.run("pkill -f /content/train.py", shell=True)   # un seul entraînement à la fois
proc = subprocess.Popen(f"python -u /content/train.py >> {run}/train.log 2>&1", shell=True, env=env,
                        start_new_session=True)
print("entraînement lancé | reprise :", resume, flush=True)
# kernel occupé jusqu'à la fin : Colab gratuit retire une VM dont le kernel paraît inactif
import time
while proc.poll() is None:
    time.sleep(300)
    print(subprocess.run(f"tail -n 1 {run}/train.log", shell=True, capture_output=True, text=True).stdout.strip(), flush=True)
print("fin de l'entraînement, code", proc.returncode)
PY
  ;;
status)
  echo "!tail -n 25 $D/run/train.log; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv" | remote ;;
fetch)
  echo "!cd $D/run && tar -cf /content/result.tar model train_report.json" | remote
  mkdir -p out/colab
  colab download -s "$S" /content/result.tar "$TMP/result.tar"
  tar -xf "$TMP/result.tar" -C out/colab && ls out/colab ;;
stop)
  colab stop -s "$S" ;;
*)
  sed -n 2,13p "$0"; exit 1 ;;
esac
