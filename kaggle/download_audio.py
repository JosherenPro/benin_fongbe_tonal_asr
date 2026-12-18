#!/usr/bin/env python
"""Audio d'entraînement en local : les 20 archives converties en FLAC dans data/ (reprend là où il s'est arrêté).

    python kaggle/download_audio.py      # généré depuis fongbe_train.py (ARCHIVES, convert_archive)
"""
import io, tarfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import soundfile as sf
DATA = Path("data"); AUDIO_BASE = "https://storage.googleapis.com/fongbe"
ARCHIVES = {
    "reliable": [f"audio_train_reliable_{i:03d}.tar" for i in range(6)],
    "religious": [f"audio_train_religious_{i:03d}.tar" for i in range(3)],
    "uncertain": [f"audio_train_uncertain_{i:03d}.tar" for i in range(11)],
}


def convert_archive(archive: str) -> None:
    marker = DATA / f"{archive}.done"
    if marker.exists():
        return
    for attempt in range(1, 4):
        try:
            started, n = time.time(), 0
            request = urllib.request.Request(f"{AUDIO_BASE}/{archive}", headers={"User-Agent": "kaggle-fongbe-asr"})
            with urllib.request.urlopen(request, timeout=120) as response, \
                    tarfile.open(fileobj=response, mode="r|") as tar:
                for member in tar:
                    parts = Path(member.name).parts
                    if not member.isfile() or not member.name.endswith(".wav"):
                        continue
                    if member.name.startswith("/") or ".." in parts:
                        raise ValueError(f"chemin suspect dans {archive}: {member.name}")
                    audio, sr = sf.read(io.BytesIO(tar.extractfile(member).read()), dtype="int16")
                    dest = DATA / Path(member.name).with_suffix(".flac")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(dest, audio, sr, format="FLAC", subtype="PCM_16")
                    n += 1
            marker.touch()
            print(f"  {archive}: {n} fichiers en {time.time() - started:.0f} s", flush=True)
            return
        except Exception as error:  # réseau, archive tronquée : on recommence l'archive
            print(f"  {archive}: échec essai {attempt}/3 ({error!r})", flush=True)
            time.sleep(15)
    raise RuntimeError(f"téléchargement impossible : {archive}")


with ThreadPoolExecutor(max_workers=3) as ex:
    list(ex.map(convert_archive, sum(ARCHIVES.values(), [])))
print("audio train prêt", flush=True)

