"""Elle etiketlenen videoların etiket dosyası.

Kullanıcı yalnızca bazı kareleri işaretler ("anahtar kare"): ya hedefin kutusu ya da "gizli".
Diğer kareler şöyle doldurulur:
- iki kutu arasındaki kareler: doğrusal ara değer,
- "gizli" işaretinden sonraki ilk kutuya (ya da videonun sonuna) kadar: gizli,
- kalan her yer (ilk işaretten önce, son kutudan sonra, kutu ile "gizli" arası): ETİKETSİZ.
Etiketsiz ve gizli kareler ölçümde sayılmaz; tahminle doldurulmaz.
"""
import json
import os
from pathlib import Path

import numpy as np

LABELED, HIDDEN, EMPTY = "kutu", "gizli", "bos"


def resolve(keyframes, total):
    """keyframes: {kare: [x, y, w, h] ya da None (gizli)}.

    Döner: (kutular (N, 4), durumlar listesi). Kutusu olmayan karelerin satırı sıfırdır.
    """
    boxes = np.zeros((total, 4))
    states = [EMPTY] * total
    marks = sorted(keyframes)
    for position, frame in enumerate(marks):
        value = keyframes[frame]
        following = marks[position + 1] if position + 1 < len(marks) else None
        if value is None:
            end = following if following is not None else total
            for i in range(frame, end):
                states[i] = HIDDEN
            continue
        boxes[frame], states[frame] = value, LABELED
        if following is not None and keyframes[following] is not None:
            start, stop = np.array(value, float), np.array(keyframes[following], float)
            for i in range(frame + 1, following):
                weight = (i - frame) / (following - frame)
                boxes[i], states[i] = (1 - weight) * start + weight * stop, LABELED
    return boxes, states


def save_labels(path, video_name, total, keyframes):
    """Önce geçici dosyaya yazar: yarıda kesilirse eski etiketler bozulmaz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {"video": video_name, "frames": total,
                "keyframes": {str(k): keyframes[k] for k in sorted(keyframes)}}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def load_labels(path):
    """Döner: (video adı, kare sayısı, anahtar kareler)."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    keyframes = {int(k): v for k, v in document["keyframes"].items()}
    return document["video"], int(document["frames"]), keyframes
