"""Güven modelinin eğitim verisi: takipçi serbest koşarken kare başına özellik ve etiket.

Etiket 1: takipçi kutusu doğru (IoU >= CORRECT_IOU) VE hedef örtülü değil; aksi halde 0.
Veri kare başına saklanır; (K, 5) pencereler yüklerken kurulur, böylece K değiştirmek için
takipçiyi yeniden koşturmak gerekmez. Bir pencere yalnızca kendi kesitinin geçmişini görür.
"""
import json
from dataclasses import dataclass, field

import numpy as np

from core.features import frame_features, ncc_to_template, window
from utils.bbox_tools import iou

CORRECT_IOU = 0.5
COLUMNS = ("features", "y", "score", "ok", "usable", "clip")


def track_features(frames, init_box, tracker, gts=None, vis_label=None, observer=None):
    """Takipçiyi serbest koşturur. Kutular [x, y, w, h].

    gts: kare başına gerçek kutu ya da None (hedef görünmüyor).
    vis_label: kare başına 1 = örtülü, 0 = görünür.
    observer: verilirse her karede observer(kare, kutu, takipçi_başarılı_mı) çağrılır (örneğin kutunun görüntü
        özelliğini çıkarmak için); özellikleri ve etiketleri etkilemez.
    Döner: (özellikler (N, 4), y, takipçi_başarılı_mı, skor). N = kare sayısı - 1.
    """
    tracker.init(frames[0], init_box)
    x, y, w, h = [int(v) for v in init_box]
    x, y = max(0, x), max(0, y)  # gerçek veride kutu görüntü dışına taşabilir
    template = frames[0][y:y + h, x:x + w].copy()
    if not template.size:
        raise ValueError(f"İlk kutu görüntünün dışında: {init_box}")

    features, labels, tracked, scores = [], [], [], []
    previous, last_good = None, list(init_box)
    for t in range(1, len(frames)):
        ok, box, score = tracker.update(frames[t])
        box = box if ok else last_good
        if observer is not None:
            observer(frames[t], box, ok)
        ncc = ncc_to_template(frames[t], box, template) if ok and box[2] > 1 else -1.0
        features.append(frame_features(score, box, previous, ncc))
        previous = box
        if ok:
            last_good = box

        gt = gts[t] if gts is not None else None
        visible = gt is not None and (vis_label is None or vis_label[t] == 0)
        labels.append(int(iou(box, gt) >= CORRECT_IOU) if ok and visible else 0)
        tracked.append(ok)
        scores.append(score)
    return np.array(features), np.array(labels), np.array(tracked), np.array(scores)


def windows_for_clip(features, K=8):
    """(N, 4) özellik dizisi -> (N, K, 5); t. pencere yalnızca t ve öncesini içerir."""
    history = list(features)
    return np.stack([window(history[max(0, t + 1 - K):t + 1], K) for t in range(len(history))])


@dataclass
class FeatureSet:
    """Birden çok kesitin kare verisi.

    usable: eğitimde ve ölçümde kullanılabilecek kareler (takipçi kutu verdi ve gerçek kutu geçerli).
    clip: karenin ait olduğu kesitin numarası; clips[numara] o kesitin bilgisidir.
    """

    features: np.ndarray
    y: np.ndarray
    score: np.ndarray
    ok: np.ndarray
    usable: np.ndarray
    clip: np.ndarray
    clips: list = field(default_factory=list)
    info: dict = field(default_factory=dict)

    def windows(self, K=8):
        """Kullanılabilir karelerin (X, y, takipçi skoru, kesit numarası) dizileri. X: (N, K, 5).

        Pencere geçmişi kesitin bütün karelerinden kurulur (takip sırasındaki gibi), süzme sonra yapılır.
        """
        parts = [windows_for_clip(self.features[self.clip == number], K) for number in np.unique(self.clip)]
        X = np.concatenate(parts)  # kareler kesit sırasında saklandığı için sıra korunur
        keep = self.usable
        return X[keep], self.y[keep], self.score[keep], self.clip[keep]

    def save(self, path):
        meta = json.dumps({"clips": self.clips, "info": self.info}, ensure_ascii=False)
        np.savez_compressed(path, meta=np.array(meta), **{name: getattr(self, name) for name in COLUMNS})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            return cls(**{name: data[name] for name in COLUMNS}, clips=meta["clips"], info=meta["info"])

    @classmethod
    def concatenate(cls, items, clips, info):
        """items: kesit başına {sütun adı (clip hariç): dizi}; sıra clips ile aynıdır."""
        columns = {name: np.concatenate([item[name] for item in items]) for name in COLUMNS if name != "clip"}
        columns["clip"] = np.concatenate([np.full(len(item["y"]), i) for i, item in enumerate(items)])
        return cls(**columns, clips=clips, info=info)
