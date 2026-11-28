"""OTB100 veri okuyucu: sekans adı -> kare yolları ve her karenin gerçek kutusu.

Beklenen düzen (scripts/download_otb.py böyle açar):
    datasets/OTB100/sequences/<Klasör>/img/<numara>.jpg
    datasets/OTB100/sequences/<Klasör>/groundtruth_rect.txt   satır başına: x y genişlik yükseklik

Kare ile etiketin yanlış eşleşmesi hata vermeden bütün sonuçları bozar. Bu yüzden:
- k. etiket satırı, dosya numarasına değil SIRAYA göre k. kareye aittir
  (BlurCar1'in kareleri 0247.jpg'den başlar, ilk etiket yine ilk karenindir).
- Kare ve etiket sayısı uyuşmuyorsa yalnızca LABELED_RANGES'teki bilinen durumlar kabul edilir.
- 0 genişlik/yükseklikli satırlar silinmez, Sequence.valid içinde geçersiz işaretlenir.
  Değerlendirme bu kareleri saymamalıdır.

Koordinatlar dosyadaki gibi bırakılır (kaydırma yapılmaz).
"""
import json
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "datasets" / "OTB100" / "sequences"
SPLIT_FILE = Path(__file__).resolve().parent.parent / "configs" / "otb_split.json"

# Etiketi karelerin yalnızca bir bölümünü kapsayan sekanslar: (ilk kare, son kare), sıra 1'den başlar.
# Kaynak: resmî tracker_benchmark/datasets.html (arşiv kopyası); örnek karelerde gözle de doğrulandı.
LABELED_RANGES = {
    "David": (300, 770),
    "Football1": (1, 74),
    "Freeman3": (1, 460),
    "Freeman4": (1, 283),
}


@dataclass(frozen=True, eq=False)
class Sequence:
    """Tek hedefli bir takip görevi. frame_paths[i] karesinin gerçek kutusu boxes[i]'dir."""

    name: str
    frame_paths: tuple
    boxes: np.ndarray  # (kare sayısı, 4): [x, y, w, h]

    def __len__(self):
        return len(self.frame_paths)

    @property
    def valid(self):
        """Gerçek kutusu kullanılabilir olan kareler (bool dizisi)."""
        return (self.boxes[:, 2] > 0) & (self.boxes[:, 3] > 0)

    @property
    def init_box(self):
        """Takipçinin başlatılacağı kutu (ilk karenin gerçek kutusu)."""
        return self.boxes[0].tolist()

    def load_frames(self, max_frames=None):
        """BGR kare listesi. Uzun sekanslar çok bellek kullanır; gerektiğinde max_frames verin."""
        return [read_image(path) for path in self.frame_paths[:max_frames]]


def read_image(path):
    """cv2.imread Windows'ta Türkçe karakterli yolları açamadığı için dosya baytlarından okur."""
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Görüntü okunamadı: {path}")
    return image


def read_boxes(path):
    """Etiket dosyası -> (N, 4) dizi. Değerler virgül, sekme veya boşlukla ayrılmış olabilir."""
    rows = []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        values = re.split(r"[,\s]+", line.strip())
        if len(values) != 4:
            raise ValueError(f"{path}, satır {number}: 4 değer bekleniyordu, bulunan: {line!r}")
        rows.append([float(v) for v in values])
    return np.array(rows, dtype=float).reshape(-1, 4)


def _targets(root):
    """{hedef adı: (klasör, etiket dosyası)}. Boş etiket dosyaları atlanır.

    Bir klasörde birden çok dolu etiket dosyası varsa adlar "Jogging.1", "Jogging.2" olur.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"OTB klasörü yok: {root} (indirmek için: python scripts/download_otb.py)")
    targets = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        labels = [p for p in sorted(folder.glob("groundtruth_rect*.txt")) if p.read_text().strip()]
        for label in labels:
            suffix = label.stem[len("groundtruth_rect"):]  # "" veya ".1", ".2"
            name = folder.name + (suffix if len(labels) > 1 else "")
            targets[name] = (folder, label)
    return targets


def list_sequences(root=DEFAULT_ROOT):
    """Yüklenebilecek hedef adları."""
    return list(_targets(root))


def load_split(part, occlusion_only=False, path=SPLIT_FILE):
    """Sabit bölmedeki hedef adları. part: "train", "val" veya "test".

    Listede henüz indirilmemiş sekanslar olabilir; list_sequences() ile karşılaştırın.
    """
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    if part not in ("train", "val", "test"):
        raise KeyError(f"Bilinmeyen bölme: {part}")
    names = split[part]
    return [n for n in names if n in split["occlusion"]] if occlusion_only else names


def load_sequence(name, root=DEFAULT_ROOT):
    """Hedef adından Sequence üretir (kareler burada okunmaz, yalnızca yolları toplanır)."""
    targets = _targets(root)
    if name not in targets:
        raise KeyError(f"Bilinmeyen sekans: {name} (list_sequences() geçerli adları verir)")
    folder, label_file = targets[name]
    images = sorted((p for p in (folder / "img").glob("*.jpg") if p.stem.isdigit()),
                    key=lambda p: int(p.stem))
    boxes = read_boxes(label_file)

    if name in LABELED_RANGES:
        first, last = LABELED_RANGES[name]
        if last > len(images):
            raise ValueError(f"{name}: {last}. kareye kadar etiket bekleniyor, kare sayısı {len(images)}")
        images = images[first - 1:last]
    if len(images) != len(boxes):
        raise ValueError(f"{name}: kare sayısı {len(images)}, etiket satırı {len(boxes)}; eşleşme belirsiz")

    sequence = Sequence(name, tuple(images), boxes)
    if not sequence.valid[0]:
        raise ValueError(f"{name}: ilk karenin kutusu geçersiz, takipçi başlatılamaz")
    return sequence
