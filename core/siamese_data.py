"""Kimlik ağının eşleştirme verisi: OTB gerçek kutularından hedef ve "hedef olmayan" kırpıntılar.

Her örnek bir sekanstan gelir:
    pozitif   hedefin bir karedeki kırpıntısı (kutu hafifçe kaydırılıp ölçeklenmiş hali de)
    negatif   "arka plan": aynı karede hedefle örtüşmeyen yakın bir kutu
              "engel":     hedefin üstüne yapay engel basılmış kutu (hedef görünmüyor)
Farklı sekans gruplarının pozitifleri de birbirinin negatifidir (eğitim sırasında kullanılır).
Takipte yanılınan şeyler çoğunlukla arka plan ve engel olduğu için bu iki tür özellikle eklenir.
"""
from dataclasses import dataclass

import numpy as np

from core.identity import EMBED_SIZE, crop_box, square_image
from utils.bbox_tools import iou
from utils.otb_dataset import read_image
from utils.synthetic_occlusion import KINDS, alpha_for, apply_occlusion

BOX_SHIFT = 0.08          # pozitif kırpıntıda merkez kaydırması (kutu boyunun oranı)
BOX_SCALE = 0.12          # pozitif kırpıntıda boyut değişimi (oran)
NEGATIVE_OFFSET = (0.8, 3.0)
MAX_NEGATIVE_IOU = 0.1


def jitter_box(box, rng):
    """Takipteki hizalama hatasını taklit eden küçük kaydırma ve ölçekleme."""
    x, y, w, h = box
    scale_w, scale_h = 1 + rng.uniform(-BOX_SCALE, BOX_SCALE, 2)
    cx = x + w / 2 + rng.uniform(-BOX_SHIFT, BOX_SHIFT) * w
    cy = y + h / 2 + rng.uniform(-BOX_SHIFT, BOX_SHIFT) * h
    return [cx - w * scale_w / 2, cy - h * scale_h / 2, w * scale_w, h * scale_h]


def background_box(box, width, height, rng, attempts=50):
    """Hedefle örtüşmeyen, görüntü içinde, benzer boyutta yakın kutu; bulunamazsa None."""
    x, y, w, h = box
    diagonal = np.hypot(w, h)
    for _ in range(attempts):
        angle, distance = rng.uniform(0, 2 * np.pi), rng.uniform(*NEGATIVE_OFFSET) * diagonal
        size = rng.uniform(0.8, 1.25)
        candidate = [x + distance * np.cos(angle), y + distance * np.sin(angle), w * size, h * size]
        inside = (candidate[0] >= 0 and candidate[1] >= 0 and candidate[0] + candidate[2] <= width
                  and candidate[1] + candidate[3] <= height)
        if inside and iou(candidate, box) < MAX_NEGATIVE_IOU:
            return candidate
    return None


def occluded_patch(frame, box, rng):
    """Hedefin üstüne tam örten yapay engel basılmış karede hedef kutusunun içi."""
    kind = str(rng.choice(KINDS))
    frames, _ = apply_occlusion([frame], [box], 0, 1, kind, "follow", int(rng.integers(1 << 30)),
                                alpha=alpha_for(kind))
    return crop_box(frames[0], box)


@dataclass
class PairData:
    """images: (N, S, S, 3) uint8 RGB. is_target: hedef mi. sequence: sekans numarası."""

    images: np.ndarray
    is_target: np.ndarray
    sequence: np.ndarray
    reference: np.ndarray  # sekans numarasına göre ilk karedeki temiz hedefin görüntü sırası
    names: list


def build_pair_data(sequences, frames_per_sequence=40, jitters=3, backgrounds=3, occluders=1, seed=0,
                    log=None):
    """sequences: utils.otb_dataset.Sequence listesi."""
    rng = np.random.default_rng(seed)
    images, targets, owners, reference = [], [], [], []

    def add(patch, is_target, number):
        if patch is not None:
            images.append(square_image(patch, EMBED_SIZE))
            targets.append(is_target)
            owners.append(number)

    for number, sequence in enumerate(sequences):
        first = read_image(sequence.frame_paths[0])
        reference.append(len(images))
        add(crop_box(first, sequence.init_box), True, number)
        if len(images) == reference[-1]:
            raise ValueError(f"{sequence.name}: ilk kutu görüntünün dışında")
        valid = np.flatnonzero(sequence.valid)[1:]
        for index in valid[np.linspace(0, len(valid) - 1, min(frames_per_sequence, len(valid))).astype(int)]:
            frame = read_image(sequence.frame_paths[index])
            box = sequence.boxes[index].tolist()
            add(crop_box(frame, box), True, number)
            for _ in range(jitters - 1):
                add(crop_box(frame, jitter_box(box, rng)), True, number)
            for _ in range(backgrounds):
                other = background_box(box, frame.shape[1], frame.shape[0], rng)
                add(None if other is None else crop_box(frame, other), False, number)
            if occluders and rng.random() < occluders:
                add(occluded_patch(frame, box, rng), False, number)
        if log:
            log(sequence.name)
    return PairData(np.stack(images), np.array(targets), np.array(owners), np.array(reference),
                    [s.name for s in sequences])
