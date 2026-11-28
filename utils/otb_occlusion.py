"""Gerçek OTB karelerine, yeri ve zamanı bilinen yapay kapanma.

Her sekanstan bir kesit alınır: başlangıç -> bir kapanma -> TAIL_FRAMES kadar devam. Kapanmanın
zamanı, süresi ve türü sekans adı ile tohumdan türetilir; aynı (ad, tohum) her zaman aynı kesiti
verir, böylece bütün yöntemler aynı sınavı görür.

Dikkat: engel gerçek bir cisim değildir (dokulu yama, gürültü ya da duman). Gerçek kapanmanın
yerini tutmaz; hangi karelerin kapalı olduğunu bildiğimiz için geri bulmayı ölçmeye yarar.
Sekanstaki doğal kapanmalar etiketlerde yer almaz.
"""
import hashlib
from dataclasses import dataclass, replace

import numpy as np

from utils.synthetic_occlusion import KINDS, MODES, alpha_for, apply_occlusion

START_RANGE = (40, 100)    # kapanmanın başlayabileceği kareler
LENGTH_RANGE = (15, 45)    # kapanma süresi (kare)
TAIL_FRAMES = 60           # kapanmadan sonra kesitte kalan kare sayısı
MIN_START = 20             # takipçinin hedefi tanıması için en az bu kadar açık kare
MIN_TAIL = 30              # geri bulmayı görmek için en az bu kadar kare
MIN_HIDDEN = 10            # bundan az kare örtülüyorsa engel hedefle birlikte hareket ettirilir


@dataclass(frozen=True, eq=False)
class OccludedClip:
    sequence: object        # kesitin Sequence'i (kare yolları ve gerçek kutular)
    frames: list            # engel basılmış BGR kareler
    hidden: np.ndarray      # kare başına 1 = hedef örtülü
    start: int
    length: int
    kind: str
    mode: str


def plan_occlusion(name, total, seed=0):
    """(başlangıç, süre, tür, kip). Sekans çok kısaysa None."""
    digest = hashlib.sha256(f"{name}|{seed}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    length = int(rng.integers(LENGTH_RANGE[0], LENGTH_RANGE[1] + 1))
    kind, mode = str(rng.choice(KINDS)), str(rng.choice(MODES))
    latest = min(START_RANGE[1], total - length - MIN_TAIL)
    if latest < MIN_START:
        return None
    earliest = min(START_RANGE[0], latest)
    return int(rng.integers(earliest, latest + 1)), length, kind, mode


def make_clip(sequence, seed=0):
    """Sequence -> OccludedClip; sekans çok kısaysa None. Yalnızca kesitteki kareler okunur."""
    plan = plan_occlusion(sequence.name, len(sequence), seed)
    if plan is None:
        return None
    start, length, kind, mode = plan
    end = min(len(sequence), start + length + TAIL_FRAMES)
    part = replace(sequence, frame_paths=sequence.frame_paths[:end], boxes=sequence.boxes[:end])
    clean = part.load_frames()
    boxes = part.boxes.tolist()

    def occlude(how):
        return apply_occlusion(clean, boxes, start, length, kind, how, seed, alpha=alpha_for(kind))

    frames, hidden = occlude(mode)
    if sum(hidden) < MIN_HIDDEN and mode != "follow":  # hedef sabit yamanın altından kaçmış
        mode = "follow"
        frames, hidden = occlude(mode)
    return OccludedClip(part, frames, np.array(hidden), start, length, kind, mode)
