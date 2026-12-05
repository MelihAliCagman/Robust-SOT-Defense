"""OTB eğitim ya da doğrulama bölmesinden güven modeli verisi çıkarır.

Her sekanstan iki tür kesit alınır:
  dogal   sekansın kendisi (en fazla --max_frames kare). Doğal kapanmalarda hangi karelerin örtülü
          olduğu bilinmez; etiket yalnızca takipçi kutusunun gerçek kutuyla örtüşmesine bakar.
  yapay   yeri bilinen yapay kapanmalı kesit (her tohum için bir tane); örtülü karelerin etiketi 0.
Test bölmesinden veri çıkarılmaz. Değerlendirmede kullanılan engel tohumlarından (0, 1, 2) farklı
olsun diye eğitim verisi tohumları 100'den başlar.

Kullanım:
    python scripts/dump_otb_features.py --split train --occlusion_seeds 100 101 102
    python scripts/dump_otb_features.py --split val --occlusion_seeds 100
Çıktı: datasets/features/otb_<bölme>.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.backbone import OpenCVTracker
from core.feature_data import FeatureSet, track_features
from evaluation.experiment import file_digest
from utils.otb_dataset import list_sequences, load_sequence, load_split
from utils.otb_occlusion import make_clip

EVALUATION_SEEDS = {0, 1, 2}  # run_benchmark ölçümlerinde kullanılan tohumlar


def extract_clip(frames, boxes, valid, tracker, hidden=None, observer=None):
    """Bir kesitin kare sütunları. boxes, valid: bütün kareler için (ilk kare dahil)."""
    gts = [box if good else None for box, good in zip(boxes.tolist(), valid)]
    features, y, ok, score = track_features(frames, boxes[0].tolist(), tracker, gts, hidden, observer)
    return {"features": features, "y": y, "ok": ok, "score": score, "usable": ok & valid[1:]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, choices=["train", "val"])
    parser.add_argument("--occlusion_seeds", type=int, nargs="*", default=[100])
    parser.add_argument("--max_frames", type=int, default=600, help="doğal kesit başına en fazla kare")
    parser.add_argument("--model", default="vit.onnx")
    parser.add_argument("--out", help="çıktı dosyası (varsayılan: datasets/features/otb_<bölme>.npz)")
    args = parser.parse_args()
    if EVALUATION_SEEDS & set(args.occlusion_seeds):
        parser.error(f"{sorted(EVALUATION_SEEDS)} tohumları değerlendirmeye ayrılmıştır")
    if not Path(args.model).is_file():
        raise SystemExit(f"Takipçi modeli bulunamadı: {args.model}")

    available = set(list_sequences())
    wanted = load_split(args.split)
    names = [n for n in wanted if n in available]
    missing = [n for n in wanted if n not in available]
    if missing:
        print(f"UYARI: indirilmemiş sekanslar atlanıyor: {' '.join(missing)}")

    items, clips = [], []
    new_tracker = lambda: OpenCVTracker("vit", args.model)  # noqa: E731
    for index, name in enumerate(names, 1):
        sequence = load_sequence(name)
        frames = sequence.load_frames(args.max_frames)
        count = len(frames)
        items.append(extract_clip(frames, sequence.boxes[:count], sequence.valid[:count], new_tracker()))
        clips.append({"sequence": name, "source": "dogal", "seed": None, "frames": count - 1})
        del frames
        for seed in args.occlusion_seeds:
            clip = make_clip(sequence, seed)
            if clip is None:
                continue
            items.append(extract_clip(clip.frames, clip.sequence.boxes, clip.sequence.valid, new_tracker(),
                                      clip.hidden))
            clips.append({"sequence": name, "source": "yapay", "seed": seed, "frames": len(clip.sequence) - 1,
                          "kind": clip.kind, "mode": clip.mode, "start": clip.start, "length": clip.length})
        mine = [item for item, info in zip(items, clips) if info["sequence"] == name]
        labels = np.concatenate([item["y"][item["usable"]] for item in mine])
        print(f"[{index}/{len(names)}] {name:14s} kare {len(labels):5d}  doğru oranı {labels.mean():.2f}", flush=True)

    info = {"split": args.split, "occlusion_seeds": args.occlusion_seeds, "max_frames": args.max_frames,
            "missing_sequences": missing, "tracker_model_sha256": file_digest(args.model)}
    data = FeatureSet.concatenate(items, clips, info)
    out = Path(args.out) if args.out else ROOT / "datasets" / "features" / f"otb_{args.split}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    data.save(out)
    print(f"kaydedildi: {out} | kesit {len(clips)}, kullanılabilir kare {int(data.usable.sum())}, "
          f"doğru oranı {data.y[data.usable].mean():.2f}")


if __name__ == "__main__":
    main()
