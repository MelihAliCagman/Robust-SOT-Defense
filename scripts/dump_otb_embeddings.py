"""Güven modelinin verisindeki her karenin takipçi kutusundan donuk ResNet18 özelliği çıkarır (G5 ve G6 için).

Mevcut datasets/features/otb_<bölme>.npz dosyasındaki kesitlerin AYNISI yeniden koşturulur (aynı sekans sırası,
aynı engel tohumları, aynı en fazla kare). Her kesitte takipçi özelliklerinin kayıtlı özelliklerle bire bir
aynı çıktığı denetlenir; aynı çıkmazsa durur. Böylece embed dizisinin satırları otb_<bölme>.npz ile hizalıdır.

Kullanım:
    python scripts/dump_otb_embeddings.py --split val
    python scripts/dump_otb_embeddings.py --split train
    python scripts/dump_otb_embeddings.py --split val --max_sequences 2     (yalnızca hizalama denetimi, kaydetmez)
Çıktı: datasets/features/otb_<bölme>_embed.npz  (embed: (N, 512) float16; geçersiz kutuda sıfır)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.backbone import OpenCVTracker
from core.feature_data import FeatureSet
from core.identity import build_identity, crop_box
from scripts.dump_otb_features import extract_clip
from utils.otb_dataset import list_sequences, load_sequence, load_split
from utils.otb_occlusion import make_clip

EMBED_DIM = 512


class Embedder:
    """Takipçi kutusunun içindeki görüntünün hazır ResNet18 özelliği (birim uzunlukta)."""

    def __init__(self):
        self.model = build_identity("resnet")
        self.rows = []

    def __call__(self, frame, box, ok):
        patch = crop_box(frame, box) if ok else None
        self.rows.append(np.zeros(EMBED_DIM, np.float16) if patch is None
                         else self.model.describe(patch).cpu().numpy().astype(np.float16))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, choices=["train", "val"])
    parser.add_argument("--model", default="vit.onnx")
    parser.add_argument("--max_sequences", type=int, help="yalnızca ilk N sekans (hizalama denetimi; kaydedilmez)")
    parser.add_argument("--out")
    args = parser.parse_args()

    saved_path = ROOT / "datasets" / "features" / f"otb_{args.split}.npz"
    saved = FeatureSet.load(saved_path)
    info = saved.info
    available = set(list_sequences())
    names = [n for n in load_split(args.split) if n in available]
    if args.max_sequences:
        names = names[:args.max_sequences]
    embedder = Embedder()
    new_tracker = lambda: OpenCVTracker("vit", args.model)  # noqa: E731
    parts, clip_index = [], 0
    for position, name in enumerate(names, 1):
        sequence = load_sequence(name)
        frames = sequence.load_frames(info["max_frames"])
        count = len(frames)
        runs = [(frames, sequence.boxes[:count], sequence.valid[:count], None, "dogal", None)]
        for seed in info["occlusion_seeds"]:
            clip = make_clip(sequence, seed)
            if clip is not None:
                runs.append((clip.frames, clip.sequence.boxes, clip.sequence.valid, clip.hidden, "yapay", seed))
        for clip_frames, boxes, valid, hidden, source, seed in runs:
            before = len(embedder.rows)
            item = extract_clip(clip_frames, boxes, valid, new_tracker(), hidden, observer=embedder)
            expected = saved.clips[clip_index]
            if (expected["sequence"], expected["source"], expected["seed"]) != (name, source, seed):
                raise SystemExit(f"Kesit sırası uyuşmuyor: {expected} <-> {(name, source, seed)}")
            if not np.array_equal(item["features"], saved.features[saved.clip == clip_index]):
                raise SystemExit(f"{name} ({source}, tohum {seed}): takipçi özellikleri kayıtlı veriyle aynı değil; "
                                 "hizalama bozulur, durduruldu")
            assert len(embedder.rows) - before == len(item["y"])
            parts.append(len(item["y"]))
            clip_index += 1
        print(f"[{position}/{len(names)}] {name:14s} kesit {len(runs)}, kare {sum(parts[-len(runs):])}", flush=True)
        del frames

    embed = np.stack(embedder.rows)
    if args.max_sequences and not args.out:
        print(f"hizalama denetimi geçti: {clip_index} kesit, {len(embed)} kare (kaydedilmedi)")
        return
    if len(embed) != len(saved.y):
        raise SystemExit(f"Satır sayısı uyuşmuyor: {len(embed)} <-> {len(saved.y)}")
    out = Path(args.out) if args.out else ROOT / "datasets" / "features" / f"otb_{args.split}_embed.npz"
    np.savez_compressed(out, embed=embed)
    print(f"kaydedildi: {out} ({len(embed)} kare, {embed.shape[1]} boyut)")


if __name__ == "__main__":
    main()
