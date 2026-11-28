"""Takipçiyi sentetik videolarda serbest koşturup kare başına özellik ve etiket kaydeder.

Etiket 1: takipçi kutusu doğru (IoU >= 0.5) VE hedef görünür; aksi halde 0.
Kullanım: python scripts/dump_features.py vit.onnx 70 feats_synth.npz
Takipçiyi koşturmak pahalı adımdır; bir kez yapılır, eğitim kayıtlı dosyadan yürür.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.backbone import OpenCVTracker
from core.feature_data import track_features, windows_for_clip
from utils.synthetic_occlusion import KINDS, MODES, alpha_for, apply_occlusion
from utils.synthetic_scenes import make_scene

FIRST_SCENE_SEED = 1000  # karşılaştırma betiğinin tohumlarıyla (5000+) çakışmaz


def extract(frames, init_box, tracker, gts=None, vis_label=None, K=8):
    """Bir videonun pencereli verisi (kurallar: core.feature_data.track_features).

    Döner: X (N, K, 5), y, takipçi_başarılı_mı, skor. N = kare sayısı - 1.
    """
    features, labels, tracked, scores = track_features(frames, init_box, tracker, gts, vis_label)
    return windows_for_clip(features, K), labels, tracked, scores


def main():
    parser = argparse.ArgumentParser(description="Güven modeli için sentetik eğitim verisi üretir.")
    parser.add_argument("model", help="vit.onnx dosyasının yolu")
    parser.add_argument("num_videos", type=int)
    parser.add_argument("output", help="çıktı .npz dosyası")
    args = parser.parse_args()

    columns = {"X": [], "y": [], "ok": [], "score": [], "vid": []}
    rng = np.random.default_rng(123)
    for video in range(args.num_videos):
        frames, gts = make_scene(FIRST_SCENE_SEED + video)
        # rng çağrı sırası veriyi belirler: tür, kip, süre, başlangıç
        kind = str(rng.choice(KINDS))
        mode = str(rng.choice(MODES))
        length = int(rng.integers(8, 45))
        start = int(rng.integers(30, 90))
        frames, occluded = apply_occlusion(frames, gts, start, length, kind, mode, video, alpha=alpha_for(kind))

        X, y, ok, score = extract(frames, gts[0], OpenCVTracker("vit", args.model), gts, occluded)
        for key, value in zip(columns, (X, y, ok, score, np.full(len(y), video))):
            columns[key].append(value)
        if video % 10 == 0:
            print("video", video, "poz oranı", y.mean().round(2), flush=True)

    np.savez(args.output, **{key: np.concatenate(values) for key, values in columns.items()})
    print("kaydedildi", args.output)


if __name__ == "__main__":
    main()
