"""Elle etiketlediğiniz videoda yöntemleri ölçer; istenirse yan yana video üretir.

Kullanım:
    python scripts/eval_labeled.py videos/geminiCreated/T1_01.mp4
    python scripts/eval_labeled.py VIDEO --methods takipci "esik:0.3,surdur,kimlik=resnet,olcek" --save_video

Takipçi, ilk etiketli kutunun karesinden ve o kutuyla başlatılır. AUC ve P@20 yalnızca "kutu" durumundaki
karelerde hesaplanır. Aşağıdaki üç ölçü için videoda "gizli" işaretlenmiş kareler gerekir:
  dönüş gecikmesi  hedef yeniden göründükten kaç kare sonra kutu 5 kare art arda IoU > 0,5 olmaya başlıyor
  geri bulma       göründükten sonraki 10 kare içinde IoU > 0,5 olan kare var mı (hedef yavaş çıkarsa
                   bu süre yetmeyebilir)
  sonrası AUC      son gizli kareden sonraki karelerin AUC'si
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.backbone import OpenCVTracker
from core.identity import default_identity_name
from evaluation import benchmark
from evaluation.experiment import Experiment
from scripts.run_benchmark import load_identities
from scripts.run_video import write_video
from utils.otb_dataset import Sequence
from utils.video_io import read_frames
from utils.video_labels import HIDDEN, LABELED, load_labels, resolve

DEFAULT_METHODS = ["takipci", f"esik:0.3,surdur,kimlik={default_identity_name()},olcek"]  # varsayılan sistem


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("--labels")
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, help=benchmark.METHOD_HELP)
    parser.add_argument("--identity_thresholds", default=ROOT / "configs" / "identity_thresholds.json")
    parser.add_argument("--model", default="vit.onnx")
    parser.add_argument("--save_video", action="store_true", help="her yöntem için takipçiyle yan yana video")
    parser.add_argument("--log_dir")
    args = parser.parse_args(argv)

    video = Path(args.video)
    label_path = Path(args.labels) if args.labels else ROOT / "videos" / "labels" / f"{video.stem}.json"
    if not label_path.exists():
        raise SystemExit(f"Etiket dosyası yok: {label_path}\nÖnce: python scripts/label_video.py {video}")
    _, total, keyframes = load_labels(label_path)
    frames = read_frames(str(video))
    if total != len(frames):
        raise SystemExit(f"Etiket dosyası {total} kare için, video {len(frames)} kare")
    boxes, states = resolve(keyframes, total)
    if LABELED not in states:
        raise SystemExit("Etiket dosyasında hiç kutu yok")
    start = states.index(LABELED)
    frames, boxes, states = frames[start:], boxes[start:], states[start:]
    boxes = np.where(np.array([s == LABELED for s in states])[:, None], boxes, 0.0)
    sequence = Sequence(video.stem, tuple(range(len(frames))), boxes)
    hidden = np.array([int(s == HIDDEN) for s in states])

    identities = load_identities(args.methods, args.identity_thresholds)
    methods = [benchmark.parse_method(s, identities=identities) for s in dict.fromkeys(args.methods)]
    params = {"methods": [m.name for m in methods], "start_frame": start, "labeled": states.count(LABELED),
              "hidden": states.count(HIDDEN)}
    with Experiment(f"etiketli_{video.stem}", params, args.log_dir) as run:
        run.add_input("video", video)
        run.add_input("labels", label_path)
        outputs = benchmark.run_sequence(sequence, frames, methods, lambda: OpenCVTracker("vit", args.model))
        rows, _ = benchmark.sequence_rows(sequence, outputs, bool(hidden.any()), hidden if hidden.any() else None)
        run.log_table("results", rows)
        print(f"{video.name}: başlangıç karesi {start + 1}, kutulu {params['labeled']}, gizli {params['hidden']}")
        for row in rows:
            extra = ""
            if "recovery" in row:
                settled = ("dönemedi" if row["reacquired"] == 0 else
                           f"{row['reacquire_delay']:.0f} kare" + ("" if row["reacquired"] == 1 else f" ({row['reacquired']:.0%})"))
                extra = (f" | dönüş gecikmesi {settled}  geri bulma {row['recovery']:.2f}  "
                         f"sonrası AUC {row['after_success_auc']:.3f}")
            print(f"  {row['method']:42s} AUC {row['success_auc']:.3f}  P@20 {row['precision20']:.3f}{extra}")
        if args.save_video:
            if "takipci" not in outputs:
                raise SystemExit("--save_video için yöntemler arasında 'takipci' olmalı")
            as_results = lambda o: [{"box": b.tolist(), "score": float(s), "state": int(k)}  # noqa: E731
                                    for b, s, k in zip(o["boxes"], o["scores"], o["occluded"])]
            for name, output in outputs.items():
                if name == "takipci":
                    continue
                safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in name)
                path = run.path(f"{video.stem}_{safe}_side_by_side.mp4")
                write_video(str(path), frames, as_results(outputs["takipci"]), as_results(output))
                print(f"  video: {path}")
        print(f"deney kaydı: {run.dir}")


if __name__ == "__main__":
    main()
