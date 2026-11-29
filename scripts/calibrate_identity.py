"""Kimlik yöntemlerini OTB'de karşılaştırır ve karar eşiklerini belirler (takipçi koşturulmaz).

Her sekansta referans ilk karedeki gerçek kutudur. Sekans boyunca eşit aralıklı karelerden:
    pozitif   gerçek hedef kutusu (aynı nesne)
    negatif   aynı karede, aynı boyutta, hedefle örtüşmeyen rastgele yakın bir kutu (arka plan ya da başka nesne)

Eğitimsiz yöntemlerin eşiği EĞİTİM sekanslarında seçilir: pozitiflerin en fazla REJECT_POSITIVES
kadarını reddeden değer. Eğitim sekanslarıyla ince ayarlanan "siam" için bu yanlış olur (gördüğü
videolarda benzerlikler şişer, eşik yeni videolara uymaz). Onun eşiği görmediği DOĞRULAMA
sekanslarında, doğru hedefleri ön eğitimli "resnet" ile aynı oranda kabul edecek biçimde seçilir.
Ayırt etme gücü (AUROC) ve eşiğin davranışı DOĞRULAMA sekanslarında raporlanır. Test kullanılmaz.
Doğal kapanmalı karelerde "gerçek kutu" engeli de içerebilir; sayılar bu gürültüyü taşır.

Kullanım: python scripts/calibrate_identity.py
Çıktı: experiments/ altında kayıt ve configs/identity_thresholds.json (var olanın üzerine yazılır)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.identity import METHODS, SIAMESE_WEIGHTS, build_identity
from evaluation.experiment import Experiment
from evaluation.plots import plot_roc
from utils.bbox_tools import iou
from utils.otb_dataset import list_sequences, load_sequence, load_split, read_image

THRESHOLD_FILE = Path(__file__).resolve().parents[1] / "configs" / "identity_thresholds.json"
FRAMES_PER_SEQUENCE = 20
REJECT_POSITIVES = 0.05       # eşik, eğitimdeki doğru hedeflerin en fazla bu kadarını reddeder
NEGATIVE_OFFSET = (0.8, 3.0)  # negatif kutunun merkez uzaklığı, hedef köşegeninin katı olarak


def negative_box(box, width, height, rng, attempts=50):
    """Hedefle örtüşmeyen, görüntü içinde, aynı boyutta yakın kutu; bulunamazsa None."""
    x, y, w, h = box
    diagonal = np.hypot(w, h)
    for _ in range(attempts):
        angle, distance = rng.uniform(0, 2 * np.pi), rng.uniform(*NEGATIVE_OFFSET) * diagonal
        candidate = [x + distance * np.cos(angle), y + distance * np.sin(angle), w, h]
        inside = (candidate[0] >= 0 and candidate[1] >= 0 and candidate[0] + w <= width
                  and candidate[1] + h <= height)
        if inside and iou(candidate, box) < 0.05:
            return candidate
    return None


def collect(part, models, seed):
    """Döner: (etiketler, {yöntem: benzerlikler}, sekans adları)."""
    rng = np.random.default_rng(seed)
    labels, names, scores = [], [], {m.name: [] for m in models}
    available = set(list_sequences())
    for name in [n for n in load_split(part) if n in available]:
        sequence = load_sequence(name)
        first = read_image(sequence.frame_paths[0])
        for model in models:
            model.set_reference(first, sequence.init_box)
        indices = np.flatnonzero(sequence.valid)[1:]
        for index in indices[np.linspace(0, len(indices) - 1, FRAMES_PER_SEQUENCE).astype(int)]:
            frame = read_image(sequence.frame_paths[index])
            box = sequence.boxes[index].tolist()
            other = negative_box(box, frame.shape[1], frame.shape[0], rng)
            for label, candidate in ((1, box), (0, other)):
                if candidate is None:
                    continue
                labels.append(label)
                names.append(name)
                for model in models:
                    scores[model.name].append(model.similarity(frame, candidate))
        print(f"  {part}: {name}", flush=True)
    return np.array(labels), {k: np.array(v) for k, v in scores.items()}, np.array(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_name", default="kimlik_kalibrasyonu")
    parser.add_argument("--log_dir")
    args = parser.parse_args()
    names = list(METHODS) + (["siam"] if SIAMESE_WEIGHTS.is_file() else [])  # eğitilmişse R2 de ölçülür
    models = [build_identity(name) for name in names]
    params = {"frames_per_sequence": FRAMES_PER_SEQUENCE, "reject_positives": REJECT_POSITIVES,
              "negative_offset": NEGATIVE_OFFSET, "methods": names}
    with Experiment(args.run_name, params, args.log_dir) as run:
        train_y, train_s, _ = collect("train", models, 0)
        val_y, val_s, val_names = collect("val", models, 1)
        rows, thresholds = [], {}
        for name in names:
            if name == "siam":  # "resnet" bu döngüde daha önce işlendi
                accepted = (val_s["resnet"][val_y == 1] >= thresholds["resnet"]).mean()
                threshold = float(np.quantile(val_s[name][val_y == 1], 1 - accepted))
            else:
                threshold = float(np.quantile(train_s[name][train_y == 1], REJECT_POSITIVES))
            thresholds[name] = threshold
            per_sequence = [roc_auc_score(val_y[val_names == s], val_s[name][val_names == s])
                            for s in np.unique(val_names) if len(set(val_y[val_names == s])) == 2]
            rows.append({
                "method": name, "threshold": threshold,
                "val_auroc": float(roc_auc_score(val_y, val_s[name])),
                "val_auroc_per_sequence": float(np.mean(per_sequence)),
                "val_accepted_positives": float((val_s[name][val_y == 1] >= threshold).mean()),
                "val_rejected_negatives": float((val_s[name][val_y == 0] < threshold).mean()),
            })
        run.log_table("identity", rows)
        run.log_metrics({"identity": {r["method"]: r for r in rows}, "train_pairs": len(train_y),
                         "val_pairs": len(val_y)})
        plot_roc(val_y, val_s, run.path("roc_val.png"))
        run.path("identity_thresholds.json").write_text(json.dumps(thresholds, indent=1) + "\n", encoding="utf-8")
        THRESHOLD_FILE.write_text(json.dumps(thresholds, indent=1) + "\n", encoding="utf-8")
        print(f"\n{'yöntem':8s} {'eşik':>7s} {'AUROC':>7s} {'sekans içi':>10s} | doğrulamada: doğru hedef kabul, yanlış aday ret")
        for r in rows:
            print(f"{r['method']:8s} {r['threshold']:7.3f} {r['val_auroc']:7.3f} {r['val_auroc_per_sequence']:10.3f} | "
                  f"{r['val_accepted_positives']:.1%}  {r['val_rejected_negatives']:.1%}")
        print(f"deney kaydı: {run.dir}")


if __name__ == "__main__":
    main()
