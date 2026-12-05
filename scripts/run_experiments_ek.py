"""Eğitim deneyleri E7, E8 ve E12 (Ders 4 ve 6), K1 MLP üzerinde. run_experiments.py'nin devamıdır.

E7  Aktivasyon (relu, tanh, sigmoid, gelu) ve ağırlık başlatma (PyTorch varsayılanı, He, Xavier, küçük N(0, 0,01),
    hepsi sıfır). Hepsi sıfır başlatma simetri sorununu gösterir: bütün nöronlar aynı gradyanı alır.
E8  Normalizasyon: yok, yığın normalizasyonu (batch norm), katman normalizasyonu (layer norm).
E12 Sınıf dengesizliği: düz cross-entropy, sınıf ağırlıklı cross-entropy, focal kayıp (gamma 2). Doğrulama kaybı
    her zaman düz cross-entropy'dir, yani ağırlıklı ve focal eğitimler olasılıkları kaydırdığı için bu sütunda
    doğal olarak kötü görünebilir; asıl ölçüler AUROC ve yakalanan hata oranıdır.
Taban ayar E3'te seçilendir (AdamW, lr 5,9e-5, weight decay 0,097, batch 512); 3 tohum. Bunlar AÇIKLAYICI deneylerdir:
bir değişken tabandan iyi çıksa bile fark tohumlar arası değişimin (standart sapma) iki katından küçükse "fark yok"
yazılır ve varsayılan model değişmez.

Kullanım:
    python scripts/run_experiments_ek.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.feature_data import FeatureSet
from core.torch_trainer import TorchConfidenceModel
from evaluation.experiment import Experiment
from scripts.train_visual_confidence import caught_errors

BASE = {"optimizer": "adamw", "lr": 5.9e-5, "weight_decay": 0.097, "batch_size": 512, "max_epochs": 60,
        "patience": 10}
GROUPS = {
    "E7a aktivasyon": {f"aktivasyon={a}": {"model_options": {"activation": a}} for a in ("relu", "tanh", "sigmoid", "gelu")},
    "E7b başlatma": {f"başlatma={i}": {"model_options": {"init": i}} for i in ("default", "he", "xavier", "small", "zeros")},
    "E8 normalizasyon": {f"normalizasyon={n}": {"model_options": {"norm": n}} for n in ("none", "batch", "layer")},
    "E12 kayıp": {"kayıp=ce": {"loss": "ce"}, "kayıp=weighted": {"loss": "weighted"},
                  "kayıp=focal (gamma 2)": {"loss": "focal", "focal_gamma": 2.0}},
}
BASELINE_NAMES = {"aktivasyon=relu", "başlatma=default", "normalizasyon=none", "kayıp=ce"}  # hepsi aynı taban eğitimi


def train(config, data, seed):
    X, y, X_val, y_val = data
    model = TorchConfidenceModel(seed=seed, **{**BASE, **config})
    try:
        model.fit(X, y, X_val, y_val)
    except FloatingPointError:
        return {"val_loss": float("inf"), "auroc": float("nan"), "caught": float("nan"), "best_epoch": 0,
                "epochs": len(model.history), "grad_norm": float("nan")}
    p = model.predict_proba(X_val)
    best = model.history[model.best_epoch - 1]
    return {"val_loss": best["val_loss"], "auroc": float(roc_auc_score(y_val, p)), "caught": caught_errors(y_val, p),
            "best_epoch": model.best_epoch, "epochs": len(model.history), "grad_norm": best["grad_norm"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", default=str(ROOT / "datasets/features/otb_train.npz"))
    parser.add_argument("--val", default=str(ROOT / "datasets/features/otb_val.npz"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--run_name", default="e7_e8_e12")
    parser.add_argument("--log_dir")
    args = parser.parse_args()
    train_set, val_set = FeatureSet.load(args.train), FeatureSet.load(args.val)
    X, y, _, _ = train_set.windows(8)
    X_val, y_val, _, _ = val_set.windows(8)
    data = (X, y, X_val, y_val)
    with Experiment(args.run_name, {"base": BASE, "seeds": args.seeds, "groups": GROUPS}) as run:
        run.add_input("train", args.train)
        run.add_input("val", args.val)
        cache, rows, summary = {}, [], []
        for group, variants in GROUPS.items():
            print(f"\n{group}")
            for name, config in variants.items():
                key = "taban" if name in BASELINE_NAMES else name
                if key not in cache:
                    cache[key] = [train(config, data, seed) for seed in args.seeds]
                    rows += [{"variant": key, "seed": s, **r} for s, r in zip(args.seeds, cache[key])]
                    run.log_table("per_seed", rows)
                results = cache[key]
                auroc = np.array([r["auroc"] for r in results])
                loss = np.array([r["val_loss"] for r in results])
                caught = np.array([r["caught"] for r in results])
                summary.append({"group": group, "variant": name, "val_loss": float(loss.mean()), "auroc": float(auroc.mean()),
                                "auroc_std": float(auroc.std()), "caught": float(caught.mean()),
                                "best_epoch": float(np.mean([r["best_epoch"] for r in results])),
                                "grad_norm": float(np.mean([r["grad_norm"] for r in results]))})
        base = next(s for s in summary if s["variant"] == "aktivasyon=relu")
        noise = max(s["auroc_std"] for s in summary if np.isfinite(s["auroc_std"]))
        print(f"\n{'değişken':26s} {'val kaybı':>9s} {'AUROC':>14s} {'yakalanan hata':>14s} {'epoch':>6s} {'gradyan normu':>13s}  taban farkı (AUROC)")
        for s in summary:
            diff = s["auroc"] - base["auroc"]
            if s["variant"] in BASELINE_NAMES:
                verdict = "TABAN"
            elif not np.isfinite(diff):
                verdict = "ıraksadı"
            else:
                verdict = "fark yok" if abs(diff) <= 2 * noise else "fark var"
            s["diff_vs_base"], s["verdict"] = diff, verdict
            print(f"{s['variant']:26s} {s['val_loss']:9.4f} {s['auroc']:.4f} ± {s['auroc_std']:.4f} {s['caught']:14.1%} "
                  f"{s['best_epoch']:6.1f} {s['grad_norm']:13.3f}  {diff:+.4f} {verdict}")
        print(f"\ntohumlar arası en büyük AUROC sapması: {noise:.4f}; 'fark yok' sınırı: ±{2 * noise:.4f}")
        run.log_table("summary", summary)
        run.log_metrics({"noise": noise, "summary": summary})
        print(f"deney kaydı: {run.dir}")


if __name__ == "__main__":
    main()
