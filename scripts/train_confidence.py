"""Güven modellerini (K1) aynı veride, aynı protokolle eğitir ve karşılaştırır.

Protokol:
- Ölçekleme ve ağırlıklar yalnızca EĞİTİM sekanslarından öğrenilir.
- Erken durdurma ve karar eşiği DOĞRULAMA sekanslarında seçilir.
- Buradaki sayılar doğrulama sayılarıdır; eşik ve durdurma bu veride seçildiği için iyimserdir.
  Nihai karşılaştırma test sekanslarında, uçtan uca takiple yapılır.
- Taban çizgisi (G0) takipçinin kendi güven skorudur; aynı karelerde ölçülür.
Her model birkaç tohumla eğitilir; tabloda ortalama ve standart sapma verilir.

Birden çok öğrenme oranı verilirse her model kendi oranını seçer: ilk tohumla her oran eğitilir,
en düşük doğrulama kaybını veren oran bütün tohumlarda kullanılır.

Takipte kullanım için gates.json yazılır: model başına İLK tohumun dosyası ve o modelin doğrulamada
seçilen karar eşiği (en iyi sonucu veren tohum seçilmez).

Kullanım:
    python scripts/train_confidence.py --train datasets/features/otb_train.npz --val datasets/features/otb_val.npz
    python scripts/train_confidence.py ... --models linear mlp lstm --seeds 0 1 2
    python scripts/train_confidence.py ... --lr 3e-5 1e-4 3e-4 1e-3 --numpy_lr 0.005 0.01 0.05
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.feature_data import FeatureSet
from core.numpy_mlp import NumpyMLP
from core.torch_models import MODELS
from core.torch_trainer import TorchConfidenceModel
from evaluation.experiment import Experiment
from evaluation.plots import plot_learning_curve, plot_roc
from scripts.train_eval_gate import best_threshold

ALL_MODELS = ("numpy_mlp", *MODELS)


def make_model(name, K, seed, args, lr):
    if name == "numpy_mlp":
        return NumpyMLP(K=K, seed=seed, lr=lr, max_epochs=args.max_epochs, patience=args.patience)
    return TorchConfidenceModel(name, K=K, seed=seed, lr=lr, weight_decay=args.weight_decay,
                                batch_size=args.batch_size, optimizer=args.optimizer,
                                max_epochs=args.max_epochs, patience=args.patience)


def select_lr(name, candidates, data, args, run):
    """İlk tohumla her oranı dener; en düşük doğrulama kaybını veren oranı döndürür."""
    if len(candidates) == 1:
        return candidates[0], []
    X, y, X_val, y_val = data
    rows = []
    for lr in candidates:
        model = make_model(name, args.window, args.seeds[0], args, lr)
        try:
            model.fit(X, y, X_val, y_val)
            loss, best_epoch = model.history[model.best_epoch - 1]["val_loss"], model.best_epoch
        except FloatingPointError:
            loss, best_epoch = float("inf"), 0
        rows.append({"model": name, "lr": lr, "val_loss": loss, "best_epoch": best_epoch})
    chosen = min(rows, key=lambda r: r["val_loss"])["lr"]
    print(f"  {name:12s} öğrenme oranı: " + "  ".join(f"{r['lr']:g}->{r['val_loss']:.4f}" for r in rows)
          + f"  | seçilen {chosen:g}", flush=True)
    return chosen, rows


def evaluate_scores(labels, scores):
    """AUROC, eşikten bağımsız ayırt etme gücü; F1 ve eşik doğrulamada seçilir."""
    threshold = float(best_threshold(scores, labels))
    return {"auroc": float(roc_auc_score(labels, scores)),
            "f1": float(f1_score(labels, scores >= threshold)), "threshold": threshold}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--models", nargs="+", default=list(ALL_MODELS), choices=ALL_MODELS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--lr", type=float, nargs="+", default=[1e-3], help="PyTorch modelleri için aday oranlar")
    parser.add_argument("--numpy_lr", type=float, nargs="+", default=[0.05], help="numpy_mlp için aday oranlar")
    parser.add_argument("--batch_size", type=int, default=256, help="PyTorch modelleri için")
    parser.add_argument("--weight_decay", type=float, default=1e-3, help="PyTorch modelleri için")
    parser.add_argument("--optimizer", default="adamw", help="PyTorch modelleri için")
    parser.add_argument("--max_epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--run_name", default="train_confidence")
    parser.add_argument("--log_dir")
    args = parser.parse_args()

    train, val = FeatureSet.load(args.train), FeatureSet.load(args.val)
    if train.info.get("split") != "train" or val.info.get("split") != "val":
        raise SystemExit("--train eğitim bölmesinden, --val doğrulama bölmesinden çıkarılmış veri olmalı")
    if train.info["tracker_model_sha256"] != val.info["tracker_model_sha256"]:
        raise SystemExit("Eğitim ve doğrulama verisi farklı takipçi modelleriyle çıkarılmış")
    X, y, _, _ = train.windows(args.window)
    X_val, y_val, score_val, _ = val.windows(args.window)
    print(f"kare: eğitim {len(y)} (doğru oranı {y.mean():.2f}), doğrulama {len(y_val)} ({y_val.mean():.2f})")

    params = {k: v for k, v in vars(args).items() if k not in ("log_dir",)}
    params.update(train_info=train.info, val_info=val.info)
    with Experiment(args.run_name, params, args.log_dir) as run:
        run.add_input("train", args.train)
        run.add_input("val", args.val)
        baseline = evaluate_scores(y_val, score_val)
        rows = [{"model": "takipci_skoru", "seed": "", "parameters": 0, **baseline, "best_epoch": "",
                 "train_seconds": 0.0}]
        roc = {"takipçi skoru": score_val}
        lr_rows, gates, chosen_lr = [], {}, {}
        for name in args.models:
            candidates = args.numpy_lr if name == "numpy_mlp" else args.lr
            chosen_lr[name], tried = select_lr(name, candidates, (X, y, X_val, y_val), args, run)
            lr_rows += tried
            run.log_table("lr_search", lr_rows)
            for seed in args.seeds:
                model = make_model(name, args.window, seed, args, chosen_lr[name])
                started = time.perf_counter()
                model.fit(X, y, X_val, y_val)
                seconds = time.perf_counter() - started
                probabilities = model.predict_proba(X_val)
                row = {"model": name, "seed": seed, "parameters": model.parameter_count(),
                       **evaluate_scores(y_val, probabilities), "best_epoch": model.best_epoch,
                       "train_seconds": round(seconds, 1)}
                rows.append(row)
                run.log_table("per_seed", rows)
                print(f"  {name:12s} tohum {seed}: AUROC {row['auroc']:.3f} F1 {row['f1']:.3f} "
                      f"(en iyi epoch {model.best_epoch}/{len(model.history)}, {seconds:.0f} sn)", flush=True)
                suffix = ".npz" if name == "numpy_mlp" else ".pt"
                model.save(run.path(f"{name}_seed{seed}{suffix}"))
                run.log_table(f"history_{name}_seed{seed}", model.history)
                if seed == args.seeds[0]:
                    gates[name] = {"file": f"{name}_seed{seed}{suffix}", "threshold": row["threshold"], "seed": seed}
                    run.path("gates.json").write_text(json.dumps(gates, indent=1) + "\n", encoding="utf-8")
                    plot_learning_curve(model.history, run.path(f"curve_{name}.png"), model.best_epoch,
                                        train_label="eğitim kaybı")
                    roc[name] = probabilities

        summary = []
        for name in ["takipci_skoru", *args.models]:
            mine = [r for r in rows if r["model"] == name]
            auroc, f1 = (np.array([r[key] for r in mine]) for key in ("auroc", "f1"))
            summary.append({"model": name, "parameters": mine[0]["parameters"], "lr": chosen_lr.get(name, ""),
                            "auroc": float(auroc.mean()),
                            "auroc_std": float(auroc.std()), "f1": float(f1.mean()), "f1_std": float(f1.std())})
        run.log_table("summary", summary)
        run.log_metrics({"validation": {s["model"]: s for s in summary}})
        plot_roc(y_val, roc, run.path("roc_val.png"))
        print(f"\n{'model':14s} {'parametre':>9s} {'AUROC':>13s} {'F1':>13s}   (doğrulama, {len(args.seeds)} tohum)")
        for s in summary:
            print(f"{s['model']:14s} {s['parameters']:9d} {s['auroc']:.3f} ± {s['auroc_std']:.3f} "
                  f"{s['f1']:.3f} ± {s['f1_std']:.3f}")
        print(f"deney kaydı: {run.dir}")


if __name__ == "__main__":
    main()
