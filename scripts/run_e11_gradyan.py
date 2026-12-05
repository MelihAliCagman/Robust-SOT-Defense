"""E11: RNN, LSTM ve GRU'da gradyan normları (Ders 7): geçmiş kareler karara ne kadar etki ediyor?

Ölçü: karar farkının (logit[güvenilir] - logit[güvenilmez]) her zaman adımındaki girdiye göre gradyanının normu,
doğrulama pencerelerinde ortalaması. Önemli olan adımlar arası ORAN: ilk adımın gradyanı / son adımın gradyanı.
Oran küçükse eski kareler karara az etki ediyor (gradyan "kaybolur"); LSTM ve GRU'nun kapıları bunu azaltmalıdır.
  - pencere uzunluğu K = 8, 16, 32 (bizim güven modelimiz K = 8 kullanır)
  - eğitimsiz (başlatılmış) ve eğitilmiş ağda
  - K = 32'de gradyan kırpma (norm 1,0) açık / kapalı: doğrulama AUROC'u, en iyi epoch, eğitimdeki ortalama gradyan normu
Açıklayıcı deneydir; sonuç ne çıkarsa çıksın olduğu gibi yazılır. CPU'da çalışır (cuDNN RNN geri yayılımı eğitim kipi ister).

Kullanım:
    python scripts/run_e11_gradyan.py
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.feature_data import FeatureSet
from core.torch_trainer import TorchConfidenceModel
from evaluation.experiment import Experiment

MODELS = ("rnn", "lstm", "gru")
WINDOWS = (8, 16, 32)
LR = 1e-3


def gradient_profile(model, X, samples=2000):
    """Her zaman adımı için girdiye göre karar farkı gradyanının ortalama normu. Döner: (K,)."""
    x = model._tensor(X[:samples]).requires_grad_(True)
    logits = model.network(x)
    gradient = torch.autograd.grad((logits[:, 1] - logits[:, 0]).sum(), x)[0]
    return gradient.norm(dim=2).mean(0).detach().numpy()


def build(name, window, seed):
    return TorchConfidenceModel(name, K=window, seed=seed, device="cpu", lr=LR, max_epochs=args.max_epochs,
                                patience=args.patience, clip_grad=None)


def main():
    global args
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", default=str(ROOT / "datasets/features/otb_train.npz"))
    parser.add_argument("--val", default=str(ROOT / "datasets/features/otb_val.npz"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--run_name", default="e11_gradyan")
    args = parser.parse_args()
    train_set, val_set = FeatureSet.load(args.train), FeatureSet.load(args.val)
    with Experiment(args.run_name, {"seed": args.seed, "windows": WINDOWS, "lr": LR,
                                    "max_epochs": args.max_epochs, "patience": args.patience}) as run:
        run.add_input("train", args.train)
        run.add_input("val", args.val)
        rows, profiles = [], {}
        for window in WINDOWS:
            X, y, _, _ = train_set.windows(window)
            X_val, y_val, _, _ = val_set.windows(window)
            for name in MODELS:
                model = build(name, window, args.seed)
                model.fit_scaler(X)
                before = gradient_profile(model, X_val)
                model.fit(X, y, X_val, y_val, fit_scaler=False)
                after = gradient_profile(model, X_val)
                auroc = float(roc_auc_score(y_val, model.predict_proba(X_val)))
                profiles[(window, name)] = (before, after)
                rows.append({"K": window, "model": name, "ratio_untrained": float(before[0] / before[-1]),
                             "ratio_trained": float(after[0] / after[-1]), "auroc": auroc,
                             "best_epoch": model.best_epoch, "grad_norm_mean": float(np.mean([h["grad_norm"] for h in model.history]))})
                r = rows[-1]
                print(f"K={window:2d} {name:5s} ilk/son gradyan oranı: eğitimsiz {r['ratio_untrained']:.3f}, eğitilmiş "
                      f"{r['ratio_trained']:.3f} | AUROC {auroc:.4f} | en iyi epoch {model.best_epoch}", flush=True)
                run.log_table("profile_ratios", rows)

        # gradyan kırpma, K = 32
        X, y, _, _ = train_set.windows(32)
        X_val, y_val, _, _ = val_set.windows(32)
        clip_rows = []
        for name in MODELS:
            for clip in (None, 1.0):
                model = TorchConfidenceModel(name, K=32, seed=args.seed, device="cpu", lr=LR, max_epochs=args.max_epochs,
                                             patience=args.patience, clip_grad=clip).fit(X, y, X_val, y_val)
                norms = [h["grad_norm"] for h in model.history]
                clip_rows.append({"model": name, "clip": clip or 0.0,
                                  "auroc": float(roc_auc_score(y_val, model.predict_proba(X_val))),
                                  "best_epoch": model.best_epoch, "grad_norm_mean": float(np.mean(norms)),
                                  "grad_norm_max": float(np.max(norms)), "epochs": len(norms)})
                c = clip_rows[-1]
                print(f"K=32 {name:5s} kırpma {'yok' if clip is None else clip}: AUROC {c['auroc']:.4f} | en iyi epoch {c['best_epoch']} "
                      f"| ortalama gradyan normu {c['grad_norm_mean']:.3f} (en büyük {c['grad_norm_max']:.3f})", flush=True)
                run.log_table("clipping", clip_rows)

        figure, axes = plt.subplots(2, len(WINDOWS), figsize=(13, 6.5), sharey=False)
        colors = {"rnn": "#d95f02", "lstm": "#1b9e77", "gru": "#7570b3"}
        for column, window in enumerate(WINDOWS):
            for row, (title, index) in enumerate((("eğitimsiz", 0), ("eğitilmiş", 1))):
                axis = axes[row, column]
                for name in MODELS:
                    profile = profiles[(window, name)][index]
                    axis.plot(np.arange(1 - window, 1), profile / profile[-1], label=name.upper(), color=colors[name], lw=2)
                axis.set_yscale("log")
                axis.set_title(f"K = {window}, {title}")
                axis.set_xlabel("şimdiden kaç kare önce")
                axis.set_ylabel("gradyan normu / son adımınki")
                axis.grid(alpha=0.3)
                if column == 0 and row == 0:
                    axis.legend()
        figure.suptitle("E11: geçmiş karelerin karara etkisi (gradyan normu, son adıma göre)")
        figure.tight_layout()
        figure.savefig(run.path("e11_gradyan_normlari.png"), dpi=130)
        run.log_metrics({"ratios": rows, "clipping": clip_rows})
        print(f"deney kaydı: {run.dir}")


if __name__ == "__main__":
    main()
