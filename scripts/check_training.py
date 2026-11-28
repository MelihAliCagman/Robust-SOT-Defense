"""Eğitim döngüsünün iki sağlık kontrolü (hiperparametre aramasından önce yapılır).

E1  Başlangıç kaybı: eğitimsiz ağda iki sınıf eşit olası olmalı, cross-entropy yaklaşık ln 2.
    Belirgin farklıysa başlatma, ölçekleme ya da kayıp kodunda hata aranır.
E2  Küçük örnekte aşırı uyum: düzenleme kapalıyken ağ SMALL_SET örneği ezberleyebilmeli
    (kayıp sıfıra yaklaşmalı). Ezberleyemiyorsa eğitim döngüsü ya da veri hatalıdır.

Kullanım: python scripts/check_training.py datasets/features/otb_train.npz
Biri başarısızsa çıkış kodu 1 olur. Sonuçlar experiments/ altına kaydedilir.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.feature_data import FeatureSet
from core.torch_models import MODELS
from core.torch_trainer import TorchConfidenceModel
from evaluation.experiment import Experiment
from evaluation.plots import plot_learning_curve

SMALL_SET = 32              # E2'de ezberlenecek örnek sayısı (yarısı her sınıftan)
INITIAL_TOLERANCE = 0.05    # E1: |kayıp - ln 2| en fazla bu kadar
OVERFIT_LOSS = 0.05         # E2: ulaşılması gereken eğitim kaybı
OVERFIT_MODELS = ("mlp", "rnn", "lstm", "gru", "transformer")  # doğrusal model 32 örneği ayıramayabilir
NO_REGULARIZATION = {"transformer": {"dropout": 0.0}}  # E2'de düzenlemenin hepsi kapalı olmalı


def balanced_subset(y, size, seed=0):
    rng = np.random.default_rng(seed)
    chosen = [rng.choice(np.flatnonzero(y == label), size // 2, replace=False) for label in (0, 1)]
    return np.concatenate(chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("features", help="dump_otb_features.py çıktısı (eğitim bölmesi)")
    parser.add_argument("--run_name", default="check_training")
    parser.add_argument("--log_dir")
    args = parser.parse_args()

    data = FeatureSet.load(args.features)
    X, y, _, _ = data.windows(8)
    params = {"window": 8, "small_set": SMALL_SET, "initial_tolerance": INITIAL_TOLERANCE,
              "overfit_loss": OVERFIT_LOSS, "data": data.info}
    passed = True
    with Experiment(args.run_name, params, args.log_dir) as run:
        run.add_input("features", args.features)
        print(f"veri: {len(y)} kare, doğru oranı {y.mean():.3f} | ln 2 = {math.log(2):.4f}")
        rows = []
        for name in MODELS:
            model = TorchConfidenceModel(name, K=8)
            model.fit_scaler(X)
            initial = model.loss(X, y)
            ok = abs(initial - math.log(2)) <= INITIAL_TOLERANCE
            passed &= ok
            print(f"E1 {name:7s} parametre {model.parameter_count():5d} | başlangıç kaybı {initial:.4f} "
                  f"{'GEÇTİ' if ok else 'KALDI'}")
            rows.append({"model": name, "parameters": model.parameter_count(), "initial_loss": initial})

        index = balanced_subset(y, SMALL_SET)
        for row in rows:
            name = row["model"]
            model = TorchConfidenceModel(name, K=8, lr=1e-2, weight_decay=0.0, batch_size=SMALL_SET, max_epochs=500,
                                         model_options=NO_REGULARIZATION.get(name))
            model.fit(X[index], y[index])
            final = model.loss(X[index], y[index])
            accuracy = float(((model.predict_proba(X[index]) >= 0.5) == y[index]).mean())
            required = name in OVERFIT_MODELS
            ok = final <= OVERFIT_LOSS and accuracy == 1.0
            passed &= ok or not required
            verdict = ("GEÇTİ" if ok else "KALDI") if required else "(bilgi)"
            print(f"E2 {name:7s} {SMALL_SET} örnek, {len(model.history)} epoch | kayıp {final:.4f} | "
                  f"doğruluk {accuracy:.3f} {verdict}")
            row.update(overfit_loss=final, overfit_accuracy=accuracy)
            plot_learning_curve(model.history, run.path(f"overfit_{name}.png"), train_label="eğitim kaybı")
        run.log_table("checks", rows)
        run.log_metrics({"passed": bool(passed), "positive_rate": float(y.mean()), "frames": len(y),
                         "checks": {r["model"]: r for r in rows}})
        print(f"deney kaydı: {run.dir}")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
