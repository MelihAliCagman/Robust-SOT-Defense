"""Eğitim deneyleri E3-E6 (Ders 3 ve 6), tek model üzerinde.

E3  Öğrenme oranı: önce kaba ızgara, sonra seçilen bölgenin çevresinde rastgele arama
    (öğrenme oranı, ağırlık azalması, batch boyu; ikisi logaritmik ölçekte).
E4  Optimizasyon: SGD, SGD+Momentum, Adam, AdamW. Her yöntem için öğrenme oranı ayrı aranır;
    tek bir oranda karşılaştırmak yöntemlerden birine haksızlık olur.
E5  Öğrenme oranı planı: sabit, kosinüs, doğrusal ısınma.
E6  Düzenleme: ağırlık azalması x dropout.
Her deney öncekilerde seçilen ayarla başlar. Seçim ölçütü: tohumlar üzerinde ortalama en iyi
DOĞRULAMA kaybı. Aynı doğrulama verisi erken durdurma ve seçimde kullanıldığı için bu sayılar
iyimserdir; test sekanslarına dokunulmaz.

Kullanım:
    python scripts/run_experiments.py --train datasets/features/otb_train.npz --val datasets/features/otb_val.npz
Her deney experiments/ altında ayrı kaydedilir; seçilen ayarlar sonda yazdırılır.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.feature_data import FeatureSet
from core.torch_trainer import OPTIMIZERS, SCHEDULES, TorchConfidenceModel
from evaluation.experiment import Experiment
from evaluation.plots import plot_curves

GRID_LR = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
RANDOM_TRIALS = 20
RANDOM_LR_SPAN = 10.0                    # ızgarada seçilen oranın bu kadar katı aşağısı ve yukarısı
RANDOM_DECAY = (1e-6, 1e-1)
RANDOM_BATCH = (64, 128, 256, 512)
OPTIMIZER_LR = {"sgd": (1e-3, 1e-2, 1e-1), "momentum": (1e-4, 1e-3, 1e-2),
                "adam": (3e-5, 3e-4, 3e-3), "adamw": (3e-5, 3e-4, 3e-3)}
E6_DECAY = (0.0, 1e-2, 1e-1)
E6_DROPOUT = (0.0, 0.2, 0.5)
MAX_EPOCHS, PATIENCE = 60, 10


def train_once(data, config, seed, device):
    """Tek eğitim. Döner: (ölçümler, eğri). Iraksayan eğitimde kayıp sonsuz kabul edilir."""
    X, y, X_val, y_val = data
    settings = {"model": "mlp", "max_epochs": MAX_EPOCHS, "patience": PATIENCE, **config}
    model = TorchConfidenceModel(seed=seed, device=device, **settings)
    try:
        model.fit(X, y, X_val, y_val)
    except FloatingPointError:
        return {"val_loss": float("inf"), "auroc": float("nan"), "best_epoch": 0, "epochs": len(model.history),
                "train_loss": float("inf")}, model.history
    best = model.history[model.best_epoch - 1]
    return {"val_loss": best["val_loss"], "auroc": float(roc_auc_score(y_val, model.predict_proba(X_val))),
            "best_epoch": model.best_epoch, "epochs": len(model.history),
            "train_loss": best["train_loss"]}, model.history


def compare(run, data, variants, seeds, device, table="results"):
    """variants: {ad: ayar}. Döner: (özet satırları, {ad: ilk tohumun eğrisi})."""
    rows, summary, curves = [], [], {}
    for name, config in variants.items():
        results = []
        for seed in seeds:
            result, history = train_once(data, config, seed, device)
            results.append(result)
            rows.append({"variant": name, "seed": seed, **result})
            run.log_table(f"{table}_per_seed", rows)
            if seed == seeds[0]:
                curves[name] = history
                run.log_table(f"history_{table}_{len(curves)}", [{"variant": name, **h} for h in history] or
                              [{"variant": name}])
        losses = np.array([r["val_loss"] for r in results])
        aurocs = np.array([r["auroc"] for r in results])
        summary.append({"variant": name, "val_loss": float(losses.mean()), "val_loss_std": float(losses.std()),
                        "auroc": float(aurocs.mean()), "auroc_std": float(aurocs.std()),
                        "best_epoch": float(np.mean([r["best_epoch"] for r in results]))})
        s = summary[-1]
        print(f"  {name:34s} doğrulama kaybı {s['val_loss']:.4f} ± {s['val_loss_std']:.4f} | "
              f"AUROC {s['auroc']:.4f} | en iyi epoch {s['best_epoch']:.1f}", flush=True)
    run.log_table(table, summary)
    return summary, curves


def plot_val_curves(run, curves, filename, title):
    """Uzunlukları farklı eğriler son değerleriyle değil, durdukları yerde biter."""
    longest = max((len(h) for h in curves.values()), default=0)
    padded = {name: np.array([h[i]["val_loss"] if i < len(h) else np.nan for i in range(longest)])
              for name, h in curves.items() if h}
    top = max(np.nanmin(v) for v in padded.values()) * 2
    plot_curves(np.arange(1, longest + 1), padded, run.path(filename), "epoch", "doğrulama kaybı", title,
                y_limit=(0, min(1.0, max(top, 0.5))))


def best_of(summary, variants):
    chosen = min(summary, key=lambda s: s["val_loss"])["variant"]
    return chosen, variants[chosen]


def log_uniform(rng, low, high):
    return float(10 ** rng.uniform(np.log10(low), np.log10(high)))


def experiment_e3(run, data, seeds, device):
    base = {"optimizer": "adamw", "weight_decay": 1e-3, "batch_size": 256}
    grid = {f"lr={lr:g}": {**base, "lr": lr} for lr in GRID_LR}
    print("E3 adım 1: kaba ızgara (tek tohum)")
    summary, curves = compare(run, data, grid, seeds[:1], device, "grid")
    plot_val_curves(run, curves, "e3_grid_curves.png", "E3: öğrenme oranı ızgarası")
    _, coarse = best_of(summary, grid)

    print(f"E3 adım 2: lr={coarse['lr']:g} çevresinde {RANDOM_TRIALS} rastgele deneme (tek tohum)")
    rng = np.random.default_rng(0)
    trials = {}
    for index in range(RANDOM_TRIALS):
        config = {"optimizer": "adamw", "lr": log_uniform(rng, coarse["lr"] / RANDOM_LR_SPAN,
                                                          coarse["lr"] * RANDOM_LR_SPAN),
                  "weight_decay": log_uniform(rng, *RANDOM_DECAY), "batch_size": int(rng.choice(RANDOM_BATCH))}
        trials[f"{index:02d} lr={config['lr']:.1e} wd={config['weight_decay']:.1e} b={config['batch_size']}"] = config
    random_summary, _ = compare(run, data, trials, seeds[:1], device, "random")

    finalists = {"ızgara en iyisi": coarse, "önceki varsayılan (lr=1e-3)": {**base, "lr": 1e-3}}
    for row in sorted(random_summary, key=lambda s: s["val_loss"])[:3]:
        finalists[row["variant"]] = trials[row["variant"]]
    print("E3 adım 3: adaylar bütün tohumlarla")
    summary, curves = compare(run, data, finalists, seeds, device, "finalists")
    plot_val_curves(run, curves, "e3_finalists.png", "E3: adaylar")
    return best_of(summary, finalists)


def experiment_e4(run, data, seeds, device, base):
    chosen_per_optimizer = {}
    for optimizer in OPTIMIZERS:
        variants = {f"{optimizer} lr={lr:g}": {**base, "optimizer": optimizer, "lr": lr}
                    for lr in OPTIMIZER_LR[optimizer]}
        if base["optimizer"] == optimizer:
            variants[f"{optimizer} lr={base['lr']:.1e} (E3)"] = dict(base)
        print(f"E4: {optimizer} için öğrenme oranı (tek tohum)")
        summary, _ = compare(run, data, variants, seeds[:1], device, f"lr_{optimizer}")
        name, config = best_of(summary, variants)
        chosen_per_optimizer[name] = config
    print("E4: yöntemlerin en iyi ayarları, bütün tohumlarla")
    summary, curves = compare(run, data, chosen_per_optimizer, seeds, device, "results")
    plot_val_curves(run, curves, "e4_optimizers.png", "E4: optimizasyon yöntemleri")
    return best_of(summary, chosen_per_optimizer)


def experiment_e5(run, data, seeds, device, base):
    variants = {name: {**base, "schedule": name, "schedule_epochs": 20, "warmup_epochs": 2} for name in SCHEDULES}
    print("E5: öğrenme oranı planları")
    summary, curves = compare(run, data, variants, seeds, device)
    plot_val_curves(run, curves, "e5_schedules.png", "E5: öğrenme oranı planı")
    return best_of(summary, variants)


def experiment_e6(run, data, seeds, device, base):
    variants = {f"wd={decay:g} dropout={dropout:g}":
                {**base, "weight_decay": decay, "model_options": {"dropout": dropout}}
                for decay in E6_DECAY for dropout in E6_DROPOUT}
    print("E6: ağırlık azalması x dropout")
    summary, curves = compare(run, data, variants, seeds, device)
    shown = [f"wd={d:g} dropout={p:g}" for d, p in ((0.0, 0.0), (0.1, 0.0), (0.0, 0.5), (0.1, 0.5))]
    plot_val_curves(run, {k: curves[k] for k in shown}, "e6_regularization.png", "E6: düzenleme")
    return best_of(summary, variants)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--device", help="cpu ya da cuda (varsayılan: ekran kartı varsa cuda)")
    parser.add_argument("--log_dir")
    args = parser.parse_args()

    train, val = FeatureSet.load(args.train), FeatureSet.load(args.val)
    if train.info.get("split") != "train" or val.info.get("split") != "val":
        raise SystemExit("--train eğitim bölmesinden, --val doğrulama bölmesinden çıkarılmış veri olmalı")
    X, y, _, _ = train.windows(8)
    X_val, y_val, _, _ = val.windows(8)
    data = (X, y, X_val, y_val)

    config, chosen = None, {}
    steps = [("e3_ogrenme_orani", experiment_e3), ("e4_optimizasyon", experiment_e4),
             ("e5_plan", experiment_e5), ("e6_duzenleme", experiment_e6)]
    for name, experiment in steps:
        params = {"model": "mlp", "seeds": args.seeds, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
                  "start_config": config, "selection": "en düşük ortalama doğrulama kaybı"}
        with Experiment(name, params, args.log_dir) as run:
            run.add_input("train", args.train)
            run.add_input("val", args.val)
            if config is None:
                label, config = experiment(run, data, args.seeds, args.device)
            else:
                label, config = experiment(run, data, args.seeds, args.device, config)
            run.log_metrics({"chosen": label, "chosen_config": config})
            chosen[name] = label
            print(f"== {name}: seçilen {label}  (kayıt: {run.dir.name})\n", flush=True)
    print("seçimler:", chosen)
    print("son ayar:", config)


if __name__ == "__main__":
    main()
