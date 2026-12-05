"""G5 ve G6: görüntüye bakan güven modelleri (K1'in devamı). "Takipçinin kutusu şu an doğru mu?" sorusu.

Girdi: dump_otb_embeddings.py'nin ürettiği, takipçi kutusunun içindeki görüntünün donuk ResNet18 özellikleri (512).
  G5   tek kare: yalnızca şu anki karenin 512 sayısından MLP ("kırpıntıdan hedef görünür mü / kutu doğru mu").
  G6e  erken birleştirme: son K karenin [5 sayısal özellik + PCA ile 32'ye indirilmiş görüntü özelliği] LSTM'i.
  G6l  geç birleştirme: K1 LSTM'i (yalnızca 5 sayısal özellik) ile G5'in logit ortalaması; ek parametre öğrenilmez.
Karşılaştırma için aynı protokolle K1 modelleri (doğrusal, RNN, LSTM) ve takipçi skoru da bu betikte ölçülür.

Protokol K1 ile aynı: ölçekleme ve ağırlıklar yalnızca EĞİTİMDEN, erken durdurma ve öğrenme oranı DOĞRULAMADAN; 3 tohum.
Ek ölçü: "yakalanan hata": takipçi doğruyken karelerin %0,8'inde yanlış alarm veren eşikte, takipçi yanlışken
alarm verilen kare oranı. PCA yalnızca eğitim karelerinden öğrenilir.

Kullanım:
    python scripts/train_visual_confidence.py
Çıktı: experiments/ altında kayıt; modeller ve PCA (ileride uçtan uca kullanım için).
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.feature_data import FeatureSet
from core.torch_trainer import TorchConfidenceModel
from evaluation.experiment import Experiment

FALSE_ALARM = 0.008  # takipçi doğruyken yanlış alarm oranı (skor eşiği 0,30'un yaklaşık oranı)
LR_CANDIDATES = (1e-4, 3e-4, 1e-3)


def embedding_windows(data, embed, window):
    """Kullanılabilir karelerin (N, K, D) görüntü özellikleri; geçmiş FeatureSet.windows ile aynı kurulur."""
    parts = []
    for number in np.unique(data.clip):
        rows = embed[data.clip == number].astype(np.float32)
        index = np.clip(np.arange(len(rows))[:, None] + np.arange(1 - window, 1)[None, :], 0, None)
        parts.append(rows[index])
    return np.concatenate(parts)[data.usable]


def caught_errors(labels, probabilities):
    """Takipçi doğruyken yanlış alarm oranı FALSE_ALARM olan eşikte, yanlış kareler arasında alarm oranı."""
    threshold = np.quantile(probabilities[labels == 1], FALSE_ALARM)
    return float((probabilities[labels == 0] <= threshold).mean())


def sigmoid_logit(probabilities):
    p = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_model(name, data, seed, lrs, args):
    """Bir model türü için: ilk tohumda öğrenme oranını seçer. Döner: (modeller (tohum sırasıyla), seçilen lr)."""
    X, y, X_val, y_val = data
    config = dict(model=name[0], K=X.shape[1], F=X.shape[2], weight_decay=args.weight_decay, batch_size=args.batch_size,
                  max_epochs=args.max_epochs, patience=args.patience)

    def train(lr, seed):
        model = TorchConfidenceModel(seed=seed, lr=lr, **config)
        try:
            model.fit(X, y, X_val, y_val)
        except FloatingPointError:
            return None
        return model

    trials = {lr: train(lr, args.seeds[0]) for lr in lrs}
    scored = {lr: m.history[m.best_epoch - 1]["val_loss"] for lr, m in trials.items() if m is not None}
    chosen = min(scored, key=scored.get)
    models = [trials[chosen]] + [train(chosen, seed) for seed in args.seeds[1:]]
    print(f"  {name[1]:34s} lr {chosen:g}  (aday kayıpları: " +
          ", ".join(f"{lr:g}->{v:.4f}" for lr, v in scored.items()) + ")", flush=True)
    return models, chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", default=str(ROOT / "datasets/features/otb_train.npz"))
    parser.add_argument("--val", default=str(ROOT / "datasets/features/otb_val.npz"))
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--pca", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--max_epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--run_name", default="gorsel_guven")
    parser.add_argument("--log_dir")
    args = parser.parse_args()

    train, val = FeatureSet.load(args.train), FeatureSet.load(args.val)
    embed_train = np.load(args.train.replace(".npz", "_embed.npz"))["embed"]
    embed_val = np.load(args.val.replace(".npz", "_embed.npz"))["embed"]
    assert len(embed_train) == len(train.y) and len(embed_val) == len(val.y), "özellik ve veri satırları uyuşmuyor"
    X5, y, _, _ = train.windows(args.window)
    X5_val, y_val, score_val, _ = val.windows(args.window)
    E = embedding_windows(train, embed_train, args.window)
    E_val = embedding_windows(val, embed_val, args.window)
    assert len(E) == len(X5) and len(E_val) == len(X5_val)
    print(f"kare: eğitim {len(y)} (doğru oranı {y.mean():.2f}), doğrulama {len(y_val)} ({y_val.mean():.2f})")

    pca = PCA(args.pca, random_state=0).fit(E[:, -1])  # yalnızca eğitim kareleri
    reduce = lambda W: pca.transform(W.reshape(-1, W.shape[-1])).reshape(len(W), args.window, args.pca).astype(np.float32)  # noqa: E731
    print(f"PCA {args.pca} boyut: açıklanan değişkenlik {pca.explained_variance_ratio_.sum():.2f}")
    sets = {
        "g5": (E[:, -1:], y, E_val[:, -1:], y_val),                                     # tek kare, 512
        "g6e": (np.concatenate([X5, reduce(E)], 2), y, np.concatenate([X5_val, reduce(E_val)], 2), y_val),
        "k1": (X5, y, X5_val, y_val),                                                   # yalnızca sayısal özellikler
    }
    plan = [(("mlp", "G5 tek kare görüntü (MLP)"), "g5"), (("lstm", "G6e erken: sayı + görüntü (LSTM)"), "g6e"),
            (("lstm", "K1 LSTM (yalnızca sayılar)"), "k1"), (("linear", "K1 doğrusal"), "k1"), (("rnn", "K1 RNN"), "k1")]

    params = {k: v for k, v in vars(args).items() if k != "log_dir"}
    with Experiment(args.run_name, params, args.log_dir) as run:
        run.add_input("train", args.train)
        run.add_input("val", args.val)
        results, probabilities, rows = {}, {}, []
        base = {"auroc": roc_auc_score(y_val, score_val), "caught": caught_errors(y_val, score_val)}
        results["takipçi skoru"] = [base]
        for name, data_key in plan:
            models, lr = fit_model(name, sets[data_key], args.seeds[0], LR_CANDIDATES, args)
            probabilities[name[1]] = []
            for seed, model in zip(args.seeds, models):
                if model is None:
                    continue
                p = model.predict_proba(sets[data_key][2])
                probabilities[name[1]].append(p)
                row = {"model": name[1], "seed": seed, "lr": lr, "best_epoch": model.best_epoch,
                       "parameters": model.parameter_count(), "auroc": roc_auc_score(y_val, p),
                       "caught": caught_errors(y_val, p)}
                rows.append(row)
                results.setdefault(name[1], []).append(row)
                model.save(run.path(f"{data_key}_{name[0]}_seed{seed}.pt"))
            run.log_table("per_seed", rows)
        # G6l: geç birleştirme, tohum başına K1 LSTM ve G5'in logit ortalaması
        late = []
        for p_g5, p_lstm in zip(probabilities["G5 tek kare görüntü (MLP)"], probabilities["K1 LSTM (yalnızca sayılar)"]):
            p = 1 / (1 + np.exp(-(sigmoid_logit(p_g5) + sigmoid_logit(p_lstm)) / 2))
            late.append({"auroc": roc_auc_score(y_val, p), "caught": caught_errors(y_val, p)})
        results["G6l geç: K1 LSTM + G5 logit ortalaması"] = late
        pickle.dump(pca, open(run.path("pca.pkl"), "wb"))

        summary = []
        print(f"\n{'model':44s} {'AUROC':>15s} {'yakalanan hata (%0,8 yanlış alarmda)':>40s}")
        for name, items in results.items():
            auroc = np.array([r["auroc"] for r in items])
            caught = np.array([r["caught"] for r in items])
            summary.append({"model": name, "auroc": float(auroc.mean()), "auroc_std": float(auroc.std()),
                            "caught": float(caught.mean()), "caught_std": float(caught.std()), "n": len(items)})
            print(f"{name:44s} {auroc.mean():.4f} ± {auroc.std():.4f} {caught.mean():>22.1%} ± {caught.std():.1%}")
        run.log_table("summary", summary)
        run.log_metrics({"summary": {s["model"]: s for s in summary}})
        k1_best = max(s["auroc"] for s in summary if s["model"].startswith("K1"))
        visual_best = max(s["auroc"] for s in summary if s["model"].startswith(("G5", "G6")))
        print(f"\nÖLÇÜT 1: en iyi görüntülü model {visual_best:.4f}, en iyi K1 {k1_best:.4f}, fark {visual_best - k1_best:+.4f} "
              f"(koşul: en az +0,01) -> {'SAĞLANDI' if visual_best - k1_best >= 0.01 else 'SAĞLANMADI'}")
        print(f"deney kaydı: {run.dir}")


if __name__ == "__main__":
    main()
