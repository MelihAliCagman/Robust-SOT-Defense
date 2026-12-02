"""R2: kimlik ağının (ResNet18) Siyam ince ayarı, üçlü (triplet) kayıpla.

Aynı ağ üç görüntüye uygulanır: referans (hedef), pozitif (aynı hedef, başka kare), negatif (hedef
olmayan). Kayıp:  max(0, benzerlik(ref, neg) - benzerlik(ref, poz) + MARGIN)
Her referans için negatif, yığındaki en zor olandır: kendi sekansının arka plan ve engel örnekleri ile
BAŞKA sahne gruplarının hedefleri arasından referansa en çok benzeyen.

- Başlangıç noktası ImageNet ağırlıklarıdır (R1 ile aynı); yalnızca son blok (layer4) eğitilir.
  Toplu normalizasyon istatistikleri dondurulur: az sayıda sekansla kaymaları istenmez.
- Veri OTB EĞİTİM bölmesinden; her epoch sonunda DOĞRULAMA bölmesinde "ilk karedeki hedefle aynı mı?"
  AUROC'u ölçülür. En iyi epoch bu ölçüte göre seçilir (0. epoch = eğitimsiz R1). Test kullanılmaz.
- Birkaç öğrenme oranı verilirse hepsi eğitilir, doğrulamada en iyisi saklanır.

Ablation seçenekleri (varsayılanlar yukarıdaki tasarımdır): --trainable layer3 layer4 (eğitilen bloklar),
--no_augment (veri artırma kapalı), --bn_train (toplu normalizasyon eğitimde açık). Bir deneme için ağırlıkları
başka bir dosyaya yazmak üzere --out verilmelidir; yoksa models/siam_resnet18.pt ezilir.

Kullanım: python scripts/train_siamese.py [--lr 3e-5 1e-4 3e-4]
Çıktı: experiments/ altında kayıt ve models/siam_resnet18.pt
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.identity import IMAGENET_MEAN, IMAGENET_STD, SIAMESE_WEIGHTS, new_backbone
from core.siamese_data import build_pair_data
from evaluation.experiment import Experiment
from evaluation.plots import plot_curves, plot_learning_curve
from utils.otb_dataset import list_sequences, load_sequence, load_split

MARGIN = 0.2
TRAINABLE = "layer4"
STEPS_PER_EPOCH = 150
CUTOUT_PROBABILITY = 0.3


def scene_groups(names):
    """Aynı sahne/kişi grubundaki sekanslar birbirinin negatifi yapılmaz (aynı nesne olabilirler)."""
    from make_otb_split import build_groups

    lookup = {name: i for i, group in enumerate(build_groups()) for name in group}
    return np.array([lookup[name] for name in names])


def to_batch(images, device):
    """(B, S, S, 3) uint8 -> normalize edilmiş (B, 3, S, S) tensör."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    batch = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float() / 255.0
    return (batch - mean) / std


def augment(batch, generator):
    """E9 veri artırma: yatay çevirme, parlaklık/karşıtlık oynatma, küçük kare silme (cutout)."""
    count, _, size, _ = batch.shape
    flip = torch.rand(count, generator=generator, device=batch.device) < 0.5
    batch = torch.where(flip.view(-1, 1, 1, 1), batch.flip(3), batch)
    gain = 1 + (torch.rand(count, 3, 1, 1, generator=generator, device=batch.device) - 0.5) * 0.4
    shift = (torch.rand(count, 1, 1, 1, generator=generator, device=batch.device) - 0.5) * 0.6
    batch = batch * gain + shift
    for index in torch.nonzero(torch.rand(count, generator=generator, device=batch.device) < CUTOUT_PROBABILITY):
        side = int(torch.randint(size // 6, size // 3, (1,), generator=generator, device=batch.device))
        top, left = torch.randint(0, size - side, (2,), generator=generator, device=batch.device).tolist()
        batch[index, :, top:top + side, left:left + side] = 0.0
    return batch


def freeze_except(network, prefix):
    for name, parameter in network.named_parameters():
        parameter.requires_grad = name.startswith(prefix)
    return [p for p in network.parameters() if p.requires_grad]


def embed(network, batch):
    return torch.nn.functional.normalize(network(batch), dim=1)


class TripletSampler:
    def __init__(self, data, groups, seed):
        self.rng = np.random.default_rng(seed)
        self.groups = groups
        self.positives = [np.flatnonzero((data.sequence == i) & data.is_target) for i in range(len(data.names))]
        self.negatives = [np.flatnonzero((data.sequence == i) & ~data.is_target) for i in range(len(data.names))]
        self.usable = [i for i in range(len(data.names)) if len(self.positives[i]) > 1 and len(self.negatives[i])]

    def batch(self, size, hard_pool=6):
        """Döner: (referans sıraları, pozitif sıraları, negatif adayları (size, hard_pool), sekanslar)."""
        chosen = self.rng.choice(self.usable, size, replace=size > len(self.usable))
        anchors, positives, negatives = [], [], []
        for number in chosen:
            a, p = self.rng.choice(self.positives[number], 2, replace=False)
            anchors.append(a)
            positives.append(p)
            negatives.append(self.rng.choice(self.negatives[number], hard_pool))
        return np.array(anchors), np.array(positives), np.stack(negatives), chosen


def triplet_loss(anchor, positive, own_negatives, groups):
    """anchor, positive: (B, D); own_negatives: (B, M, D). Döner: (kayıp, ihlal oranı)."""
    positive_similarity = (anchor * positive).sum(1)
    own = (anchor[:, None] * own_negatives).sum(2)                      # kendi arka plan / engel örnekleri
    others = anchor @ positive.T                                        # diğer örneklerin hedefleri
    same_group = torch.from_numpy(groups[:, None] == groups[None, :]).to(anchor.device)
    others = others.masked_fill(same_group, -2.0)
    hardest = torch.maximum(own.max(1).values, others.max(1).values)
    losses = torch.clamp(hardest - positive_similarity + MARGIN, min=0)
    return losses.mean(), float((losses > 0).float().mean())


@torch.no_grad()
def embed_all(network, images, device, batch_size=256):
    network.eval()
    return torch.cat([embed(network, to_batch(images[i:i + batch_size], device))
                      for i in range(0, len(images), batch_size)])


def reference_auroc(network, data, device):
    """"İlk karedeki hedefle aynı mı?" AUROC'u: bütün veride ve sekans içi ortalama."""
    features = embed_all(network, data.images, device)
    similarity = (features * features[torch.from_numpy(data.reference[data.sequence]).to(device)]).sum(1)
    scores = similarity.cpu().numpy()
    keep = np.ones(len(scores), bool)
    keep[data.reference] = False
    per_sequence = [roc_auc_score(data.is_target[m], scores[m]) for m in
                    (keep & (data.sequence == i) for i in range(len(data.names)))
                    if len(set(data.is_target[m])) == 2]
    return float(roc_auc_score(data.is_target[keep], scores[keep])), float(np.mean(per_sequence))


def train(train_data, val_data, groups, lr, args, device, log):
    torch.manual_seed(args.seed)
    network = new_backbone().to(device)
    optimizer = torch.optim.AdamW(freeze_except(network, tuple(args.trainable)), lr=lr, weight_decay=args.weight_decay)
    sampler = TripletSampler(train_data, groups, args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    pooled, within = reference_auroc(network, val_data, device)
    history = [{"epoch": 0, "train_loss": None, "violations": None, "val_auroc": pooled, "val_auroc_within": within}]
    best = (pooled + within, 0, copy.deepcopy(network.state_dict()))
    log(f"  lr={lr:g} epoch  0 (eğitimsiz): doğrulama AUROC {pooled:.4f}, sekans içi {within:.4f}")
    for epoch in range(1, args.epochs + 1):
        # varsayılan: toplu normalizasyon istatistikleri sabit kalır (eval); gradyan yine hesaplanır
        network.train() if args.bn_train else network.eval()
        total, violated = 0.0, 0.0
        for _ in range(STEPS_PER_EPOCH):
            anchors, positives, negatives, chosen = sampler.batch(args.batch_size)
            order = np.concatenate([anchors, positives, negatives.ravel()])
            batch = to_batch(train_data.images[order], device)
            if not args.no_augment:
                batch = augment(batch, generator)
            features = embed(network, batch)
            size, pool = negatives.shape
            loss, violations = triplet_loss(features[:size], features[size:2 * size],
                                            features[2 * size:].view(size, pool, -1), groups[chosen])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
            violated += violations
        if not np.isfinite(total):
            raise FloatingPointError("Eğitim kaybı sonsuz ya da NaN")
        pooled, within = reference_auroc(network, val_data, device)
        history.append({"epoch": epoch, "train_loss": total / STEPS_PER_EPOCH, "violations": violated / STEPS_PER_EPOCH,
                        "val_auroc": pooled, "val_auroc_within": within})
        log(f"  lr={lr:g} epoch {epoch:2d}: eğitim kaybı {total / STEPS_PER_EPOCH:.4f} | "
            f"doğrulama AUROC {pooled:.4f}, sekans içi {within:.4f}")
        if pooled + within > best[0] + 1e-4:
            best = (pooled + within, epoch, copy.deepcopy(network.state_dict()))
        elif epoch - best[1] >= args.patience:
            break
    return best, history


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lr", type=float, nargs="+", default=[3e-5, 1e-4, 3e-4])
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32, help="yığındaki üçlü sayısı")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=SIAMESE_WEIGHTS)
    parser.add_argument("--trainable", nargs="+", default=[TRAINABLE], help="eğitilen blok adları (layer3 layer4 ...)")
    parser.add_argument("--no_augment", action="store_true", help="veri artırmayı kapat")
    parser.add_argument("--bn_train", action="store_true", help="toplu normalizasyonu eğitim kipinde çalıştır")
    parser.add_argument("--run_name", default="siyam_egitimi")
    parser.add_argument("--log_dir")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log = lambda message: print(message, flush=True)  # noqa: E731

    available = set(list_sequences())
    splits = {}
    for part, seed in (("train", 0), ("val", 1)):
        names = [n for n in load_split(part) if n in available]
        log(f"{part}: {len(names)} sekanstan kırpıntı hazırlanıyor")
        splits[part] = build_pair_data([load_sequence(n) for n in names], seed=seed)
        data = splits[part]
        log(f"  görüntü {len(data.images)} | hedef {int(data.is_target.sum())} | hedef olmayan {int((~data.is_target).sum())}")
    groups = scene_groups(splits["train"].names)

    params = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "log_dir"}
    params.update(margin=MARGIN, steps_per_epoch=STEPS_PER_EPOCH, device=device,
                  train_images=len(splits["train"].images), val_images=len(splits["val"].images),
                  train_sequences=splits["train"].names, val_sequences=splits["val"].names,
                  selection="doğrulama AUROC + sekans içi AUROC")
    with Experiment(args.run_name, params, args.log_dir) as run:
        results = {}
        for lr in args.lr:
            best, history = train(splits["train"], splits["val"], groups, lr, args, device, log)
            results[lr] = (best, history)
            run.log_table(f"history_lr{lr:g}", history)
            plot_learning_curve([{"epoch": h["epoch"], "train_loss": h["train_loss"]} for h in history[1:]],
                                run.path(f"loss_lr{lr:g}.png"), train_label="üçlü kayıp (eğitim)")
        longest = max(len(h) for _, h in results.values())
        for key, title, filename in (("val_auroc", "doğrulama AUROC", "val_auroc.png"),
                                     ("val_auroc_within", "doğrulama AUROC (sekans içi)", "val_auroc_within.png")):
            curves = {f"lr={lr:g}": np.array([h[i][key] if i < len(h) else np.nan for i in range(longest)])
                      for lr, (_, h) in results.items()}
            low = min(np.nanmin(v) for v in curves.values())
            plot_curves(np.arange(longest), curves, run.path(filename), "epoch (0 = eğitimsiz)", title,
                        y_limit=(max(0.0, low - 0.03), 1.0))
        chosen = max(results, key=lambda lr: results[lr][0][0])
        (score, epoch, state), history = results[chosen]
        summary = {"chosen_lr": chosen, "best_epoch": epoch,
                   "untrained": {k: history[0][k] for k in ("val_auroc", "val_auroc_within")},
                   "trained": {k: history[epoch][k] for k in ("val_auroc", "val_auroc_within")}}
        run.log_metrics(summary)
        state = {k: v.cpu() for k, v in state.items()}
        torch.save(state, run.path("siam_resnet18.pt"))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, args.out)
        log(f"seçilen lr={chosen:g}, epoch {epoch} | eğitimsiz {summary['untrained']} -> eğitimli {summary['trained']}")
        log(f"ağırlıklar: {args.out}\ndeney kaydı: {run.dir}")


if __name__ == "__main__":
    main()
