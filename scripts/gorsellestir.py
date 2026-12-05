"""Görselleştirmeler V1, V2, V4, V5 (Ders 9): ağlar ne öğrendi?

  v1  ResNet18'in ilk katman filtreleri; ince ayarda hangi katmanların ağırlığı ne kadar değişti
  v2  Vanilla saliency: kimlik puanının girdi piksellerine duyarlılığı (hazır ve ince ayarlı ağ)
  v4  t-SNE: doğrulama sekanslarının kırpıntılarının gömmeleri, ince ayar öncesi ve sonrası; sayısal ölçü: aynı
      sekanstan hedef kırpıntılarının en yakın 5 komşusunda aynı sekansın oranı (kosinüs)
  v5  Güven modeli Transformer'ının dikkat ağırlıkları: son karenin geçmiş karelere dikkati, güvenilir ve güvenilmez
      kareler için ayrı
Görseller, ağların davranışını anlamaya yardım eder; birer kanıt değildir (özellikle saliency gürültülüdür, t-SNE
sonuçları ayarlara duyarlıdır).

Kullanım:
    python scripts/gorsellestir.py                      (hepsi; çıktı videos/gorseller/)
    python scripts/gorsellestir.py --only v1 v5
    python scripts/gorsellestir.py --only v2 --video videos/geminiCreated/T2_01.mp4 --box 190 88 72 54
"""
import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from configs.tracker_config import Config
from core.backbone import OpenCVTracker
from core.feature_data import FeatureSet
from core.gradcam import saliency_map
from core.identity import SIAMESE_WEIGHTS, DeepIdentity, SiameseIdentity, build_identity, load_identity, new_backbone, square_image
from core.siamese_data import build_pair_data
from core.torch_trainer import TorchConfidenceModel
from scripts.gradcam import collect_examples
from scripts.train_siamese import embed_all
from utils.otb_dataset import list_sequences, load_sequence, load_split
from utils.video_io import read_frames

OUT = ROOT / "videos" / "gorseller"


def save(figure, name):
    OUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT / name, dpi=130, bbox_inches="tight")
    plt.close(figure)
    print("yazıldı:", OUT / name)


def v1():
    """İlk katman filtreleri ve ince ayarda ağırlıkların göreli değişimi."""
    pretrained = new_backbone(pretrained=True)
    tuned = new_backbone(pretrained=False)
    tuned.load_state_dict(torch.load(SIAMESE_WEIGHTS, map_location="cpu", weights_only=True))
    filters = pretrained.conv1.weight.detach().numpy()  # (64, 3, 7, 7)
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1, 1.3]})
    tiles = []
    for kernel in filters:
        kernel = kernel.transpose(1, 2, 0)
        tiles.append((kernel - kernel.min()) / max(float(np.ptp(kernel)), 1e-9))
    rows = [np.hstack([np.pad(t, ((1, 1), (1, 1), (0, 0)), constant_values=1) for t in tiles[r * 8:(r + 1) * 8]]) for r in range(8)]
    left.imshow(np.vstack(rows))
    left.axis("off")
    left.set_title("ResNet18 ilk katman filtreleri (64 adet, 7 x 7)\nkenar, renk ve doku dedektörleri; ince ayarda DEĞİŞMEZ")
    names, changes = [], []
    before, after = pretrained.state_dict(), tuned.state_dict()
    for group in ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4"):
        keys = [k for k in before if k.startswith(group + ".") and "num_batches_tracked" not in k and before[k].dtype.is_floating_point]
        delta = sum(float((after[k] - before[k]).norm() ** 2) for k in keys) ** 0.5
        base = sum(float(before[k].norm() ** 2) for k in keys) ** 0.5
        names.append(group)
        changes.append(delta / base)
    right.bar(names, changes, color=["#9aa5b1"] * 5 + ["#d95f02"])
    right.set_ylabel("ağırlıkların göreli değişimi  ||fark|| / ||önceki||")
    right.set_title("İnce ayarda hangi bloklar değişti?\nyalnızca layer4 eğitildi (diğerleri donuk)")
    for i, v in enumerate(changes):
        right.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    save(figure, "v1_filtreler_ve_degisim.png")
    print("göreli değişim:", {n: round(c, 4) for n, c in zip(names, changes)})


def v2(video, box, start):
    """Saliency: hazır ve ince ayarlı ağ, örnek kırpıntılar."""
    frames = read_frames(video, start=start)
    identity, thr = load_identity("siam")
    cfg = Config(identity_thr=thr)
    examples = collect_examples(frames, box, OpenCVTracker("vit", "vit.onnx"), cfg, identity)
    models = [("hazır ResNet18", build_identity("resnet")), ("eğittiğimiz Siyam", build_identity("siam"))]
    for _, model in models:
        model.set_reference(frames[0], box)
    figure, axes = plt.subplots(1 + len(models), len(examples), figsize=(2.6 * len(examples), 2.9 * (1 + len(models))))
    axes = np.atleast_2d(axes)
    for column, (title, number, patch) in enumerate(examples):
        axes[0, column].imshow(cv2.resize(square_image(patch), (160, 160)))
        axes[0, column].set_title(f"{title}\nkare {number + start}", fontsize=9)
        for row, (label, model) in enumerate(models, 1):
            similarity, saliency = saliency_map(model, patch)
            image = cv2.resize(square_image(patch), (160, 160)).astype(np.float32) / 255
            heat = cv2.resize(saliency, (160, 160))[..., None]
            axes[row, column].imshow(image * (0.35 + 0.65 * heat))
            axes[row, column].set_xlabel(f"benzerlik {similarity:.2f}", fontsize=9)
            if column == 0:
                axes[row, column].set_ylabel(label, fontsize=10)
    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle("V2: vanilla saliency (parlak = puan o piksel değişimine duyarlı; gürültülüdür)")
    figure.tight_layout()
    save(figure, "v2_saliency.png")


def v4(max_points=4000):
    """t-SNE ve aynı sekans komşuluk ölçüsü."""
    from sklearn.manifold import TSNE

    available = set(list_sequences())
    names = [n for n in load_split("val") if n in available]
    data = build_pair_data([load_sequence(n) for n in names], seed=1)
    rng = np.random.default_rng(0)
    keep = np.sort(rng.choice(len(data.images), min(max_points, len(data.images)), replace=False))
    images, target, sequence = data.images[keep], data.is_target[keep], data.sequence[keep]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    networks = {"hazır ResNet18": new_backbone(pretrained=True).to(device)}
    tuned = new_backbone(pretrained=False)
    tuned.load_state_dict(torch.load(SIAMESE_WEIGHTS, map_location="cpu", weights_only=True))
    networks["eğittiğimiz Siyam"] = tuned.to(device)
    figure, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    colors = plt.cm.tab20(np.arange(len(names)) % 20)
    for axis, (label, network) in zip(axes, networks.items()):
        features = embed_all(network, images, device).cpu().numpy()
        similarity = features @ features.T
        np.fill_diagonal(similarity, -2)
        mine = np.flatnonzero(target)
        neighbors = np.argsort(-similarity[mine][:, mine], axis=1)[:, :5]
        same = float((sequence[mine][neighbors] == sequence[mine][:, None]).mean())
        embedded = TSNE(2, perplexity=30, random_state=0, init="pca").fit_transform(features)
        axis.scatter(*embedded[~target].T, s=6, c="#b8b8b8", marker="x", label="hedef olmayan (arka plan, engel)")
        axis.scatter(*embedded[target].T, s=8, c=colors[sequence[target]], label="hedef (renk = sekans)")
        axis.set_title(f"{label}\naynı sekanstan komşu oranı (5 en yakın, yalnızca hedefler): {same:.2f}")
        axis.set_xticks([])
        axis.set_yticks([])
        print(f"{label}: aynı sekans komşu oranı {same:.3f}")
    axes[0].legend(loc="lower left", fontsize=8)
    figure.suptitle("V4: doğrulama kırpıntılarının gömmeleri (t-SNE; görmediğimiz videolar)")
    figure.tight_layout()
    save(figure, "v4_tsne.png")


def v5():
    """Transformer güven modelinin dikkat ağırlıkları."""
    model_path = sorted((ROOT / "experiments").glob("*_k1_nihai"))[-1] / "transformer_seed0.pt"
    model = TorchConfidenceModel.load(model_path, device="cpu")
    network = model.network.eval()
    val = FeatureSet.load(ROOT / "datasets" / "features" / "otb_val.npz")
    X, y, _, _ = val.windows(model.K)
    with torch.no_grad():
        tokens = network.embed(model._tensor(X)) + network.position
        weights, hidden = [], tokens
        for layer in network.encoder.layers:
            normalized = layer.norm1(hidden)
            _, attention = layer.self_attn(normalized, normalized, normalized, need_weights=True, average_attn_weights=True)
            weights.append(attention[:, -1, :].numpy())  # son karenin (karar karesi) geçmiş karelere dikkati
            hidden = layer(hidden)
    figure, axes = plt.subplots(1, len(weights), figsize=(5.5 * len(weights), 4))
    axes = np.atleast_1d(axes)
    positions = np.arange(1 - model.K, 1)
    for axis, attention, number in zip(axes, weights, range(1, len(weights) + 1)):
        axis.bar(positions - 0.2, attention[y == 1].mean(0), 0.4, label="takipçi doğru", color="#1b9e77")
        axis.bar(positions + 0.2, attention[y == 0].mean(0), 0.4, label="takipçi yanlış", color="#d95f02")
        axis.set_title(f"katman {number}")
        axis.set_xlabel("şimdiden kaç kare önce")
        axis.set_ylabel("ortalama dikkat ağırlığı")
        print(f"katman {number} dikkat (doğru): {np.round(attention[y == 1].mean(0), 3)} | (yanlış): {np.round(attention[y == 0].mean(0), 3)}")
    axes[0].legend()
    figure.suptitle("V5: Transformer güven modeli, karar karesinin geçmiş karelere dikkati (4 başın ortalaması)")
    figure.tight_layout()
    save(figure, "v5_dikkat.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=["v1", "v2", "v4", "v5"], default=["v1", "v2", "v4", "v5"])
    parser.add_argument("--video", default=str(ROOT / "videos" / "geminiCreated" / "T2_01.mp4"))
    parser.add_argument("--box", type=float, nargs=4, default=[190, 88, 72, 54])
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    if "v1" in args.only:
        v1()
    if "v2" in args.only:
        v2(args.video, args.box, args.start)
    if "v5" in args.only:
        v5()
    if "v4" in args.only:
        v4()


if __name__ == "__main__":
    main()
