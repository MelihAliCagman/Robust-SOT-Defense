"""Eğitilmiş güven modellerini dosyadan yükler (takip sırasında kullanmak için)."""
import json
from pathlib import Path

from core.confidence_net import ConfidenceNet


def load_confidence_model(path):
    """.pt (PyTorch), .npz (NumPy ağı) veya .pkl (scikit-learn; yalnızca kendi ürettiğiniz dosyalar)."""
    suffix = Path(path).suffix
    if suffix == ".pt":
        from core.torch_trainer import TorchConfidenceModel  # PyTorch yalnızca gerektiğinde yüklenir
        return TorchConfidenceModel.load(path, device="cpu")
    if suffix == ".npz":
        from core.numpy_mlp import NumpyMLP
        return NumpyMLP.load(path)
    if suffix == ".pkl":
        return ConfidenceNet.load(path)
    raise ValueError(f"Tanınmayan model dosyası: {path}")


def load_gates(manifest):
    """train_confidence.py'nin gates.json dosyası -> {ad: (model, eşik)}. Model yolları o klasöre göredir."""
    manifest = Path(manifest)
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    return {name: (load_confidence_model(manifest.parent / entry["file"]), float(entry["threshold"]))
            for name, entry in entries.items()}
