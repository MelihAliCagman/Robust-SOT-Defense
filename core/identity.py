"""Kimlik kontrolü: "bulduğum görüntü, ilk karedeki hedefle aynı nesne mi?"

Her yöntem aynı arayüzü taşır:
    set_reference(frame, box)  ilk karedeki TEMİZ hedef (sonradan güncellenmez)
    similarity(frame, box)     adayın referansa benzerliği; büyük değer = daha benzer

  ncc    R0: piksel benzerliği (gri tonlu normalize korelasyon). Eğitim yok.
  renk   renk dağılımı (HSV histogramı) örtüşmesi. Eğitim yok; konum bilgisi taşımaz.
  resnet R1: ImageNet ile önceden eğitilmiş ResNet18'in son katman öncesi özellikleri (512 sayı),
         kosinüs benzerliği. Bu projede eğitilmez.
  siam   R2: aynı ağın eşleştirme verisiyle ince ayarlanmış hali (scripts/train_siamese.py).

Karar eşiği yönteme özgüdür; OTB eğitim sekanslarında belirlenir (scripts/calibrate_identity.py).
"""
import json
from pathlib import Path

import cv2
import numpy as np

from utils.bbox_tools import clip_box

HIST_BINS = (16, 4, 4)  # ton, doygunluk, parlaklık
EMBED_SIZE = 128        # ResNet18'e verilen kare kırpıntının kenarı (piksel); hedefler küçüktür
SIAMESE_WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "siam_resnet18.pt"
THRESHOLDS_FILE = Path(__file__).resolve().parents[1] / "configs" / "identity_thresholds.json"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def crop_box(frame, box):
    """Kutunun görüntü içinde kalan bölümü; 2x2'den küçükse None."""
    height, width = frame.shape[:2]
    if box is None or box[2] <= 0 or box[3] <= 0:
        return None
    x, y, w, h = [int(round(v)) for v in clip_box(box, width, height)]
    patch = frame[y:y + h, x:x + w]
    return patch if patch.shape[0] >= 2 and patch.shape[1] >= 2 else None


def square_image(patch, size=EMBED_SIZE):
    """BGR kırpıntı -> oranı korunarak (ortalama renkle) kareye tamamlanmış size x size RGB görüntü.

    Eğitimde ve takipte aynı fonksiyon kullanılır.
    """
    height, width = patch.shape[:2]
    side = max(height, width)
    mean_color = [int(v) for v in patch.reshape(-1, 3).mean(0)]
    top, left = (side - height) // 2, (side - width) // 2
    square = cv2.copyMakeBorder(patch, top, side - height - top, left, side - width - left,
                                cv2.BORDER_CONSTANT, value=mean_color)
    return cv2.cvtColor(cv2.resize(square, (size, size)), cv2.COLOR_BGR2RGB)


def new_backbone(pretrained=True):
    """Son sınıflandırma katmanı çıkarılmış ResNet18 (çıktı 512 sayı)."""
    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    network.fc = torch.nn.Identity()
    return network


class IdentityModel:
    name = ""
    lowest = -1.0  # karşılaştırılamayan (boş) aday için döndürülen değer

    def __init__(self):
        self.reference = None

    def describe(self, patch):
        raise NotImplementedError

    def compare(self, a, b):
        raise NotImplementedError

    def set_reference(self, frame, box):
        patch = crop_box(frame, box)
        if patch is None:
            raise ValueError(f"Referans kutusu görüntünün dışında: {box}")
        self.reference = self.describe(patch)

    def similarity(self, frame, box):
        if self.reference is None:
            raise RuntimeError("Önce set_reference çağrılmalı")
        patch = crop_box(frame, box)
        return self.lowest if patch is None else self.compare(self.reference, self.describe(patch))


class PixelIdentity(IdentityModel):
    name = "ncc"

    def describe(self, patch):
        return cv2.resize(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), (48, 48))

    def compare(self, a, b):
        return float(cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)[0, 0])


class ColorIdentity(IdentityModel):
    name = "renk"
    lowest = 0.0

    def describe(self, patch):
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist([hsv], [0, 1, 2], None, list(HIST_BINS), [0, 180, 0, 256, 0, 256])
        return histogram / max(float(histogram.sum()), 1e-9)

    def compare(self, a, b):
        """1 - Bhattacharyya uzaklığı: 1 aynı dağılım, 0 hiç ortak renk yok."""
        return float(1.0 - cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


class DeepIdentity(IdentityModel):
    name = "resnet"

    def __init__(self, device=None, backbone=None):
        """backbone: son katmanı çıkarılmış hazır bir ağ verilebilir (ince ayarlı model için)."""
        super().__init__()
        import torch  # PyTorch yalnızca bu yöntem kullanılırsa gerekir

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if backbone is None:
            backbone = new_backbone()
        self.network = backbone.to(self.device).eval()

    def to_input(self, patch):
        """BGR kırpıntı -> ağa verilen (1, 3, S, S) tensör."""
        tensor = (square_image(patch).astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return self.torch.from_numpy(tensor.transpose(2, 0, 1)[None]).to(self.device)

    def describe(self, patch):
        """Birim uzunlukta özellik vektörü."""
        tensor = self.to_input(patch)
        with self.torch.no_grad():
            features = self.network(tensor)[0]
        return self.torch.nn.functional.normalize(features, dim=0)

    def compare(self, a, b):
        return float((a * b).sum())


class SiameseIdentity(DeepIdentity):
    name = "siam"

    def __init__(self, device=None, weights=SIAMESE_WEIGHTS):
        import torch

        if not Path(weights).is_file():
            raise ValueError(f"İnce ayarlı ağırlık yok: {weights} (önce: python scripts/train_siamese.py)")
        backbone = new_backbone(pretrained=False)
        backbone.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))  # kod çalıştırılmaz
        super().__init__(device=device, backbone=backbone)


METHODS = {model.name: model for model in (PixelIdentity, ColorIdentity, DeepIdentity)}  # eğitim gerektirmeyenler
OPTIONAL = {SiameseIdentity.name: SiameseIdentity}  # eğitilmiş ağırlık dosyası gerektirenler


def build_identity(name, **options):
    available = {**METHODS, **OPTIONAL}
    if name not in available:
        raise ValueError(f"Bilinmeyen kimlik yöntemi: {name!r} (seçenekler: {', '.join(available)})")
    return available[name](**options)


def default_identity_name(weights=SIAMESE_WEIGHTS):
    """İnce ayarlı ağırlık bu bilgisayarda varsa "siam", yoksa hazır "resnet" (ağırlık depoda tutulmaz)."""
    return SiameseIdentity.name if Path(weights).is_file() else DeepIdentity.name


def load_identity(name, thresholds_file=THRESHOLDS_FILE):
    """Döner: (kimlik modeli, o yönteme ait karar eşiği)."""
    threshold = float(json.loads(Path(thresholds_file).read_text(encoding="utf-8"))[name])
    return build_identity(name), threshold
