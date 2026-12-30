"""Yeni sürüm: SAM 2.1-tiny çekirdeği + kimlik kontrollü aday seçimi ve bellek yönetimi.

Hazır olan: SAM 2.1-tiny (Meta). Her karede üç aday maske, her aday için bir kalite tahmini ve
"hedef görünüyor mu" skoru verir. Eğitilmedi, ağırlıkları değiştirilmedi.
Bizim eklediğimiz: hangi adayın hedef sayılacağı, hangi karenin belleğe yazılacağı ve hedefin ne zaman kayıp
ilan edileceği. Kararlar Kalman tahminine ve eğittiğimiz Siyam ResNet18'e (core/identity.py) dayanır:

- Hedef takip edilirken en iyi aday hareketle uyuşuyorsa kabul edilir.
- Aday aniden başka bir yere sıçrıyorsa yalnızca kimlik kontrolünden geçerse kabul edilir.
- Hedef kayıpken geri dönüş kimlik kontrolü ister; kimliği onaylanmayan ama art arda görülen aday
  PERSIST kare sonra kabul edilir (görünümü çok değişen hedef sonsuza kadar kaybedilmesin).
- Kabul edilmeyen ya da kalitesi düşük kare belleğe yazılmaz.

Gereken dosyalar (git'te yok): models/sam2_kod/ (SAM 2 deposunun sam2 paketi) ve models/sam2.1_hiera_tiny.pt.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from core.identity import IMAGENET_MEAN, IMAGENET_STD, crop_box, square_image
from core.kalman_tracker import Kalman2D
from utils.bbox_tools import iou

MODELS = Path(__file__).resolve().parents[1] / "models"
SAM2_CODE, SAM2_WEIGHTS = MODELS / "sam2_kod", MODELS / "sam2.1_hiera_tiny.pt"
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
IMAGE_SIZE = 512     # SAM 2'ye verilen kare görüntünün kenarı (1024 daha doğru ama yaklaşık 4 kat yavaş)
MEMORY = 15          # bellekte tutulan en fazla kare
JUMP_IOU = 0.1       # hareket tahminiyle örtüşme bunun altındaysa aday "sıçramış" sayılır
MEMORY_QUALITY = 0.5  # kalite tahmini bunun altındaki kare belleğe yazılmaz
JUMP_MARGIN = 0.1    # sıçrayan aday, yerinde duran adaydan en az bu kadar daha çok benzemeli
PERSIST = 10         # kimliği onaylanmayan aday art arda bu kadar kare görülürse kabul edilir


def load_sam2(size=IMAGE_SIZE, device="cuda"):
    """Hazır SAM 2.1-tiny modelini yükler."""
    for needed in (SAM2_CODE / "sam2", SAM2_WEIGHTS):
        if not needed.exists():
            raise SystemExit(f"SAM 2 dosyası eksik: {needed}")
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Yeni sürüm NVIDIA ekran kartı (CUDA) ister")
    if str(SAM2_CODE) not in sys.path:
        sys.path.insert(0, str(SAM2_CODE))
    from sam2.build_sam import build_sam2_video_predictor

    model = build_sam2_video_predictor(SAM2_CONFIG, str(SAM2_WEIGHTS), device=device,
                                       hydra_overrides_extra=[f"++model.image_size={size}"])
    decoder, original = model.sam_mask_decoder, model.sam_mask_decoder.forward

    def forward(*args, **kwargs):  # aday başına nesne belirteci, seçimden sonra gerekir
        output = original(*args, **kwargs)
        model.candidate_tokens = output[2]
        return output

    decoder.forward = forward
    return model


class Sam2Tracker:
    """init(frame, box); update(frame) -> (görünüyor mu, [x, y, w, h], kalite).

    trace: son karenin ayrıntıları (demo gösterir, kararları etkilemez): event, object_score, quality,
    candidates [(kutu, kimlik benzerliği veya None)], predicted, mask (bool, SAM 2 çözünürlüğünde veya None).
    event: baslangic | takip | sicrama_red | sicrama_kabul | dondu | israr | gorunmuyor | kimlik_reddetti
    """

    def __init__(self, model, identity, identity_thr):
        self.model, self.identity, self.identity_thr = model, identity, identity_thr
        self.mean = torch.tensor(IMAGENET_MEAN, device=model.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=model.device).view(1, 3, 1, 1)
        self.trace = {}

    # --- SAM 2 ile konuşan bölüm ---
    def _features(self, frame):
        size = self.model.image_size
        image = torch.from_numpy(frame).to(self.model.device).permute(2, 0, 1)[None].flip(1).float() / 255
        image = torch.nn.functional.interpolate(image, size=(size, size), mode="bilinear", antialias=True,
                                                align_corners=False)
        return self.model._prepare_backbone_features(self.model.forward_image((image - self.mean) / self.std))[1:]

    def _mask_boxes(self, logits):
        """(M, h, w) maske skorları -> görüntü pikselinde kutular; boş maskede None."""
        count, height, width = logits.shape
        filled, scale_x, scale_y = logits > 0, self.width / width, self.height / height
        columns, rows = filled.any(1).cpu().numpy(), filled.any(2).cpu().numpy()
        boxes = []
        for i in range(count):
            x, y = np.flatnonzero(columns[i]), np.flatnonzero(rows[i])
            boxes.append(None if len(x) == 0 else [x[0] * scale_x, y[0] * scale_y, (x[-1] + 1 - x[0]) * scale_x,
                                                   (y[-1] + 1 - y[0]) * scale_y])
        return boxes

    def _candidates(self, frame):
        """Bellekle koşullanmış üç aday. Döner: (özellikler, düşük ve yüksek çöz. maskeler, kaliteler, nesne skoru)."""
        model, memory = self.model, self.memory[-MEMORY:]
        now = max(self.count, len(memory) + 1)
        recent = {now - (len(memory) - i): entry for i, entry in enumerate(memory)}  # sanki hemen önceki kareler
        with torch.autocast(model.device.type, dtype=torch.bfloat16):
            features, positions, sizes = self._features(frame)
            conditioned = model._prepare_memory_conditioned_features(
                now, False, features[-1:], positions[-1:], sizes[-1:],
                {"cond_frame_outputs": {0: self.first}, "non_cond_frame_outputs": recent}, now + 1)
            fine = [f.permute(1, 2, 0).view(1, f.size(2), *s) for f, s in zip(features[:-1], sizes[:-1])]
            low, high, quality, _, _, _, present = model._forward_sam_heads(conditioned, None, None, fine, True)
        return (features, sizes), low[0], high, quality[0].float().cpu().numpy(), present

    def _remember(self, encoded, high, k, present):
        model, (features, sizes) = self.model, encoded
        with torch.autocast(model.device.type, dtype=torch.bfloat16):
            spatial, position = model._encode_new_memory(features, sizes, high[:, k:k + 1], present, False)
            visible = (present > 0).float()
            pointer = visible * model.obj_ptr_proj(model.candidate_tokens[:, k]) + (1 - visible) * model.no_obj_ptr
        self.memory = (self.memory + [{"maskmem_features": spatial, "maskmem_pos_enc": position,
                                       "obj_ptr": pointer}])[-MEMORY:]

    # --- bizim karar katmanımız ---
    def _similarities(self, frame, boxes):
        """Her kutunun ilk karedeki hedefe benzerliği (Siyam ağ, tek seferde); karşılaştırılamayan kutuda -1."""
        result, places, tensors = [-1.0] * len(boxes), [], []
        for i, box in enumerate(boxes):
            patch = crop_box(frame, box)
            if patch is not None:
                places.append(i)
                tensors.append(((square_image(patch).astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD)
                               .transpose(2, 0, 1))
        if places:
            described = self.identity.network(torch.from_numpy(np.stack(tensors)).to(self.identity.device)).float()
            described = torch.nn.functional.normalize(described, dim=1)
            for i, value in zip(places, (described @ self.identity.reference.float()).cpu().numpy()):
                result[i] = float(value)
        return result

    def _fit(self, box):
        """Maske kutusunu, ilk karede seçilen kutunun maskeye göre konum ve oranına çevirir."""
        dx, dy, width, height = self.shape
        return [box[0] + dx * box[2], box[1] + dy * box[3], width * box[2], height * box[3]]

    @torch.inference_mode()
    def init(self, frame, box):
        self.height, self.width = frame.shape[:2]
        self.count, self.memory, self.missing = 0, [], 0
        self.pending, self.pending_box = 0, None
        x, y, w, h = box
        model, size = self.model, self.model.image_size
        corners = torch.tensor([[[x * size / self.width, y * size / self.height],
                                 [(x + w) * size / self.width, (y + h) * size / self.height]]],
                               dtype=torch.float32, device=model.device)
        prompt = {"point_coords": corners,
                  "point_labels": torch.tensor([[2, 3]], dtype=torch.int32, device=model.device)}
        with torch.autocast(model.device.type, dtype=torch.bfloat16):
            features, positions, sizes = self._features(frame)
            output = model.track_step(0, True, features, positions, sizes, prompt, None,
                                      {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}, 1)
        self.first = {key: output[key] for key in ("maskmem_features", "maskmem_pos_enc", "obj_ptr")}
        masks = output["pred_masks"][0]
        found = self._mask_boxes(masks)[0]
        self.shape = (0, 0, 1, 1)
        if found is not None and iou(found, box) > 0.3:
            self.shape = ((x - found[0]) / found[2], (y - found[1]) / found[3], w / found[2], h / found[3])
        self.kalman, self.last = Kalman2D(list(box)), list(box)
        self.identity.set_reference(frame, box)
        self.trace = {"event": "baslangic", "object_score": float(output["object_score_logits"]), "quality": 1.0,
                      "candidates": [], "predicted": list(box), "mask": (masks[0] > 0).cpu().numpy()}

    @torch.inference_mode()
    def update(self, frame):
        self.count += 1
        encoded, low, high, quality, present = self._candidates(frame)
        boxes = [None if b is None else self._fit(b) for b in self._mask_boxes(low)]
        predicted = self.kalman.predict(damp=self.missing > 0)
        usable = [i for i, b in enumerate(boxes) if b is not None]
        near = [0.0 if b is None else max(iou(b, predicted), iou(b, self.last)) for b in boxes]
        chosen, event, similar = None, "gorunmuyor", None
        if float(present) > 0 and usable:
            best = max(usable, key=lambda i: quality[i])
            if self.missing == 0 and near[best] > JUMP_IOU:
                chosen, event = best, "takip"
            else:
                similar = self._similarities(frame, boxes)
                event = "kimlik_reddetti"
                if self.missing == 0:  # en iyi aday aniden başka yere sıçradı
                    steady = [i for i in usable if near[i] > JUMP_IOU]
                    stay = max(steady, key=lambda i: quality[i]) if steady else None
                    same = similar[best] >= self.identity_thr
                    if stay is not None and not (same and similar[best] > similar[stay] + JUMP_MARGIN):
                        chosen, event = stay, "sicrama_red"
                    elif same:
                        chosen, event = best, "sicrama_kabul"
                else:                  # hedef kayıptı: geri dönüş kimlik ister
                    same = [i for i in usable if similar[i] >= self.identity_thr]
                    if same:
                        chosen, event = max(same, key=lambda i: quality[i]), "dondu"
            if chosen is None:         # kimlik onaylamıyor ama aynı aday ısrarla görülüyor olabilir
                repeated = self.pending_box is not None and iou(boxes[best], self.pending_box) > 0.3
                self.pending = self.pending + 1 if repeated and quality[best] > 0.8 else 0
                self.pending_box = boxes[best]
                if self.pending >= PERSIST:
                    chosen, event = best, "israr"
        self.trace = {"event": event, "object_score": float(present), "predicted": list(map(float, predicted)),
                      "quality": float(quality[chosen]) if chosen is not None else 0.0,
                      "candidates": [(boxes[i], None if similar is None else similar[i]) for i in usable],
                      "mask": (low[chosen] > 0).cpu().numpy() if chosen is not None else None}
        if chosen is None:
            self.missing += 1
            return False, [float(v) for v in predicted], 0.0
        self.pending, self.pending_box = 0, None
        if quality[chosen] > MEMORY_QUALITY:
            self._remember(encoded, high, chosen, present)
        self.missing, self.last = 0, boxes[chosen]
        self.kalman.update(boxes[chosen])
        return True, boxes[chosen], float(quality[chosen])


def mask_overlay(frame, mask, color=(110, 200, 60), strength=0.45):
    """Maskeyi karenin üstüne yarı saydam boyar (yalnızca gösterim)."""
    if mask is None:
        return frame
    full = cv2.resize(mask.astype(np.uint8), (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR) > 0
    painted = frame.copy()
    painted[full] = (painted[full] * (1 - strength) + np.array(color) * strength).astype(np.uint8)
    return painted
