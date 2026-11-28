"""Hazır (donuk) takipçi sarmalayıcısı: OpenCV ViT veya Nano.

Arayüz: init(frame, box) ve update(frame) -> (ok, box, score). Bu arayüz korunursa takipçi değiştirilebilir.
Not: OpenCV tepki haritasını dışarı vermez, bu yüzden PSR hesaplanamaz.
"""
import cv2


class OpenCVTracker:
    def __init__(self, kind="vit", model_path="vit.onnx", nano_backbone=None, nano_head=None):
        self.kind, self.model_path = kind, model_path
        self.nano_backbone, self.nano_head = nano_backbone, nano_head
        self.tracker = None
        self._empty_box = None  # takipçinin döndürdüğü alanı sıfır kutu (varsa)

    def _create(self):
        if self.kind == "vit":
            params = cv2.TrackerVit_Params()
            params.net = self.model_path
            return cv2.TrackerVit_create(params)
        params = cv2.TrackerNano_Params()
        params.backbone, params.neckhead = self.nano_backbone, self.nano_head
        return cv2.TrackerNano_create(params)

    def spawn(self):
        """Aynı ayarlarla, henüz başlatılmamış ikinci bir takipçi (bu nesnenin durumuna dokunmaz)."""
        return OpenCVTracker(self.kind, self.model_path, self.nano_backbone, self.nano_head)

    def init(self, frame, box):
        """Takipçiyi sıfırdan oluşturup verilen kutuya kilitler. box: [x, y, w, h]"""
        self.tracker = self._create()
        self.tracker.init(frame, tuple(int(round(v)) for v in box))
        self._empty_box = None

    def update(self, frame):
        """Döner: (başarılı mı, [x, y, w, h], güven skoru).

        OpenCV takipçisi alanı sıfır bir kutuya düşebilir; sonraki çağrıda o kutunun çevresinden
        boş görüntü kesip çöker. Böyle bir kutudan sonra takipçi yeniden başlatılana (init) kadar
        çalıştırılmaz ve "başarısız" döner.
        """
        if self._empty_box is not None:
            return False, list(self._empty_box), 0.0
        ok, box = self.tracker.update(frame)
        box = [float(v) for v in box]
        if box[2] <= 0 or box[3] <= 0:
            self._empty_box = box
        return bool(ok), box, float(self.tracker.getTrackingScore())
