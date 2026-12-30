"""Demo penceresinin görüntüsü: üstte takipçi ve sistem yan yana, altta sistemin o an ne yaptığı.

Yalnızca çizim yapar; takip kararlarını etkilemez. OpenCV Türkçe harf çizemediği için yazılar Pillow ile yazılır.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1600, 900
PANEL_W, PANEL_H = 800, 450
TIMELINE = (40, 742, WIDTH - 80, 128)  # x, y, genişlik, yükseklik
# bu olaylarda kimlik benzerliği takibin sürmesi kararını etkilemez, yalnızca bilgi için gösterilir
INFORMATION_ONLY = ("baslangic", "takip", "supheli")  # trace["identity_used"] varsa kimlik yine de karar verir

BACKGROUND, TEXT, MUTED = (24, 27, 33), (235, 238, 242), (140, 148, 160)
GREEN, RED, YELLOW = (60, 200, 110), (240, 75, 70), (245, 200, 60)
CYAN, GRAY, BLUE, ORANGE = (70, 205, 225), (175, 175, 175), (90, 160, 245), (245, 150, 60)

# olay: (kısa başlık, açıklama)
EVENTS = {
    "baslangic": ("Hedef seçildi", "İlk karedeki temiz görüntü hafızaya alındı. Kimlik kontrolü hep bununla karşılaştırır."),
    "takip": ("Takipçiye güveniliyor", "Skor eşiğin üstünde: kutu takipçiden alınıyor, Kalman filtresi güncelleniyor."),
    "supheli": ("Şüpheli kare", "Skor eşiğin altında; kapanma henüz ilan edilmedi."),
    "kimlik_supheli": ("Kimlik şüpheli", "Skor yüksek ama kutu ilk hedefe yeterince benzemiyor; bekleniyor."),
    "kimlik_kayboldu": ("Yanlış hedef", "Kutu art arda birkaç karede hedefe benzemedi: hedef yeniden aranıyor."),
    "kapandi": ("Hedef kapandı", "Skor eşiğin altına düştü: kutu artık Kalman filtresinin tahmini."),
    "arama_kapali": ("Tahmin", "Arama kapalı: kutu Kalman tahmini."),
    "aday_yok": ("Aranıyor", "Arama penceresinde aranan görüntüye yeterince benzeyen yer yok."),
    "kimlik_reddetti": ("Aday reddedildi", "Benzeyen yer bulundu ama kimlik ağı \"bu aynı hedef değil\" dedi."),
    "takipci_onaylamadi": ("Aday reddedildi", "Kimlik kontrolünden geçen adayda takipçi yeterli skor vermedi."),
    "bulundu": ("Hedef yeniden bulundu", "Aday hem kimlik kontrolünden hem takipçi doğrulamasından geçti."),
    "takipci_dondu": ("Takipçi toparlandı", "Arkada çalışan takipçi hedefi yeniden yakaladı; kimlik kontrolü onayladı."),
    "vazgecildi": ("Arama bırakıldı", "Hedef çok uzun süredir görünmüyor."),
}


@dataclass
class FrameInfo:
    """Bir karenin gösterilecek bilgileri."""

    number: int            # ekranda görünen kare numarası (1'den başlar)
    total: int             # videodaki son karenin numarası
    length: int            # bu koşuda işlenecek kare sayısı (zaman çizgisinin genişliği)
    baseline: dict         # takipçi tek başına: box, score
    system: dict           # sistem: box, state, score, ncc
    trace: dict            # core.pipeline.iterate_pipeline gözlemleri
    similarity: float      # gösterilen kimlik benzerliği; yoksa None
    similarity_of: str     # "kutu" ya da "en iyi aday"
    shadow_similarity: float = None  # arkadaki takipçi güveniliyor ama kimlik reddediyorsa onun benzerliği


def load_font(size, bold=False):
    """Türkçe harfleri olan bir yazı tipi: Windows'ta Segoe UI, yoksa matplotlib ile gelen DejaVu."""
    windows = Path(r"C:\Windows\Fonts") / ("segoeuib.ttf" if bold else "segoeui.ttf")
    if windows.is_file():
        return ImageFont.truetype(str(windows), size)
    import matplotlib

    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def fit_frame(frame, width, height):
    """Kareyi oranını koruyarak alana sığdırır. Döner: (alan görüntüsü, ölçek, sol boşluk, üst boşluk)."""
    scale = min(width / frame.shape[1], height / frame.shape[0])
    new_w, new_h = int(round(frame.shape[1] * scale)), int(round(frame.shape[0] * scale))
    canvas = np.zeros((height, width, 3), np.uint8)
    left, top = (width - new_w) // 2, (height - new_h) // 2
    canvas[top:top + new_h, left:left + new_w] = cv2.resize(frame, (new_w, new_h))
    return canvas, scale, left, top


class DemoView:
    def __init__(self, score_thr, identity_thr, identity_name):
        """identity_thr, identity_name: kimlik kontrolü kapalıysa None."""
        self.score_thr, self.identity_thr, self.identity_name = score_thr, identity_thr, identity_name
        self.fonts = {key: load_font(size, bold) for key, size, bold in
                      (("big", 34, True), ("head", 22, True), ("body", 21, False), ("small", 17, False))}

    # --- yardımcılar ---
    @staticmethod
    def _bgr(color):
        return color[::-1]

    def _box(self, panel, box, geometry, color, thickness=2, dashed=False):
        if box is None or box[2] <= 0:
            return None
        scale, left, top = geometry
        x1, y1 = int(box[0] * scale + left), int(box[1] * scale + top)
        x2, y2 = int((box[0] + box[2]) * scale + left), int((box[1] + box[3]) * scale + top)
        if not dashed:
            cv2.rectangle(panel, (x1, y1), (x2, y2), self._bgr(color), thickness)
        else:
            for (ax, ay), (bx, by) in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)),
                                       ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
                length = max(1, int(np.hypot(bx - ax, by - ay)))
                for start in range(0, length, 14):
                    stop = min(start + 8, length)
                    point = lambda d: (int(ax + (bx - ax) * d / length), int(ay + (by - ay) * d / length))  # noqa: E731
                    cv2.line(panel, point(start), point(stop), self._bgr(color), thickness)
        return x1, y1, x2, y2

    def video_panels(self, frame, info, show_inside):
        """Üstteki iki video alanı (BGR) ve sağ alandaki aday etiketleri [(x, y, yazı)]."""
        left, scale, off_x, off_y = fit_frame(frame, PANEL_W, PANEL_H)
        right = left.copy()
        geometry = (scale, off_x, off_y)
        self._box(left, info.baseline["box"], geometry, BLUE, 3)
        labels = []
        occluded = info.system["state"] != 0
        if show_inside:
            self._box(right, info.trace.get("window"), geometry, YELLOW, 3, dashed=True)
            if occluded:
                self._box(right, info.trace.get("shadow"), geometry, GRAY, 2, dashed=True)
            seen = []
            for box, similarity in sorted(info.trace.get("candidates", []),
                                          key=lambda c: -1 if c[1] is None else -c[1])[:3]:
                corner = self._box(right, box, geometry, CYAN, 2)
                if corner and similarity is not None and all(abs(corner[1] - y) > 24 for y in seen):
                    seen.append(corner[1])
                    labels.append((PANEL_W + corner[0] + 3, max(0, corner[1] - 26), f"{similarity:.2f}"))
        self._box(right, info.system["box"], geometry, RED if occluded else GREEN, 3)
        return np.hstack([left, right]), labels

    def _meter(self, draw, x, y, title, value, threshold, information_only=False):
        """information_only: değer şu an karar vermiyor; çubuk gri çizilir ve bu yazılır."""
        draw.text((x, y), title, font=self.fonts["body"], fill=TEXT)
        bar_y, width = y + 34, 360
        draw.rectangle([x, bar_y, x + width, bar_y + 20], fill=(52, 57, 68))
        if value is None:
            draw.text((x + width + 14, bar_y - 5), "—", font=self.fonts["head"], fill=MUTED)
        else:
            good = threshold is None or value >= threshold
            filled = int(width * float(np.clip(value, 0, 1)))
            color = (125, 133, 146) if information_only else (GREEN if good else RED)
            draw.rectangle([x, bar_y, x + filled, bar_y + 20], fill=color)
            draw.text((x + width + 14, bar_y - 5), f"{value:.2f}", font=self.fonts["head"],
                      fill=MUTED if information_only else TEXT)
        if threshold is not None:
            mark = x + int(width * threshold)
            draw.line([mark, bar_y - 6, mark, bar_y + 26], fill=MUTED if information_only else YELLOW, width=3)
            caption = (f"bilgi amaçlı: şu an karar vermiyor (eşik {threshold:.2f})" if information_only
                       else f"sarı çizgi: eşik {threshold:.2f}")
            draw.text((x, bar_y + 26), caption, font=self.fonts["small"], fill=MUTED)

    def _crop(self, image, draw, frame_crop, x, y, title):
        draw.text((x, y), title, font=self.fonts["small"], fill=MUTED)
        draw.rectangle([x, y + 28, x + 168, y + 178], outline=(70, 76, 90))
        if frame_crop is not None and frame_crop.size:
            fitted = fit_frame(frame_crop, 166, 148)[0]
            image.paste(Image.fromarray(cv2.cvtColor(fitted, cv2.COLOR_BGR2RGB)), (x + 1, y + 29))

    def _wrap(self, draw, text, x, y, width, font, fill):
        line = ""
        for word in text.split():
            trial = f"{line} {word}".strip()
            if draw.textlength(trial, font=font) > width and line:
                draw.text((x, y), line, font=font, fill=fill)
                line, y = word, y + font.size + 6
            else:
                line = trial
        draw.text((x, y), line, font=font, fill=fill)

    def _timeline(self, draw, history, total):
        x, y, width, height = TIMELINE
        draw.rectangle([x, y, x + width, y + height], fill=(34, 38, 47))
        step = width / max(1, total - 1)
        for i, entry in enumerate(history):
            if entry["occluded"]:
                draw.rectangle([x + i * step, y, x + (i + 1) * step, y + height], fill=(86, 40, 42))
        level = lambda v: y + height - 4 - float(np.clip(v, 0, 1)) * (height - 8)  # noqa: E731
        draw.line([x, level(self.score_thr), x + width, level(self.score_thr)], fill=(120, 105, 50), width=1)
        for key, color in (("score", ORANGE), ("similarity", CYAN)):
            previous = None
            for i, entry in enumerate(history):
                if entry[key] is None:
                    previous = None
                    continue
                point = (x + i * step, level(entry[key]))
                if previous:
                    draw.line([previous, point], fill=color, width=2)
                previous = point
        legend = [("takipçi skoru (sistem)", ORANGE), ("kimlik benzerliği", CYAN), ("kırmızı alan: hedef kapalı", RED),
                  ("sarı çizgi: skor eşiği", YELLOW)]
        position = x
        for label, color in legend:
            draw.rectangle([position, y - 20, position + 14, y - 8], fill=color)
            draw.text((position + 21, y - 27), label, font=self.fonts["small"], fill=MUTED)
            position += 46 + int(draw.textlength(label, font=self.fonts["small"]))

    # --- ana çizim ---
    def render(self, frame, info, history, crops, show_inside=True, footer=""):
        """crops: {"referans", "aranan", "simdi"} -> BGR kırpıntı veya None. Döner: BGR görüntü."""
        panels, labels = self.video_panels(frame, info, show_inside)
        canvas = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        canvas[:] = self._bgr(BACKGROUND)
        canvas[:PANEL_H] = panels
        cv2.line(canvas, (PANEL_W, 0), (PANEL_W, PANEL_H), self._bgr(BACKGROUND), 3)
        image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image)

        occluded = info.system["state"] != 0
        for x, title, color in ((10, f"VitTrack tek başına   skor {info.baseline['score']:.2f}", BLUE),
                                (PANEL_W + 10, "Bizim sistem   " + ("HEDEF KAPALI" if occluded else "TAKİP"),
                                 RED if occluded else GREEN)):
            draw.rectangle([x, 8, x + 20 + draw.textlength(title, font=self.fonts["head"]), 44], fill=(0, 0, 0))
            draw.text((x + 10, 11), title, font=self.fonts["head"], fill=color)
        for x, y, text in labels:
            draw.text((x, y), text, font=self.fonts["small"], fill=CYAN, stroke_width=2, stroke_fill=(0, 0, 0))
        if show_inside:
            legend = [("sistemin kutusu", RED if occluded else GREEN)]
            if info.trace.get("window"):  # arama yapılan kare (kapalıyken ve yeniden bulunduğu karede)
                legend += [("arama penceresi", YELLOW), ("adaylar + kimlik puanı", CYAN)]
            if occluded and info.trace.get("shadow"):
                legend.append(("arkadaki takipçi", GRAY))
            position = PANEL_W + 10
            for label, color in legend:
                length = draw.textlength(label, font=self.fonts["small"])
                draw.rectangle([position - 5, PANEL_H - 29, position + length + 5, PANEL_H - 3], fill=(0, 0, 0))
                draw.text((position, PANEL_H - 28), label, font=self.fonts["small"], fill=color)
                position += int(length) + 18

        # sol: durum ve açıklama
        title, explanation = EVENTS.get(info.trace.get("event"), ("", ""))
        draw.text((30, 460), title, font=self.fonts["big"], fill=RED if occluded else GREEN)
        self._wrap(draw, explanation, 30, 508, 470, self.fonts["body"], TEXT)
        if info.shadow_similarity is not None:
            warning = ("Arkadaki takipçinin skoru yeterli, ama gösterdiği yer kimlik kontrolünden geçmedi "
                       f"(benzerlik {info.shadow_similarity:.2f}): ona dönülmüyor.")
            self._wrap(draw, warning, 30, 594, 470, self.fonts["small"], YELLOW)
        status = f"kare {info.number}/{info.total}"
        verify = info.trace.get("verify_score")
        if verify is not None:
            status += f"   |   adayda takipçi skoru {verify:.2f}"
        draw.text((30, 664), status, font=self.fonts["small"], fill=MUTED)

        # orta: göstergeler
        shadow = " (arkada çalışıyor)" if occluded else ""
        self._meter(draw, 540, 462, "Takipçi güven skoru" + shadow, info.system["score"], self.score_thr)
        name = {"siam": "eğittiğimiz Siyam ResNet18", "resnet": "hazır ResNet18"}.get(self.identity_name,
                                                                                  self.identity_name)
        label = "Kimlik kontrolü kapalı" if self.identity_name is None else f"Aynı hedef mi? ({info.similarity_of})"
        passive = info.trace.get("event") in INFORMATION_ONLY and not info.trace.get("identity_used")
        self._meter(draw, 540, 562, label, info.similarity, self.identity_thr, passive)
        if self.identity_name is not None:
            draw.text((540, 664), f"kimlik ağı: {name}", font=self.fonts["small"], fill=MUTED)

        # sağ: görüntüler
        for column, (key, title) in enumerate((("referans", "ilk görünüm (hafıza)"), ("aranan", "aranan görüntü"),
                                               ("simdi", "şu an: " + ("aday" if occluded else "kutu")))):
            self._crop(image, draw, crops.get(key), 1032 + column * 186, 462, title)

        self._timeline(draw, history, info.length)
        if footer:
            draw.text((40, HEIGHT - 26), footer, font=self.fonts["small"], fill=MUTED)
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
