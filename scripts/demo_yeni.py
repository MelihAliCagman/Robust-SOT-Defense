"""Yeni sürümün demosu: solda VitTrack tek başına, sağda SAM 2 çekirdekli sistemimiz.

Kullanım:
    python scripts/demo_yeni.py videos/ornek.mp4                                (hedefi fareyle seçin, Enter)
    python scripts/demo_yeni.py videos/ornek.mp4 --start 21 --box 72 370 142 52  (seçim yapmadan başlar)
    python scripts/demo_yeni.py videos/ornek.mp4 --box X Y W H --save demo.mp4 --headless

Tuşlar scripts/demo.py ile aynıdır: Boşluk durdur | E tek kare | Y yavaş | K iç işleyiş | P akıcı tekrar |
R yeni hedef | Esc çık. Takip kararları core/sam2_tracker.py'de verilir; demo onları yalnızca gösterir.
NVIDIA ekran kartı ister. Eski sürümün demosu: scripts/demo.py.
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from core.backbone import OpenCVTracker
from core.identity import crop_box, load_identity
from core.pipeline import LOST_BOX
from core.sam2_tracker import Sam2Tracker, load_sam2, mask_overlay
from demo import SHOWN_SIZE, WINDOW, play, select
from utils.demo_view import (BACKGROUND, BLUE, CYAN, GREEN, HEIGHT, MUTED, ORANGE, PANEL_H, PANEL_W, RED, TEXT,
                             TIMELINE, WIDTH, YELLOW, DemoView, FrameInfo, fit_frame)
from utils.video_io import read_frames

VISIBLE = 0.5  # SAM 2'nin "hedef görünüyor" olasılığı için sınır (nesne skoru 0)
EVENTS = {
    "baslangic": ("Hedef seçildi", "İlk karedeki hedef belleğe alındı. Siyam ağ hep bu görüntüyle karşılaştırır."),
    "takip": ("Hedef takip ediliyor", "SAM 2 hedefi buldu, yeri hareket tahminiyle uyuşuyor. Bu kare belleğe eklenebilir."),
    "sicrama_red": ("Sıçrama reddedildi", "En iyi aday aniden başka bir yere atladı. Hareketle uyuşan adayda kalındı."),
    "sicrama_kabul": ("Sıçrama onaylandı", "Aday uzakta, ama Siyam ağ \"aynı hedef\" dedi."),
    "dondu": ("Hedef yeniden bulundu", "Aday ilk karedeki hedefe yeterince benziyor: Siyam ağ onayladı."),
    "israr": ("Hedef yeniden bulundu", "Görünümü değişmiş, ama aynı aday art arda 10 kare boyunca görüldü."),
    "gorunmuyor": ("Hedef kapandı", "SAM 2 hedefi görmüyor. Kutu Kalman filtresinin tahmini, bellek korunuyor."),
    "kimlik_reddetti": ("Aday reddedildi", "Bir aday var ama Siyam ağ \"bu aynı hedef değil\" dedi."),
}


class NewSession:
    """demo.play'in beklediği arayüz: VitTrack ile yeni sistemi aynı karelerde birlikte yürütür."""

    def __init__(self, frames, box, baseline, system):
        self.frames, self.box, self.system = frames, [float(v) for v in box], system
        self.baseline = baseline
        self.baseline.init(frames[0], self.box)
        self.pool = ThreadPoolExecutor(max_workers=1)  # VitTrack işlemcide, sistem ekran kartında aynı anda çalışır
        self.index, self.history = -1, []
        self.reference_crop = crop_box(frames[0], self.box).copy()

    def finished(self):
        return self.index + 1 >= len(self.frames)

    def close(self):
        self.pool.shutdown(wait=True)

    def step(self, first_number=1):
        self.index += 1
        frame = self.frames[self.index]
        if self.index == 0:
            self.system.init(frame, self.box)
            visible, box, baseline = True, list(self.box), {"box": list(self.box), "score": 1.0}
        else:
            pending = self.pool.submit(self.baseline.update, frame)
            visible, box, _ = self.system.update(frame)
            ok, other, score = pending.result()
            baseline = {"box": other if ok else list(LOST_BOX), "score": score}
        trace = dict(self.system.trace)
        presence = float(1 / (1 + np.exp(-np.clip(trace["object_score"], -30, 30))))
        ranked = [c for c in trace["candidates"] if c[1] is not None]
        if visible:
            similarity, of, shown = self.system.identity.similarity(frame, box), "kutu", crop_box(frame, box)
        elif ranked:
            best, similarity = max(ranked, key=lambda c: c[1])
            of, shown = "en iyi aday", crop_box(frame, best)
        else:
            similarity, of, shown = None, "aday yok", None
        self.history.append({"score": presence, "similarity": similarity, "occluded": not visible})
        result = {"box": box, "state": 0 if visible else 1, "score": presence}
        info = FrameInfo(first_number + self.index, first_number + len(self.frames) - 1, len(self.frames), baseline,
                         result, trace, similarity, of)
        return frame, info, {"referans": self.reference_crop, "simdi": shown}


class NewView(DemoView):
    def __init__(self, identity_thr):
        super().__init__(VISIBLE, identity_thr, "siam")

    def video_panels(self, frame, info, show_inside):
        left, scale, off_x, off_y = fit_frame(frame, PANEL_W, PANEL_H)
        right = fit_frame(mask_overlay(frame, info.trace.get("mask")), PANEL_W, PANEL_H)[0]
        geometry, hidden, labels = (scale, off_x, off_y), info.system["state"] != 0, []
        self._box(left, info.baseline["box"], geometry, BLUE, 3)
        if show_inside:
            for box, similarity in info.trace["candidates"]:
                if similarity is None:  # kimliğe sorulmadıysa adaylar kararı etkilemedi: çizilmez
                    continue
                corner = self._box(right, box, geometry, CYAN, 2)
                top = max(0, corner[1] - 26) if corner else None
                if corner and all(abs(top - y) > 24 for _, y, _ in labels):  # üst üste binen yazı çizilmez
                    labels.append((PANEL_W + corner[0] + 3, top, f"{similarity:.2f}"))
        self._box(right, info.system["box"], geometry, RED if hidden else GREEN, 3, dashed=hidden)
        return np.hstack([left, right]), labels

    def _timeline_legend(self, draw):
        x, y = TIMELINE[:2]
        for label, color in (("hedef görünüyor mu (SAM 2)", ORANGE), ("aynı hedef mi (Siyam ağ)", CYAN),
                             ("kırmızı alan: hedef kapalı", RED)):
            draw.rectangle([x, y - 20, x + 14, y - 8], fill=color)
            draw.text((x + 21, y - 27), label, font=self.fonts["small"], fill=MUTED)
            x += 46 + int(draw.textlength(label, font=self.fonts["small"]))

    def render(self, frame, info, history, crops, show_inside=True, footer=""):
        panels, labels = self.video_panels(frame, info, show_inside)
        canvas = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        canvas[:] = self._bgr(BACKGROUND)
        canvas[:PANEL_H] = panels
        cv2.line(canvas, (PANEL_W, 0), (PANEL_W, PANEL_H), self._bgr(BACKGROUND), 3)
        image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image)
        hidden = info.system["state"] != 0
        for x, title, color in ((10, f"VitTrack tek başına   skor {info.baseline['score']:.2f}", BLUE),
                                (PANEL_W + 10, "Bizim sistem   " + ("HEDEF KAPALI" if hidden else "TAKİP"),
                                 RED if hidden else GREEN)):
            draw.rectangle([x, 8, x + 20 + draw.textlength(title, font=self.fonts["head"]), 44], fill=(0, 0, 0))
            draw.text((x + 10, 11), title, font=self.fonts["head"], fill=color)
        for x, y, text in labels:
            draw.text((x, y), text, font=self.fonts["small"], fill=CYAN, stroke_width=2, stroke_fill=(0, 0, 0))

        title, explanation = EVENTS[info.trace["event"]]
        draw.text((30, 460), title, font=self.fonts["big"], fill=RED if hidden else GREEN)
        self._wrap(draw, explanation, 30, 508, 470, self.fonts["body"], TEXT)
        draw.text((30, 664), f"kare {info.number}/{info.total}", font=self.fonts["small"], fill=MUTED)
        self._meter(draw, 540, 462, "Hedef görünüyor mu? (SAM 2)", info.system["score"], VISIBLE)
        asked = any(similarity is not None for _, similarity in info.trace["candidates"])
        self._meter(draw, 540, 562, f"Aynı hedef mi? ({info.similarity_of})", info.similarity, self.identity_thr,
                    not asked)
        draw.text((540, 664), "çekirdek: hazır SAM 2.1-tiny  |  kimlik ağı: eğittiğimiz Siyam ResNet18",
                  font=self.fonts["small"], fill=MUTED)
        for column, (key, name) in enumerate((("referans", "ilk görünüm (hafıza)"),
                                              ("simdi", "şu an: " + ("aday" if hidden else "kutu")))):
            self._crop(image, draw, crops.get(key), 1180 + column * 196, 462, name)
        self._timeline(draw, history, info.length)
        x, y, width, _ = TIMELINE
        draw.rectangle([x, y - 30, x + width, y - 2], fill=BACKGROUND)  # eski sürümün açıklama satırı
        self._timeline_legend(draw)
        if footer:
            draw.text((40, HEIGHT - 26), footer, font=self.fonts["small"], fill=MUTED)
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", help="video dosyası veya kare klasörü")
    parser.add_argument("--start", type=int, default=0, help="başlangıç karesi")
    parser.add_argument("--box", type=float, nargs=4, metavar=("X", "Y", "W", "H"), help="hedefi elle seçmeden başlat")
    parser.add_argument("--max_frames", type=int, default=900, help="belleğe alınacak en fazla kare")
    parser.add_argument("--fps", type=float, default=24.0, help="hedeflenen oynatma hızı (ve kayıt hızı)")
    parser.add_argument("--save", help="oynatılan demoyu bu mp4 dosyasına kaydet")
    parser.add_argument("--headless", action="store_true", help="pencere açmadan çalış (--box ve --save gerekir)")
    args = parser.parse_args(argv)
    if args.headless and not (args.box and args.save):
        parser.error("--headless için --box ve --save gerekir")
    frames = read_frames(args.video, max_frames=args.max_frames)
    if not 0 <= args.start < len(frames):
        raise SystemExit(f"--start 0 ile {len(frames) - 1} arasında olmalı")

    print(f"{len(frames)} kare | model yükleniyor...", flush=True)
    identity, threshold = load_identity("siam")
    system, view = Sam2Tracker(load_sam2(), identity, threshold), NewView(threshold)
    system.init(frames[0], [0, 0, 32, 32])  # ekran kartını ısıt: ilk kare sunumda takılmasın
    system.update(frames[0])

    writer = None
    if args.save:
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (WIDTH, HEIGHT))
        if not writer.isOpened():
            raise SystemExit(f"Kayıt dosyası açılamadı: {args.save}")
    if not args.headless:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WINDOW, *SHOWN_SIZE)
    start, box = args.start, args.box
    try:
        while True:
            if box is None:
                chosen = select(frames, start)
                if chosen is None:
                    break
                start, box = chosen
            if not args.headless:
                cv2.setMouseCallback(WINDOW, lambda *ignored: None)
            print(f"başlangıç karesi {start}, kutu {[round(float(v)) for v in box]}", flush=True)
            session = NewSession(frames[start:], box, OpenCVTracker("vit", "vit.onnx"), system)
            if play(session, view, start + 1, args.fps, writer, args.headless) == "cik":
                break
            box = None
    finally:
        if writer is not None:
            writer.release()
            print(f"kayıt: {args.save}")
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
