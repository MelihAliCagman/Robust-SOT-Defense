"""Etkileşimli demo: videoda hedefi fareyle seçin; takipçi ve sistem yan yana, canlı çalışır.

Kullanım:
    python scripts/demo.py videos/ornek.mp4
    python scripts/demo.py videos/ornek.mp4 --start 21 --box 72 370 142 52       (seçim yapmadan başlar)
    python scripts/demo.py videos/ornek.mp4 --box X Y W H --save demo.mp4 --headless   (pencere açmadan kaydeder)

Seçim ekranı:  fareyle sürükle: hedef kutusu | D/A: 10 kare ileri/geri | E/Q: 1 kare | Enter: başlat | Esc: çık
Oynatma:       Boşluk: durdur/sürdür | E: duraklamışken tek kare | K: iç işleyişi gizle/göster
               Y: yavaş/normal | P: akıcı tekrar | R: yeniden hedef seç | Esc: çık
Akıcı tekrar:  o ana kadar işlenen kareler gerçek hızında yeniden oynar. Boşluk: durdur | E/Q: ileri/geri |
               P veya Esc: demoya dön
Canlı oynatma, bilgisayar yetişemezse videonun hızından yavaş olur (iki takipçi, kimlik ağı ve çizim).

Takip kararları core/pipeline.py'de verilir; demo onları yalnızca gösterir. Kimlik kontrolü PyTorch ister.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.tracker_config import Config
from core.backbone import OpenCVTracker
from core.identity import crop_box, default_identity_name, load_identity
from core.pipeline import LOST_BOX, iterate_pipeline
from utils.demo_view import HEIGHT, WIDTH, DemoView, FrameInfo, fit_frame
from utils.video_io import read_frames

WINDOW = "Robust-SOT-Defense demo"
SHOWN_SIZE = (1440, 810)  # pencerenin açılış boyutu (büyütülebilir)
MIN_SIDE = 8              # bundan küçük sürükleme hedef sayılmaz (video pikseli)
SLOW_FACTOR = 4
ENTER, ESCAPE, SPACE = 13, 27, 32


class Session:
    """Takipçi tek başına ile sistemi aynı karelerde birlikte, kare kare yürütür (penceresiz)."""

    def __init__(self, frames, box, new_tracker, cfg, identity=None):
        self.frames, self.box, self.identity = frames, [float(v) for v in box], identity
        self.baseline_tracker = new_tracker()
        self.baseline_tracker.init(frames[0], self.box)
        self.trace = {}
        self.system = iterate_pipeline(frames, self.box, new_tracker(), cfg, identity=identity, trace=self.trace)
        self.index, self.history = -1, []
        self.reference_crop = crop_box(frames[0], self.box).copy()

    def finished(self):
        return self.index + 1 >= len(self.frames)

    def step(self, first_number=1):
        """Sıradaki kareyi işler. Döner: (kare, FrameInfo, kırpıntılar)."""
        self.index += 1
        frame = self.frames[self.index]
        if self.index == 0:
            baseline = {"box": list(self.box), "score": 1.0}
        else:
            ok, box, score = self.baseline_tracker.update(frame)
            baseline = {"box": box if ok else list(LOST_BOX), "score": score}
        result = next(self.system)
        trace = dict(self.trace)

        # gösterim için benzerlik: takipte kutununki, kapanmada en çok benzeyen adayınki
        similarity, of, shown = None, "kutu", crop_box(frame, result["box"])
        if result["state"] != 0:
            of, shown = "en iyi aday", None
            ranked = [c for c in trace.get("candidates", []) if c[1] is not None]
            if ranked:
                box, similarity = max(ranked, key=lambda c: c[1])
                shown = crop_box(frame, box)
        elif self.identity is not None and shown is not None:
            similarity = self.identity.similarity(frame, result["box"])
        # kapalıyken arkadaki takipçiye güveniliyor ama dönülmüyorsa, bunu kimlik kontrolü engellemiştir
        rejected = None
        if result["state"] != 0 and self.identity is not None and trace.get("shadow_trusted") and trace.get("shadow"):
            rejected = self.identity.similarity(frame, trace["shadow"])
        self.history.append({"score": result["score"], "similarity": similarity, "occluded": result["state"] != 0})
        info = FrameInfo(first_number + self.index, first_number + len(self.frames) - 1, len(self.frames), baseline,
                         result, trace, similarity, of, rejected)
        crops = {"referans": self.reference_crop, "aranan": trace.get("template"), "simdi": shown}
        return frame, info, crops


class Selector:
    """Başlangıç karesi ve hedef kutusu seçimi."""

    def __init__(self, frames, start=0):
        self.frames, self.index = frames, min(max(0, start), len(frames) - 1)
        self.drag, self.box = None, None
        self.scale, self.left, self.top = 1.0, 0, 0

    def image(self):
        canvas, self.scale, self.left, self.top = fit_frame(self.frames[self.index], WIDTH, HEIGHT)
        corners = self.drag
        if corners is None and self.box is not None:
            x, y, w, h = self.box
            corners = [(int(x * self.scale + self.left), int(y * self.scale + self.top)),
                       (int((x + w) * self.scale + self.left), int((y + h) * self.scale + self.top))]
        if corners:
            cv2.rectangle(canvas, corners[0], corners[1], (0, 255, 255), 2)
        lines = (f"HEDEF SECIN: fareyle surukleyin, sonra Enter    kare {self.index + 1}/{len(self.frames)}",
                 "D/A: 10 kare ileri/geri   E/Q: 1 kare   Esc: cik")
        for row, text in enumerate(lines):
            for color, width in (((0, 0, 0), 5), ((255, 255, 255), 2)):
                cv2.putText(canvas, text, (20, 40 + 38 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, width)
        return canvas

    def to_video(self, x, y):
        height, width = self.frames[0].shape[:2]
        return (min(max((x - self.left) / self.scale, 0), width), min(max((y - self.top) / self.scale, 0), height))

    def mouse(self, event, x, y, flags=0, param=None):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag = [(x, y), (x, y)]
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            self.drag[1] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag:
            (x1, y1), (x2, y2) = self.to_video(*self.drag[0]), self.to_video(x, y)
            self.drag = None
            box = [round(min(x1, x2), 1), round(min(y1, y2), 1), round(abs(x2 - x1), 1), round(abs(y2 - y1), 1)]
            if box[2] >= MIN_SIDE and box[3] >= MIN_SIDE:
                self.box = box

    def key(self, key):
        """Döner: "baslat", "cik" ya da None."""
        step = {ord("d"): 10, ord("a"): -10, ord("e"): 1, ord("q"): -1}.get(key)
        if step:
            index = min(max(0, self.index + step), len(self.frames) - 1)
            if index != self.index:
                self.index, self.box = index, None  # kutu yalnızca çizildiği kareye aittir
        elif key in (ENTER, SPACE) and self.box is not None:
            return "baslat"
        elif key == ESCAPE:
            return "cik"
        return None


def window_closed():
    return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1


def select(frames, start):
    """Döner: (başlangıç karesi, kutu) ya da çıkış istenirse None."""
    selector = Selector(frames, start)
    cv2.setMouseCallback(WINDOW, selector.mouse)
    while True:
        cv2.imshow(WINDOW, selector.image())
        key = cv2.waitKey(20) & 0xFF
        action = selector.key(ord(chr(key).lower()) if key < 128 else key)
        if action == "baslat":
            return selector.index, selector.box
        if action == "cik" or window_closed():
            return None


class Replay:
    """Gösterilen görüntüleri sıkıştırılmış olarak saklar; sonra gerçek hızında yeniden oynatır."""

    def __init__(self):
        self.images = []

    def add(self, image):
        self.images.append(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1])

    def image(self, index):
        return cv2.imdecode(self.images[index], cv2.IMREAD_COLOR)

    def show(self, fps):
        index, paused = 0, False
        while self.images:
            started = time.perf_counter()
            picture = self.image(index)
            note = f"AKICI TEKRAR {index + 1}/{len(self.images)}   Bosluk: durdur | E/Q: ileri/geri | P: don"
            for color, width in (((0, 0, 0), 4), ((60, 200, 245), 1)):
                cv2.putText(picture, note, (900, HEIGHT - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, width)
            cv2.imshow(WINDOW, picture)
            delay = 1000 / fps - (time.perf_counter() - started) * 1000
            key = cv2.waitKey(max(1, int(delay))) & 0xFF
            key = ord(chr(key).lower()) if key < 128 else key
            if key in (ord("p"), ESCAPE) or window_closed():
                return
            if key == SPACE:
                paused = not paused
            elif key in (ord("e"), ord("q")):
                paused = True
                index = min(max(0, index + (1 if key == ord("e") else -1)), len(self.images) - 1)
                continue
            if not paused:
                index = min(index + 1, len(self.images) - 1)  # sonda bekler


def play(session, view, first_number, fps, writer=None, headless=False):
    """Döner: "yeniden" (hedef yeniden seçilecek) ya da "cik"."""
    paused, slow, show_inside, current, replay = False, False, True, None, Replay()
    footer = "Boşluk: durdur | E: tek kare | K: iç işleyiş | Y: yavaş | P: akıcı tekrar | R: yeni hedef | Esc: çık"
    while True:
        started = time.perf_counter()
        advanced = False
        if (not paused or current is None) and not session.finished():
            current = session.step(first_number)
            advanced = True
        frame, info, crops = current
        image = view.render(frame, info, session.history, crops, show_inside, "" if headless else footer)
        if advanced:
            if writer is not None:
                writer.write(image)
            if not headless:
                replay.add(image)
        if headless:
            if session.finished():
                return "cik"
            continue
        cv2.imshow(WINDOW, image)
        delay = 1000 / fps * (SLOW_FACTOR if slow else 1) - (time.perf_counter() - started) * 1000
        key = cv2.waitKey(max(1, int(delay))) & 0xFF
        key = ord(chr(key).lower()) if key < 128 else key
        if key == SPACE:
            paused = not paused
        elif key == ord("e") and paused and not session.finished():
            current = session.step(first_number)
            picture = view.render(*current[:2], session.history, current[2], show_inside, footer)
            replay.add(picture)
            if writer is not None:
                writer.write(picture)
        elif key == ord("p"):
            replay.show(fps)
            paused = True
        elif key == ord("k"):
            show_inside = not show_inside
        elif key == ord("y"):
            slow = not slow
        elif key == ord("r"):
            return "yeniden"
        elif key == ESCAPE or window_closed():
            return "cik"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", help="video dosyası veya kare klasörü")
    parser.add_argument("--start", type=int, default=0, help="seçim ekranının açılacağı (ya da --box'ın verildiği) kare")
    parser.add_argument("--box", type=float, nargs=4, metavar=("X", "Y", "W", "H"), help="hedefi elle seçmeden başlat")
    parser.add_argument("--kimlik", choices=["siam", "resnet", "yok"],
                        help="kimlik kontrolü (varsayılan: eğitilmiş ağırlık varsa siam, yoksa resnet)")
    parser.add_argument("--model", default="vit.onnx")
    parser.add_argument("--max_frames", type=int, default=900, help="belleğe alınacak en fazla kare")
    parser.add_argument("--fps", type=float, default=24.0, help="hedeflenen oynatma hızı (ve kayıt hızı)")
    parser.add_argument("--save", help="oynatılan demoyu bu mp4 dosyasına kaydet (yedek video)")
    parser.add_argument("--headless", action="store_true", help="pencere açmadan çalış (--box ve --save gerekir)")
    args = parser.parse_args(argv)
    if args.headless and not (args.box and args.save):
        parser.error("--headless için --box ve --save gerekir")

    frames = read_frames(args.video, max_frames=args.max_frames)
    if not 0 <= args.start < len(frames):
        raise SystemExit(f"--start 0 ile {len(frames) - 1} arasında olmalı")

    cfg, identity, name = Config(), None, args.kimlik or default_identity_name()
    if name != "yok":
        identity, cfg.identity_thr = load_identity(name)
    print(f"{len(frames)} kare | kimlik kontrolü: {name}")
    view = DemoView(cfg.score_thr, cfg.identity_thr if identity else None, name if identity else None)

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
            print(f"başlangıç karesi {start}, kutu {[round(float(v)) for v in box]}")
            session = Session(frames[start:], box, lambda: OpenCVTracker("vit", args.model), cfg, identity)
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
