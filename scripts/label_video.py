"""Videoda hedefi fareyle etiketleme aracı.

Kullanım (kod kökünden):
    python scripts/label_video.py videos/geminiCreated/gemini_generated_s4.mp4

Etiket dosyası: videos/labels/<video adı>.json (her değişiklikte kendiliğinden kaydedilir).

Tuşlar:
    fare ile sürükle   bu karede hedefin kutusunu çiz (yeniden çizersen değişir)
    D / A              10 kare ileri / geri
    E / Q              1 kare ileri / geri
    H                  bu kareden itibaren hedef GİZLİ (tamamen görünmüyor)
    X                  bu karedeki işareti sil
    boşluk             oynat / durdur (kontrol için)
    Esc                kaydet ve çık

Yöntem: ilk karede kutu çiz; D ile ilerleyip yaklaşık 10 karede bir yeniden çiz (aradakiler kendiliğinden
dolar). Hedef kaybolurken E ile kare kare ilerle: göründüğü SON karede kutu çiz, hiç görünmediği ilk
karede H'ye bas. Yeniden göründüğü ilk karede kutu çiz ve devam et. Videonun son karesinde de kutu çiz.
Kutu, hedefin GÖRÜNEN bölümünü sıkıca sarmalıdır.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.video_io import read_frames
from utils.video_labels import EMPTY, HIDDEN, LABELED, load_labels, resolve, save_labels

WINDOW = "etiketleme"
MAX_WIDTH = 1280
BAR_HEIGHT = 26
MIN_SIDE = 4  # bundan küçük sürüklemeler kutu sayılmaz (yanlışlıkla tıklama)
COLORS = {LABELED: (0, 200, 0), HIDDEN: (0, 0, 220), EMPTY: (110, 110, 110)}
STEPS = {ord("d"): 10, ord("a"): -10, ord("e"): 1, ord("q"): -1}
ESCAPE = 27


class LabelSession:
    """Pencereden bağımsız etiketleme durumu (tuş ve fare olayları buraya gelir)."""

    def __init__(self, frames, keyframes, label_path, video_name):
        self.frames, self.keyframes = frames, dict(keyframes)
        self.path, self.name = label_path, video_name
        self.index, self.playing, self.drag = 0, False, None
        height, width = frames[0].shape[:2]
        self.scale = min(1.0, MAX_WIDTH / width)
        self.size = (int(width * self.scale), int(height * self.scale))

    def save(self):
        save_labels(self.path, self.name, len(self.frames), self.keyframes)

    def step(self, amount):
        self.index = int(np.clip(self.index + amount, 0, len(self.frames) - 1))

    def to_frame(self, x, y):
        """Pencere koordinatı -> görüntü koordinatı (görüntü içine kırpılır)."""
        height, width = self.frames[0].shape[:2]
        return float(np.clip(x / self.scale, 0, width - 1)), float(np.clip(y / self.scale, 0, height - 1))

    def mouse(self, event, x, y, flags=0, param=None):
        if event == cv2.EVENT_LBUTTONDOWN and y < self.size[1]:
            self.playing = False
            self.drag = [self.to_frame(x, y)] * 2
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            self.drag[1] = self.to_frame(x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag:
            (x1, y1), (x2, y2) = self.drag[0], self.to_frame(x, y)
            self.drag = None
            box = [round(min(x1, x2), 1), round(min(y1, y2), 1), round(abs(x2 - x1), 1), round(abs(y2 - y1), 1)]
            if box[2] >= MIN_SIDE and box[3] >= MIN_SIDE:
                self.keyframes[self.index] = box
                self.save()

    def key(self, code):
        """Döner: devam edilecek mi."""
        if code == ESCAPE:
            self.save()
            return False
        letter = ord(chr(code).lower()) if 0 <= code < 256 else code  # büyük harf de çalışsın
        if letter in STEPS:
            self.playing = False
            self.step(STEPS[letter])
        elif letter == ord("h"):
            self.keyframes[self.index] = None
            self.save()
        elif letter == ord("x") and self.index in self.keyframes:
            del self.keyframes[self.index]
            self.save()
        elif letter == ord(" "):
            self.playing = not self.playing
        return True

    def render(self):
        boxes, states = resolve(self.keyframes, len(self.frames))
        image = cv2.resize(self.frames[self.index], self.size)
        state, is_key = states[self.index], self.index in self.keyframes
        if state == LABELED:
            x, y, w, h = (boxes[self.index] * self.scale).astype(int)
            cv2.rectangle(image, (x, y), (x + w, y + h), COLORS[LABELED] if is_key else (0, 220, 220), 2)
        if self.drag:
            (x1, y1), (x2, y2) = self.drag
            cv2.rectangle(image, (int(x1 * self.scale), int(y1 * self.scale)),
                          (int(x2 * self.scale), int(y2 * self.scale)), (255, 255, 255), 1)
        text = {LABELED: "KUTU (senin isaretin)" if is_key else "KUTU (ara deger)",
                HIDDEN: "GIZLI", EMPTY: "ETIKETSIZ"}[state]
        counts = {s: states.count(s) for s in (LABELED, HIDDEN, EMPTY)}
        lines = [f"kare {self.index + 1}/{len(self.frames)}   {text}",
                 f"kutulu {counts[LABELED]}  gizli {counts[HIDDEN]}  etiketsiz {counts[EMPTY]}",
                 "surukle: kutu | D/A: +-10 | E/Q: +-1 | H: gizli | X: sil | bosluk: oynat | Esc: kaydet-cik"]
        for row, line in enumerate(lines):
            position = (10, 24 + 24 * row)
            cv2.putText(image, line, position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(image, line, position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        bar = np.zeros((BAR_HEIGHT, self.size[0], 3), np.uint8)
        edges = np.linspace(0, self.size[0], len(states) + 1).astype(int)
        for i, s in enumerate(states):
            bar[6:, edges[i]:max(edges[i] + 1, edges[i + 1])] = COLORS[s]
        for i in self.keyframes:
            bar[:6, edges[i]:edges[i] + 2] = (255, 255, 255)
        cursor = (edges[self.index] + edges[self.index + 1]) // 2
        cv2.line(bar, (cursor, 0), (cursor, BAR_HEIGHT), (0, 255, 255), 2)
        return np.vstack([image, bar])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("--labels", help="etiket dosyası (varsayılan: videos/labels/<video adı>.json)")
    args = parser.parse_args()
    video = Path(args.video)
    label_path = Path(args.labels) if args.labels else ROOT / "videos" / "labels" / f"{video.stem}.json"
    frames = read_frames(str(video))
    keyframes = {}
    if label_path.exists():
        _, total, keyframes = load_labels(label_path)
        if total != len(frames):
            raise SystemExit(f"Etiket dosyası {total} kare için, video {len(frames)} kare: {label_path}\n"
                             "Video değiştiyse eski etiket dosyasının adını değiştirin.")
        print(f"var olan etiketler yüklendi: {len(keyframes)} işaret")
    session = LabelSession(frames, keyframes, label_path, video.name)
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, session.mouse)
    while True:
        cv2.imshow(WINDOW, session.render())
        code = cv2.waitKey(40 if session.playing else 20)
        if code != -1 and not session.key(code & 0xFF):
            break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:  # pencere çarpıdan kapatıldı
            break
        if session.playing:
            if session.index == len(frames) - 1:
                session.playing = False
            session.step(1)
    cv2.destroyAllWindows()
    _, states = resolve(session.keyframes, len(frames))
    print(f"etiket dosyası: {label_path}" if label_path.exists() else "hiç işaret yapılmadı")
    print(f"kutulu {states.count(LABELED)} | gizli {states.count(HIDDEN)} | etiketsiz {states.count(EMPTY)}")


if __name__ == "__main__":
    main()
