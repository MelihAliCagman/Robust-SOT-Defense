"""Yapay zeka ile üretilen kısa klipleri uzun bir demo videosuna dönüştürmek için iki küçük araç.

Kullanım:
    python scripts/video_araclari.py son-kare klip1.mp4 [--out son_kare.png]
        Klibin son karesini PNG olarak kaydeder. Bir sonraki klibi üretirken referans görsel olarak verilir
        (sahne ve kamera aynı kalsın diye).
    python scripts/video_araclari.py birlestir demo.mp4 klip1.mp4 klip2.mp4 klip3.mp4 [--fps 24]
        Klipleri sırayla tek videoya ekler. Boyutları farklıysa ilk klibin boyutuna ölçeklenir; kare hızı
        verilmezse ilk klibinki kullanılır. Kesme noktaları (kare numaraları) ekrana yazılır: hedef kutusu
        her klipte yeniden verilmek zorunda kalmasın diye, tek hedefli sürekli sahne üretildiyse bu numaralar
        etiketlemede işe yarar.
Ses taşınmaz; yeniden sıkıştırma nedeniyle görüntü kalitesi biraz düşebilir.
"""
import argparse
import sys
from pathlib import Path

import cv2


def read_all(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise SystemExit(f"Video açılamadı: {path}")
    return capture


def last_frame(path):
    """Videonun son okunabilen karesi (BGR) ve toplam kare sayısı."""
    capture = read_all(path)
    count, last = 0, None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        count, last = count + 1, frame
    capture.release()
    if last is None:
        raise SystemExit(f"Videodan kare okunamadı: {path}")
    return last, count


def concatenate(output, clips, fps=None):
    """clips: video yolları. Döner: [(klip, ilk kare numarası (1'den), kare sayısı)]."""
    if not clips:
        raise SystemExit("En az bir klip gerekir")
    first = read_all(clips[0])
    size = (int(first.get(cv2.CAP_PROP_FRAME_WIDTH)), int(first.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    rate = fps or first.get(cv2.CAP_PROP_FPS) or 24.0
    first.release()
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), rate, size)
    if not writer.isOpened():
        raise SystemExit(f"Çıktı dosyası açılamadı: {output}")
    cuts, written = [], 0
    for clip in clips:
        capture = read_all(clip)
        count = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            writer.write(frame if frame.shape[1::-1] == size else cv2.resize(frame, size))
            count += 1
        capture.release()
        if count == 0:
            raise SystemExit(f"Klipten kare okunamadı: {clip}")
        cuts.append((Path(clip).name, written + 1, count))
        written += count
    writer.release()
    return cuts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="komut", required=True)
    last = commands.add_parser("son-kare")
    last.add_argument("video")
    last.add_argument("--out")
    join = commands.add_parser("birlestir")
    join.add_argument("cikti")
    join.add_argument("klipler", nargs="+")
    join.add_argument("--fps", type=float)
    args = parser.parse_args(argv)

    if args.komut == "son-kare":
        frame, count = last_frame(args.video)
        out = Path(args.out) if args.out else Path(args.video).with_name(Path(args.video).stem + "_son_kare.png")
        ok, encoded = cv2.imencode(".png", frame)  # imwrite Türkçe harfli klasör adlarında sessizce başarısız olur
        if not ok:
            raise SystemExit("Kare PNG'ye çevrilemedi")
        out.write_bytes(encoded.tobytes())
        print(f"{count} karenin sonuncusu kaydedildi: {out}")
    else:
        cuts = concatenate(args.cikti, args.klipler, args.fps)
        for name, start, count in cuts:
            print(f"  {name}: kare {start}-{start + count - 1} ({count} kare)")
        print(f"yazıldı: {args.cikti} ({sum(c[2] for c in cuts)} kare)")


if __name__ == "__main__":
    sys.exit(main())
