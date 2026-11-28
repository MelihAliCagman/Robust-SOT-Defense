"""İndirilen OTB100 verisini denetler: her sekans yüklenir, kare ve etiket eşleşmesi kontrol edilir.

Kullanım:
    python scripts/check_otb.py
    python scripts/check_otb.py --preview David Jogging.2 [--out out_otb]
--preview: seçilen sekanslardan altı kareyi gerçek kutusuyla çizip <out>_<ad>.jpg olarak kaydeder.
Kutunun hedefe oturduğu gözle kontrol edilir. Bir sekans yüklenemezse çıkış kodu 1 olur.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from utils.otb_dataset import DEFAULT_ROOT, list_sequences, load_sequence, read_image

PREVIEW_FRAMES = 6
PREVIEW_WIDTH = 360  # her karenin önizlemedeki genişliği (piksel)


def check_all(root):
    loaded, failed = [], []
    for name in list_sequences(root):
        try:
            sequence = load_sequence(name, root)
            read_image(sequence.frame_paths[0])
            read_image(sequence.frame_paths[-1])
            loaded.append(sequence)
        except ValueError as error:
            failed.append(str(error))
    print(f"yüklenen hedef: {len(loaded)} | etiketli kare: {sum(len(s) for s in loaded)}")
    for sequence in loaded:
        invalid = np.flatnonzero(~sequence.valid)
        if invalid.size:
            print(f"  {sequence.name}: {invalid.size} karede kutu geçersiz (sıra: {(invalid[:5] + 1).tolist()})")
    for message in failed:
        print(f"  HATA: {message}")
    return not failed


def save_preview(sequence, path):
    cells = []
    for index in np.linspace(0, len(sequence) - 1, PREVIEW_FRAMES).astype(int):
        frame = read_image(sequence.frame_paths[index])
        if sequence.valid[index]:
            x, y, w, h = [int(round(v)) for v in sequence.boxes[index]]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        height = int(frame.shape[0] * PREVIEW_WIDTH / frame.shape[1])
        frame = cv2.resize(frame, (PREVIEW_WIDTH, height))
        cv2.putText(frame, f"{sequence.name} {sequence.frame_paths[index].stem}", (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cells.append(frame)
    grid = np.vstack([np.hstack(cells[:3]), np.hstack(cells[3:])])
    ok, encoded = cv2.imencode(".jpg", grid)
    encoded.tofile(path)
    print(f"önizleme: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=DEFAULT_ROOT, help="sekans klasörü")
    parser.add_argument("--preview", nargs="+", default=[], metavar="SEKANS")
    parser.add_argument("--out", default="out_otb", help="önizleme dosya adı öneki")
    args = parser.parse_args()
    ok = check_all(args.root)
    for name in args.preview:
        save_preview(load_sequence(name, args.root), f"{args.out}_{name}.jpg")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
