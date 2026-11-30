"""Bir videodaki takipten örnek kırpıntılar seçip kimlik ağının Grad-CAM haritalarını tek görselde toplar.

Kullanım:
    python scripts/gradcam.py videos/ornek.mp4 --box X Y W H [--start 0] [--layer layer4] [--out gradcam.png]

Örnekler, sistem varsayılan ayarla videoda koşturulurken toplanır:
  ilk görünüm (referans), kapanmadan önce takipteki kutu, hedefin yeniden bulunduğu kare ve kimlik
  kontrolünün reddettiği adaylardan en az ve en çok benzeyen ikisi.
Üst satır kırpıntılar; alt satırlar hazır ResNet18 ve (ağırlığı varsa) ince ayarlı Siyam ağı.
Örnekleri varsayılan kimlik ağıyla yapılan koşu seçer; bu görsel iki ağın tarafsız bir karşılaştırması
değildir (bunun için scripts/calibrate_identity.py'nin sayıları vardır).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.tracker_config import Config
from core.backbone import OpenCVTracker
from core.gradcam import similarity_map
from core.identity import crop_box, default_identity_name, load_identity, square_image
from core.pipeline import iterate_pipeline
from utils.demo_view import load_font
from utils.video_io import read_frames

CELL, LEFT, HEADER, FOOT = 232, 210, 74, 34
NAMES = {"resnet": "hazır ResNet18", "siam": "eğittiğimiz Siyam"}


def collect_examples(frames, box, tracker, cfg, identity):
    """Döner: [(başlık, kare numarası (1'den), BGR kırpıntı)]. Bulunamayan örnek türü atlanır."""
    trace, tracked, found, rejected, closed = {}, [], None, [], False
    for index, result in enumerate(iterate_pipeline(frames, box, tracker, cfg, identity=identity, trace=trace)):
        frame, event = frames[index], trace.get("event")
        if event == "takip" and not closed:
            tracked.append((index, result["box"]))
        closed = closed or result["state"] != 0
        if event in ("bulundu", "takipci_dondu") and found is None:
            found = (index, result["box"])
        if event == "kimlik_reddetti":
            rejected += [(similarity, index, candidate) for candidate, similarity in trace["candidates"]
                         if similarity is not None and crop_box(frame, candidate) is not None]

    def example(title, index, area):
        return title, index + 1, crop_box(frames[index], area).copy()

    examples = [example("ilk görünüm (referans)", 0, box)]
    if tracked:  # kapanmadan önceki takibin ortası: hedef büyük olasılıkla açıkta
        examples.append(example("takipte (kapanmadan önce)", *tracked[len(tracked) // 2]))
    if found:
        examples.append(example("yeniden bulunduğu kare", *found))
    if rejected:
        rejected.sort(key=lambda item: item[0])
        examples.append(example("reddedilen: en az benzeyen", *rejected[0][1:]))
        if len(rejected) > 1:
            examples.append(example("reddedilen: en çok benzeyen", *rejected[-1][1:]))
    return examples


def overlay(patch, heat):
    """Haritayı, ağın gördüğü kare görüntünün üstüne bindirir (RGB)."""
    image = cv2.resize(square_image(patch), (CELL, CELL))
    scaled = cv2.resize(heat, (CELL, CELL), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    colored = cv2.cvtColor(cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    strength = (0.15 + 0.45 * scaled)[..., None]  # zayıf bölgelerde görüntü görünür kalsın
    return (image * (1 - strength) + colored * strength).astype(np.uint8)


def render(examples, models, layer):
    """models: [(ad, kimlik modeli, eşik)] (referansı ayarlanmış). Döner: (PIL görüntüsü, [satır sözlükleri])."""
    width = LEFT + CELL * len(examples) + 20
    height = HEADER + (CELL + 12) + (CELL + FOOT) * len(models) + 70
    sheet = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    head, body, small = load_font(21, True), load_font(17), load_font(14)
    draw.text((14, 10), f"Kimlik ağı neye bakıyor? (Grad-CAM, {layer})", font=head, fill=(23, 69, 107))
    rows = []
    for column, (title, number, patch) in enumerate(examples):
        x = LEFT + column * CELL
        draw.text((x + 6, 44), title, font=small, fill=(30, 36, 48))
        draw.text((x + 6, 59), f"kare {number}", font=small, fill=(110, 118, 130))
        sheet.paste(Image.fromarray(cv2.resize(square_image(patch), (CELL - 8, CELL - 8))), (x + 4, HEADER + 4))
    draw.text((14, HEADER + CELL // 2 - 10), "ağın gördüğü kırpıntı", font=body, fill=(30, 36, 48))
    for row, (name, model, threshold) in enumerate(models):
        y = HEADER + CELL + 12 + row * (CELL + FOOT)
        draw.text((14, y + CELL // 2 - 30), NAMES.get(name, name), font=load_font(18, True), fill=(30, 36, 48))
        draw.text((14, y + CELL // 2), f"eşik {threshold:.2f}", font=body, fill=(110, 118, 130))
        for column, (title, number, patch) in enumerate(examples):
            x = LEFT + column * CELL
            similarity, heat = similarity_map(model, patch, layer)
            sheet.paste(Image.fromarray(overlay(patch, heat)).resize((CELL - 8, CELL - 8)), (x + 4, y + 4))
            reference = column == 0
            accepted = similarity >= threshold
            verdict = "referansın kendisi" if reference else ("AYNI HEDEF" if accepted else "REDDEDİLDİ")
            color = (90, 98, 110) if reference else ((22, 135, 70) if accepted else (190, 40, 40))
            draw.text((x + 6, y + CELL - 1), f"{similarity:.2f}  {verdict}", font=body, fill=color)
            rows.append({"model": name, "example": title, "frame": number, "similarity": similarity,
                         "accepted": bool(accepted)})
    notes = ("Kırmızı-sarı: benzerlik puanını artıran bölge. Her harita kendi içinde ölçeklenir; renk şiddeti "
             "haritalar arasında karşılaştırılamaz.",
             "Harita kaba bir ızgaradan büyütülmüştür; sınırlar piksel düzeyinde değildir.")
    for line, text in enumerate(notes):
        draw.text((14, height - 52 + 22 * line), text, font=small, fill=(110, 118, 130))
    return sheet, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("--box", type=float, nargs=4, required=True, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--start", type=int, default=0, help="kutunun verildiği kare")
    parser.add_argument("--layer", choices=["layer3", "layer4"], default="layer4")
    parser.add_argument("--model", default="vit.onnx")
    parser.add_argument("--out", default="gradcam.png")
    args = parser.parse_args(argv)

    frames = read_frames(args.video, start=args.start)
    default = default_identity_name()
    loaded = {name: load_identity(name) for name in dict.fromkeys(["resnet", default])}
    cfg = Config(identity_thr=loaded[default][1])
    examples = collect_examples(frames, args.box, OpenCVTracker("vit", args.model), cfg, loaded[default][0])
    examples = [(title, number + args.start, patch) for title, number, patch in examples]
    for model, _ in loaded.values():
        model.set_reference(frames[0], args.box)
    sheet, rows = render(examples, [(name, model, thr) for name, (model, thr) in loaded.items()], args.layer)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    for row in rows:
        print(f"  {row['model']:7s} {row['example']:30s} kare {row['frame']:4d}  benzerlik {row['similarity']:+.3f}")
    print(f"yazıldı: {args.out}")


if __name__ == "__main__":
    main()
