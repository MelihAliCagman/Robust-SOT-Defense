"""OTB100 hedeflerini eğitim / doğrulama / test bölmelerine ayırır ve configs/otb_split.json yazar.

Kurallar:
- Aynı videodan, sahneden ya da kişiden gelen (veya öyle olabilecek) sekanslar aynı bölmeye gider.
  Gruplar ada ve ilk karelere bakılarak elle yapıldı; şüphede birleştirildi.
- Bölmeden önce takipçiyle sonucuna bakılan sekansların grupları eğitime konur.
- Kalan gruplar sabit tohumla, hem toplam hem kapanmalı sekans sayısı hedeflenen orana yaklaşacak
  biçimde dağıtılır.
Test listesi hiçbir ayar ve eğitim yapılmadan sabitlendi. Sonuçlar görüldükten sonra bu betiği
değiştirip bölmeyi yeniden üretmeyin.

Kullanım: python scripts/make_otb_split.py
"""
import json
import random
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent.parent / "configs" / "otb_split.json"
SEED = 2026
SHARES = {"train": 0.45, "val": 0.20, "test": 0.35}

# Arşivde kopyası olan hedefler. "Human4" resmî listedeki Human4.2'dir.
TARGETS = """
Basketball Biker Bird2 BlurBody BlurCar1 BlurCar2 BlurCar3 BlurCar4 BlurFace BlurOwl Board Bolt Bolt2
Box Boy Car1 Car2 Car24 Car4 CarDark CarScale ClifBar Coke Couple Coupon Crossing Crowds Dancer Dancer2
David David2 David3 Deer Dog Dog1 Doll Dudek FaceOcc1 FaceOcc2 Fish FleetFace Football Football1
Freeman1 Freeman3 Freeman4 Girl Girl2 Gym Human2 Human3 Human4 Human5 Human6 Human7 Human8 Ironman
Jogging.1 Jogging.2 Jump Jumping KiteSurf Lemming Liquor Man Matrix Mhyang MotorRolling MountainBike
Panda RedTeam Rubik Shaking Singer1 Singer2 Skater Skater2 Skating1 Skating2.1 Skating2.2 Skiing Soccer
Subway Suv Sylvester Tiger1 Tiger2 Trans Trellis Twinnings Walking Walking2 Woman
""".split()

# Kapanma (OCC) özniteliği. Kaynak: resmî tracker_benchmark/datasets.html sayfasının arşiv kopyası.
# Etiket sekans düzeyindedir; hangi karelerin kapalı olduğunu söylemez.
OCCLUSION = """
Basketball Biker Bird2 Bolt Box CarScale ClifBar Coke Coupon David David3 Doll Dudek FaceOcc1 FaceOcc2
Football Freeman4 Girl Girl2 Human3 Human4 Human5 Human6 Human7 Ironman Jogging.1 Jogging.2 Jump
KiteSurf Lemming Liquor Matrix Panda RedTeam Rubik Singer1 Skating1 Skating2.1 Skating2.2 Soccer Subway
Suv Tiger1 Tiger2 Trans Walking Walking2 Woman
""".split()

# Birlikte kalması gereken hedefler; burada olmayanlar tek başına bir gruptur.
GROUPS = [
    "BlurCar1 BlurCar2 BlurCar3 BlurCar4",
    "BlurBody BlurFace BlurOwl",
    "Board Box Lemming Liquor",
    "Bolt Bolt2",
    "Car1 Car2 Car24 Car4",
    "ClifBar Twinnings FaceOcc1 FaceOcc2",
    "Coke Tiger1 Tiger2",
    "Dancer Dancer2",
    "David David2 David3 Trellis",
    "Dog Dog1 Mhyang",
    "Football Football1",
    "Freeman1 Freeman3 Freeman4",
    "Girl Girl2",
    "Human3 Human4 Human5 Human6",
    "Human7 Human8",
    "Jogging.1 Jogging.2",
    "Jump Jumping",
    "Singer1 Singer2",
    "Skater Skater2",
    "Skating1 Skating2.1 Skating2.2",
    "Walking Walking2",
]

# Bölmeden önce takipçi sonuçlarına bakıldı; test kanıtı olamazlar.
ALREADY_SEEN = {"David", "Jogging.1", "BlurCar3", "Board"}


def build_groups():
    groups = [line.split() for line in GROUPS]
    grouped = [name for group in groups for name in group]
    unknown = (set(grouped) | set(OCCLUSION) | ALREADY_SEEN) - set(TARGETS)
    assert not unknown, f"tanımsız ad: {unknown}"
    assert len(grouped) == len(set(grouped)), "bir ad iki grupta"
    return groups + [[name] for name in TARGETS if name not in grouped]


def make_split(seed=SEED):
    split = {part: [] for part in SHARES}
    goals = {part: (share * len(TARGETS), share * len(OCCLUSION)) for part, share in SHARES.items()}

    def need(part):
        """Bölmenin hedefine göre eksik oranı (toplam ve kapanmalı sayının ortalaması)."""
        total_goal, occlusion_goal = goals[part]
        occluded = sum(name in OCCLUSION for name in split[part])
        return (1 - len(split[part]) / total_goal) + (1 - occluded / occlusion_goal)

    free = []
    for group in build_groups():
        if ALREADY_SEEN & set(group):
            split["train"] += group
        else:
            free.append(group)
    random.Random(seed).shuffle(free)
    free.sort(key=len, reverse=True)  # büyük gruplar önce: sonda dengeyi bozmasınlar
    for group in free:
        split[max(SHARES, key=need)] += group
    return {part: sorted(names) for part, names in split.items()}


def main():
    split = make_split()
    document = {
        "description": "scripts/make_otb_split.py ile üretildi. Test listesi sabittir.",
        "seed": SEED,
        **split,
        "occlusion": sorted(OCCLUSION),
    }
    OUTPUT.write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for part, names in split.items():
        print(f"{part:5s}: {len(names):2d} hedef, {sum(n in OCCLUSION for n in names):2d} kapanmalı")
    print(f"yazıldı: {OUTPUT}")


if __name__ == "__main__":
    main()
