"""İki yöntem arasındaki farkın sekanslar üzerinden bootstrap güven aralığı.

Girdi: run_benchmark.py'nin per_sequence.csv dosyaları (deney klasörü de verilebilir). Birden çok dosya
verilirse (ör. üç engel tohumu) önce her sekansın farkları kendi içinde ortalanır, sonra SEKANSLAR yeniden
örneklenir: aynı sekansın kesitleri bağımsız sayılmaz.

Yöntemler aynı sekans ve dosyada eşleştirilir. Ölçülemeyen (NaN) çiftler atlanır ve sayısı yazılır.
Aralık yüzdelik yöntemiyledir; yalnızca sekans seçiminin belirsizliğini gösterir (eğitim tohumu,
doğrulamada ayar seçimi gibi kaynakları içermez).

Kullanım:
    python scripts/bootstrap_fark.py experiments/<koşu> --method "esik:0.3,surdur,kimlik=siam,olcek"
    python scripts/bootstrap_fark.py experiments/<tohum0> experiments/<tohum1> experiments/<tohum2> \\
        --method "esik:0.3,surdur,kimlik=siam,olcek" --reference "esik:0.3,surdur,olcek"
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np


def read_rows(path):
    """Deney klasörü ya da CSV yolu -> satır listesi."""
    path = Path(path)
    if path.is_dir():
        path = path / "per_sequence.csv"
    if not path.is_file():
        raise SystemExit(f"Dosya bulunamadı: {path}")
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def paired_values(runs, method, reference, metric):
    """Döner: ({sekans: [(yöntem, referans), ...]}, NaN olduğu için atlanan çift sayısı)."""
    pairs, skipped = {}, 0
    for rows in runs:
        if rows and metric not in rows[0]:
            raise SystemExit(f"Ölçü bulunamadı: {metric} (sütunlar: {', '.join(rows[0])})")
        table = {name: {r["sequence"]: float(r[metric] or "nan") for r in rows if r["method"] == name}
                 for name in (method, reference)}
        for name, values in table.items():
            if not values:
                known = ", ".join(dict.fromkeys(r["method"] for r in rows))
                raise SystemExit(f"Yöntem bulunamadı: {name!r} (dosyadakiler: {known})")
        if table[method].keys() != table[reference].keys():
            raise SystemExit("İki yöntemin sekansları aynı değil (koşu yarıda mı kaldı?)")
        for sequence, value in table[method].items():
            base = table[reference][sequence]
            if math.isnan(value) or math.isnan(base):
                skipped += 1
            else:
                pairs.setdefault(sequence, []).append((value, base))
    return pairs, skipped


def bootstrap_interval(differences, samples=10000, seed=0, confidence=0.95):
    """differences: sekans başına bir fark. Döner: (alt, üst)."""
    differences = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    chosen = rng.integers(0, len(differences), (samples, len(differences)))
    tail = (1 - confidence) / 2
    low, high = np.quantile(differences[chosen].mean(1), [tail, 1 - tail])
    return float(low), float(high)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="deney klasörleri ya da per_sequence.csv dosyaları")
    parser.add_argument("--method", required=True)
    parser.add_argument("--reference", default="takipci")
    parser.add_argument("--metric", default="success_auc", help="ör. success_auc, precision20, recovery")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error("--samples en az 1 olmalı")

    pairs, skipped = paired_values([read_rows(p) for p in args.runs], args.method, args.reference, args.metric)
    if len(pairs) < 2:
        raise SystemExit("Bootstrap için en az 2 ölçülebilen sekans gerekir")
    means = np.array([np.mean(values, axis=0) for values in pairs.values()])  # (sekans, 2)
    differences = means[:, 0] - means[:, 1]
    low, high = bootstrap_interval(differences, args.samples, args.seed)
    print(f"{args.metric}: {len(pairs)} sekans, {sum(map(len, pairs.values()))} çift"
          + (f" ({skipped} çift ölçülemediği için atlandı)" if skipped else ""))
    print(f"  {args.method}: {means[:, 0].mean():.3f}")
    print(f"  {args.reference}: {means[:, 1].mean():.3f}")
    print(f"  fark {differences.mean():+.3f}, %95 aralık [{low:+.3f}; {high:+.3f}]")


if __name__ == "__main__":
    main()
