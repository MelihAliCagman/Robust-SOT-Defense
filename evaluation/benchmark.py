"""Sekans kümesinde yöntem karşılaştırması (OTB "tek geçiş" düzeni).

Takipçi ilk karenin gerçek kutusuyla başlatılır ve sona kadar bir daha düzeltilmez.
- Success AUC ve Precision@20 önce her sekansta, sonra sekanslar üzerinden ortalanır
  (uzun sekanslar ağırlık kazanmaz). Gerçek kutusu geçersiz kareler sayılmaz.
- "Kötü / iyi sekans": referans yönteme göre AUC farkı WORSE_MARGIN'i aşan sekans sayısı.
- FPS: toplam kare / toplam takip süresi. Kareler önceden belleğe alınır (diskten okuma sayılmaz).
  Bilgisayarda başka iş varsa FPS düşer. Kapanma modunda takipçi çalışmadığı için kapalı kalan
  kare çoksa FPS yüksek çıkar; hız karşılaştırması occluded_share ile birlikte okunmalıdır.
- OTB hangi karelerin kapalı olduğunu söylemediği için Recovery yalnızca yapay kapanmalı kesitlerde
  (utils/otb_occlusion.py) ölçülür. Orada ayrıca kapanma bittikten sonraki karelerin AUC'si verilir:
  hedef örtülüyken kutunun yeri tahmindir, asıl soru hedefin sonra geri bulunup bulunmadığıdır.
"""
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from configs.tracker_config import Config
from core.confidence_net import LearnedGate
from core.pipeline import run_baseline, run_pipeline
from evaluation.metrics import per_frame, precision_at, reacquire_delay, recovery_rate, success_auc

REFERENCE = "takipci"               # karşılaştırma tabanı: takipçi tek başına
SEARCH_SCALES = (0.8, 1.0, 1.25)    # ",olcek" seçeneğinde denenen boyutlar
WORSE_MARGIN = 0.01                 # bundan küçük AUC farkı "aynı" sayılır
CORRECT_IOU = 0.5                   # güven skoru sınanırken "takipçi doğru" sayılan örtüşme
OVERLAP_THRESHOLDS = np.linspace(0, 1, 21)
PIXEL_THRESHOLDS = np.arange(0, 51)
METHOD_HELP = ("takipci | esik:<skor> | aramasiz:<skor> | ogrenilmis | ag:<model>[@<eşik>]; "
               "sistem yöntemlerine ek seçenek: ,surdur (takipçi durdurulmaz), ,onay=<kare>, "
               ",kimlik=<ncc|renk|resnet|siam>, ,olcek (temiz ilk görüntüyle ve farklı boyutlarda arama) ve "
               ",buyume=<oran> (kutu alanı bu kadar katından fazla büyürse güvenme), "
               ",denetim=<kare> (normal takipte art arda bu kadar kare kimlik uymazsa kapanma ilan et; kimlik= ister)")


@dataclass(frozen=True)
class Method:
    name: str
    run: Callable  # (kareler, ilk_kutu, takipçi) -> kare başına sonuç listesi


def _parse_options(spec, options, identities):
    """["surdur", "onay=3"] -> Config alanları.

    Seçenek verilmeyen alanlar Config varsayılanından değil buradan gelir: varsayılanlar değişse de
    bir yöntem tanımının anlamı (ve kayıtlı koşuların tekrarı) değişmez.
    """
    fields = {"keep_tracking": False, "confirm_frames": 1, "search_scales": (1.0,),
              "search_first_template": False, "max_growth": 0.0, "identity_patience": 0}
    identity = None
    for option in options:
        key, _, value = option.partition("=")
        if option == "surdur":
            fields["keep_tracking"] = True
        elif key == "onay" and value.isdigit() and int(value) >= 1:
            fields["confirm_frames"] = int(value)
        elif key == "buyume" and value:
            fields["max_growth"] = float(value)
        elif key == "denetim" and value.isdigit() and int(value) >= 1:
            fields["identity_patience"] = int(value)
        elif option == "olcek":
            fields.update(search_scales=SEARCH_SCALES, search_first_template=True)
        elif key == "kimlik":
            if not identities or value not in identities:
                raise ValueError(f"{spec!r} için {value!r} kimlik yöntemi ve eşiği gerekir (--identity_thresholds)")
            identity, fields["identity_thr"] = identities[value]
        else:
            raise ValueError(f"Bilinmeyen yöntem seçeneği: {option!r} ({spec!r})")
    if fields["identity_patience"] and identity is None:
        raise ValueError(f"denetim= seçeneği kimlik= ister ({spec!r})")
    return fields, identity


def parse_method(spec, net=None, net_thr=None, gates=None, identities=None):
    """Yöntem tanımından Method üretir.

    takipci          takipçi tek başına
    esik:0.45        sistemimiz: skor eşiği + Kalman + yeniden yakalama
    aramasiz:0.45    aynı sistem, yeniden yakalama kapalı
    ogrenilmis       sistemimiz, karar öğrenilmiş güven ağından (net ve net_thr gerekir)
    ag:lstm          karar gates içindeki modelden, doğrulamada seçilen eşiğiyle (core.model_io.load_gates)
    ag:lstm@0.7      aynı model, verilen eşikle
    Sistem yöntemlerine virgülle seçenek eklenir: "esik:0.3,surdur,onay=3"
    surdur yoksa kapanmada takipçi durdurulur; onay yoksa ilk güvenilmeyen karede kapanma ilan edilir.
    identities: {ad: (kimlik modeli, eşik)}; "esik:0.3,surdur,kimlik=resnet"
    """
    if spec == REFERENCE:
        return Method(spec, run_baseline)
    base, *options = spec.split(",")
    fields, identity = _parse_options(spec, options, identities)
    if base == "ogrenilmis":
        if net is None or net_thr is None:
            raise ValueError("ogrenilmis yöntemi için eğitilmiş ağ ve eşiği gerekir")
        learned_cfg = Config(**fields)
        return Method(spec, lambda frames, box, tracker: run_pipeline(
            frames, box, tracker, learned_cfg, gate=LearnedGate(net, net_thr), identity=identity))
    kind, _, value = base.partition(":")
    if kind == "ag" and value:
        name, _, override = value.partition("@")
        if not gates or name not in gates:
            raise ValueError(f"{spec!r} için --gates dosyasında {name!r} modeli gerekir")
        model, threshold = gates[name]
        threshold = float(override) if override else threshold
        gate_cfg = Config(**fields)
        return Method(spec, lambda frames, box, tracker: run_pipeline(
            frames, box, tracker, gate_cfg, gate=LearnedGate(model, threshold), identity=identity))
    if kind in ("esik", "aramasiz") and value:
        cfg = Config(score_thr=float(value), **fields)
        return Method(spec, lambda frames, box, tracker: run_pipeline(
            frames, box, tracker, cfg, redetect=kind == "esik", identity=identity))
    raise ValueError(f"Bilinmeyen yöntem: {spec!r} (beklenen: {METHOD_HELP})")


def run_sequence(sequence, frames, methods, new_tracker, clock=time.perf_counter):
    """Bir sekansta bütün yöntemleri koşar.

    Döner: {yöntem adı: {"boxes": (N, 4), "scores": (N,), "occluded": (N,) bool, "seconds": float}}
    """
    outputs = {}
    for method in methods:
        tracker = new_tracker()
        started = clock()
        results = method.run(frames, sequence.init_box, tracker)
        seconds = clock() - started
        outputs[method.name] = {
            "boxes": np.array([r["box"] for r in results], dtype=float),
            "scores": np.array([r["score"] for r in results], dtype=float),
            "occluded": np.array([r["state"] != 0 for r in results]),
            "seconds": seconds,
        }
    return outputs


def score_boxes(sequence, boxes):
    """Tahmin kutularını gerçek kutularla ölçer (yalnızca geçerli karelerde)."""
    if len(boxes) != len(sequence):
        raise ValueError(f"{sequence.name}: {len(sequence)} kare için {len(boxes)} tahmin")
    ious, errors = per_frame(boxes.tolist(), sequence.boxes.tolist())
    ious, errors = ious[sequence.valid], errors[sequence.valid]
    return {
        "success_auc": success_auc(ious),
        "precision20": precision_at(errors),
        "success_curve": np.array([(ious > t).mean() for t in OVERLAP_THRESHOLDS]),
        "precision_curve": np.array([(errors <= t).mean() for t in PIXEL_THRESHOLDS]),
    }


def occlusion_scores(sequence, boxes, hidden):
    """Yapay kapanmalı kesit için geri bulma ölçüleri. hidden: kare başına 1 = hedef örtülü.

    recovery: kapanma bitişinden sonra 10 kare içinde IoU > 0,5 görülme oranı.
    after_success_auc: son örtülü kareden sonraki geçerli karelerin AUC'si.
    reacquired, reacquire_delay: kutunun hedefe oturma oranı ve gecikmesi (kare), bkz. metrics.reacquire_delay.
    Kesitte örtülü kare yoksa ya da sonrası kalmadıysa NaN.
    """
    ious, _ = per_frame(boxes.tolist(), sequence.boxes.tolist())
    covered = np.flatnonzero(hidden)
    after = sequence.valid.copy()
    after[:covered[-1] + 1 if covered.size else len(after)] = False
    reacquired, delay = reacquire_delay(ious, hidden, sequence.valid)
    return {
        "reacquired": reacquired,
        "reacquire_delay": delay,
        "recovery": recovery_rate(ious, hidden),
        "after_success_auc": success_auc(ious[after]) if after.any() else float("nan"),
    }


def tracked_before(sequence, boxes, hidden):
    """Referans yöntem, ilk örtülü kareden hemen önce hedefin üstünde miydi?"""
    covered = np.flatnonzero(hidden)
    if not covered.size or covered[0] == 0:
        return False
    index = covered[0] - 1
    ious, _ = per_frame(boxes[index:index + 1].tolist(), sequence.boxes[index:index + 1].tolist())
    return bool(ious[0] >= CORRECT_IOU)


def confidence_samples(sequence, output, hidden=None):
    """Takipçi skorunun ayırt ediciliği için (etiket, skor) çiftleri.

    Etiket 1: takipçi kutusu doğru (IoU >= CORRECT_IOU) ve, hidden verildiyse, hedef örtülü değil.
    İlk kare (başlatma) ve geçersiz kareler atlanır. output: REFERENCE yönteminin çıktısı.
    """
    ious, _ = per_frame(output["boxes"].tolist(), sequence.boxes.tolist())
    keep = sequence.valid.copy()
    keep[0] = False
    correct = ious >= CORRECT_IOU
    if hidden is not None:
        correct &= np.asarray(hidden) == 0
    return correct[keep].astype(int), output["scores"][keep]


def sequence_rows(sequence, outputs, occluded_sequence, hidden=None):
    """Sekansın yöntem başına tablo satırı ve eğrileri. Döner: (satırlar, {yöntem: ölçümler}).

    hidden verilirse (yapay kapanma) satırlara recovery, after_success_auc ve tracked_before eklenir.
    """
    rows, measured = [], {}
    before = None
    if hidden is not None and REFERENCE in outputs:
        before = int(tracked_before(sequence, outputs[REFERENCE]["boxes"], hidden))
    for name, output in outputs.items():
        scores = score_boxes(sequence, output["boxes"])
        measured[name] = scores
        rows.append({
            "sequence": sequence.name, "method": name, "occlusion": int(occluded_sequence),
            "frames": len(sequence), "success_auc": scores["success_auc"], "precision20": scores["precision20"],
            "occluded_share": float(output["occluded"].mean()), "seconds": output["seconds"],
        })
        if hidden is not None:
            rows[-1].update(occlusion_scores(sequence, output["boxes"], hidden),
                            hidden_frames=int(np.sum(hidden)), tracked_before=before)
    return rows, measured


def _mean(rows, key):
    """NaN olan (ölçülemeyen) satırlar atlanır."""
    values = [row[key] for row in rows if not np.isnan(row[key])]
    return float(np.mean(values)) if values else float("nan")


def summarize(rows, reference=REFERENCE):
    """Sekans satırlarından yöntem başına özet. Referans koşulmadıysa kötü/iyi sayıları None olur."""
    methods = list(dict.fromkeys(row["method"] for row in rows))
    base = {row["sequence"]: row["success_auc"] for row in rows if row["method"] == reference}
    summary = []
    for method in methods:
        mine = [row for row in rows if row["method"] == method]
        occluded = [row for row in mine if row["occlusion"]]
        worse = better = None
        if base and method != reference:
            differences = [row["success_auc"] - base[row["sequence"]] for row in mine]
            worse = sum(d < -WORSE_MARGIN for d in differences)
            better = sum(d > WORSE_MARGIN for d in differences)
        summary.append({
            "method": method, "sequences": len(mine),
            "success_auc": _mean(mine, "success_auc"), "precision20": _mean(mine, "precision20"),
            "occlusion_sequences": len(occluded),
            "occlusion_success_auc": _mean(occluded, "success_auc"),
            "occlusion_precision20": _mean(occluded, "precision20"),
            "fps": sum(row["frames"] for row in mine) / max(sum(row["seconds"] for row in mine), 1e-9),
            "worse_than_reference": worse, "better_than_reference": better,
        })
        if "recovery" in mine[0]:
            tracked = [row for row in mine if row["tracked_before"]]
            summary[-1].update({
                "recovery": _mean(mine, "recovery"), "after_success_auc": _mean(mine, "after_success_auc"),
                # takipçinin kapanmadan hemen önce hedefte olduğu sekanslar: geri bulmanın anlamlı olduğu durum
                "tracked_sequences": len(tracked), "tracked_recovery": _mean(tracked, "recovery"),
                "tracked_after_success_auc": _mean(tracked, "after_success_auc"),
            })
    return summary


def format_summary(summary):
    """Özetin ekranda okunacak tablosu."""
    header = (f"{'yöntem':16s} {'sekans':>6s} {'AUC':>6s} {'P@20':>6s} | {'kapanmalı':>9s} {'AUC':>6s} "
              f"{'P@20':>6s} | {'FPS':>6s} {'kötü':>5s} {'iyi':>4s}")
    lines = [header, "-" * len(header)]
    for s in summary:
        worse = "-" if s["worse_than_reference"] is None else str(s["worse_than_reference"])
        better = "-" if s["better_than_reference"] is None else str(s["better_than_reference"])
        lines.append(f"{s['method']:16s} {s['sequences']:6d} {s['success_auc']:6.3f} {s['precision20']:6.3f} | "
                     f"{s['occlusion_sequences']:9d} {s['occlusion_success_auc']:6.3f} "
                     f"{s['occlusion_precision20']:6.3f} | {s['fps']:6.1f} {worse:>5s} {better:>4s}")
    if summary and "recovery" in summary[0]:
        header = (f"{'yöntem':16s} {'geri bulma':>10s} {'sonrası AUC':>11s} | {'kapanma öncesi hedefte':>22s} "
                  f"{'geri bulma':>10s} {'sonrası AUC':>11s}")
        lines += ["", header, "-" * len(header)]
        for s in summary:
            lines.append(f"{s['method']:16s} {s['recovery']:10.3f} {s['after_success_auc']:11.3f} | "
                         f"{s['tracked_sequences']:22d} {s['tracked_recovery']:10.3f} "
                         f"{s['tracked_after_success_auc']:11.3f}")
    return "\n".join(lines)
