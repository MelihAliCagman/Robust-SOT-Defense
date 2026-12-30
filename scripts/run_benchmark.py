"""OTB100 bölmesinde yöntemleri koşar, tabloyu ve grafikleri experiments/ altına kaydeder.

Kullanım:
    python scripts/run_benchmark.py --split val
    python scripts/run_benchmark.py --split val --methods takipci esik:0.3 esik:0.45 aramasiz:0.45
    python scripts/run_benchmark.py --split val --methods takipci esik:0.3,surdur,onay=3
    python scripts/run_benchmark.py --split val --gates experiments/<koşu>/gates.json --methods takipci ag:lstm,surdur
    python scripts/run_benchmark.py --split val --methods takipci ogrenilmis --net confidence_net.pkl
    python scripts/run_benchmark.py --split val --synthetic_occlusion
    python scripts/run_benchmark.py --sequences David Jogging.1 --max_frames 100

Test bölmesi yalnızca nihai ölçüm içindir: içinde test sekansı olan her koşu --final ister.
Eşik ve ayarlar doğrulama (val) bölmesinde seçilir.

Kayıtlar: per_sequence.csv, summary.csv, metrics.json, success.png, precision.png, roc.png
(takipçi skorunun ROC'u) ve predictions.npz (bütün tahmin kutuları; ölçümler yeniden hesaplanabilir).
--synthetic_occlusion: her sekanstan tek yapay kapanmalı bir kesit alınır ve geri bulma da ölçülür;
kapanma planları occlusions.csv dosyasına yazılır.
"""
import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.tracker_config import Config
from core.backbone import OpenCVTracker
from core.confidence_net import ConfidenceNet
from core.identity import build_identity, default_identity_name
from core.model_io import load_gates
from evaluation import benchmark
from evaluation.experiment import Experiment
from evaluation.plots import plot_curves, plot_roc
from utils.otb_dataset import DEFAULT_ROOT, list_sequences, load_sequence, load_split
from utils.otb_occlusion import make_clip


IDENTITY_THRESHOLDS = Path(__file__).resolve().parents[1] / "configs" / "identity_thresholds.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--split", choices=["train", "val", "test"])
    target.add_argument("--sequences", nargs="+", metavar="SEKANS")
    parser.add_argument("--methods", nargs="+", help=benchmark.METHOD_HELP +
                        " (varsayılan: takipci ve güncel sistem; eğitilmiş ağırlık varsa siam, yoksa resnet)")
    parser.add_argument("--model", default="vit.onnx", help="takipçi modeli")
    parser.add_argument("--net", help="ogrenilmis yöntemi için confidence_net.pkl")
    parser.add_argument("--gates", help="ag:<model> yöntemleri için train_confidence.py'nin gates.json dosyası")
    parser.add_argument("--identity_thresholds", default=IDENTITY_THRESHOLDS,
                        help="kimlik= seçeneği için calibrate_identity.py'nin eşik dosyası")
    parser.add_argument("--thresholds", default="gate_thresholds.npz", help="ağın doğrulamada seçilen eşiği")
    parser.add_argument("--occlusion_only", action="store_true", help="yalnızca kapanma etiketli sekanslar")
    parser.add_argument("--max_frames", type=int, help="sekans başına en fazla kare (yalnızca deneme için)")
    parser.add_argument("--synthetic_occlusion", action="store_true", help="yapay kapanmalı kesitlerde ölç")
    parser.add_argument("--occlusion_seed", type=int, default=0, help="yapay kapanma planının tohumu")
    parser.add_argument("--final", action="store_true", help="test sekanslarında koşmaya izin ver")
    parser.add_argument("--root", default=DEFAULT_ROOT, help="OTB sekans klasörü")
    parser.add_argument("--run_name", default="benchmark")
    parser.add_argument("--log_dir")
    args = parser.parse_args(argv)
    if args.methods is None:
        args.methods = ["takipci", f"esik:0.3,surdur,kimlik={default_identity_name()},olcek"]
        print(f"yöntemler: {' | '.join(args.methods)}")
    if args.occlusion_only and not args.split:
        parser.error("--occlusion_only yalnızca --split ile kullanılır")
    if args.max_frames is not None and args.max_frames < 2:
        parser.error("--max_frames en az 2 olmalı")
    if args.max_frames is not None and args.synthetic_occlusion:
        parser.error("--max_frames yapay kapanma ile kullanılmaz (kesit uzunluğu plandan gelir)")
    return args


def select_sequences(args, available):
    """Koşulacak adlar ve listede olup indirilmemiş olanlar. Test sekansı --final olmadan seçilemez."""
    wanted = load_split(args.split, args.occlusion_only) if args.split else list(dict.fromkeys(args.sequences))
    locked = sorted(set(wanted) & set(load_split("test")))
    if locked and not args.final:
        raise SystemExit(f"Test bölmesi kilitli ({len(locked)} sekans, örn. {locked[:3]}). "
                         "Yalnızca nihai ölçümde --final ile açın; ayar seçimi için --split val kullanın.")
    missing = [name for name in wanted if name not in available]
    if args.sequences and missing:
        raise SystemExit(f"Bulunamayan sekans: {' '.join(missing)}")
    names = [name for name in wanted if name in available]
    if not names:
        raise SystemExit("Koşulacak sekans yok (veri indirildi mi? python scripts/check_otb.py)")
    return names, missing


def uses_net(specs):
    return any(spec.split(",")[0] == "ogrenilmis" for spec in specs)


def load_identities(specs, threshold_file):
    """Yöntemlerde geçen kimlik modellerini bir kez yükler: {ad: (model, eşik)}."""
    names = {option.partition("=")[2] for spec in specs for option in spec.split(",") if option.startswith("kimlik=")}
    if not names:
        return None
    thresholds = json.loads(Path(threshold_file).read_text(encoding="utf-8"))
    return {name: (build_identity(name), float(thresholds[name])) for name in names}


def build_methods(args):
    net, net_thr = None, None
    if uses_net(args.methods):
        if not args.net:
            raise SystemExit("ogrenilmis yöntemi için --net verin")
        net = ConfidenceNet.load(args.net)
        net_thr = float(np.load(args.thresholds)["thr_p"])
    try:
        gates = load_gates(args.gates) if args.gates else None
        identities = load_identities(args.methods, args.identity_thresholds)
        methods = [benchmark.parse_method(spec, net, net_thr, gates, identities)
                   for spec in dict.fromkeys(args.methods)]
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(str(error))
    return methods, net_thr


def save_plots(run, curves, samples):
    for key, x, x_label, y_label, filename in [
            ("success_curve", benchmark.OVERLAP_THRESHOLDS, "örtüşme eşiği", "başarı oranı", "success.png"),
            ("precision_curve", benchmark.PIXEL_THRESHOLDS, "merkez hatası eşiği (piksel)", "hassasiyet",
             "precision.png")]:
        mean_curves = {name: np.mean(values[key], axis=0) for name, values in curves.items()}
        plot_curves(x, mean_curves, run.path(filename), x_label, y_label)
    if samples:
        labels = np.concatenate([s[0] for s in samples])
        scores = np.concatenate([s[1] for s in samples])
        if 0 < labels.sum() < len(labels):  # ROC iki sınıf da varsa tanımlıdır
            plot_roc(labels, {"takipçi skoru": scores}, run.path("roc.png"))
            run.log_metrics({"tracker_score": {"frames": len(labels), "correct_share": float(labels.mean()),
                                               "auroc": float(roc_auc_score(labels, scores))}})


def main(argv=None):
    args = parse_args(argv)
    if not Path(args.model).is_file():
        raise SystemExit(f"Takipçi modeli bulunamadı: {args.model}")
    names, missing = select_sequences(args, set(list_sequences(args.root)))
    methods, net_thr = build_methods(args)
    occlusion = set(load_split("train", True) + load_split("val", True) + load_split("test", True))
    if missing:
        print(f"UYARI: listede olup indirilmemiş {len(missing)} sekans atlanıyor: {' '.join(missing)}")

    params = {"split": args.split, "occlusion_only": args.occlusion_only, "final": args.final,
              "methods": [m.name for m in methods], "sequences": names, "missing_sequences": missing,
              "max_frames": args.max_frames,
              "occlusion_seed": args.occlusion_seed if args.synthetic_occlusion else None,
              "tracker_config_defaults": asdict(Config()), "threshold_net": net_thr}
    with Experiment(args.run_name, params, args.log_dir) as run:
        run.add_input("tracker_model", args.model)
        if any("kimlik=" in spec for spec in args.methods):
            run.add_input("identity_thresholds", args.identity_thresholds)
        if args.gates:
            run.add_input("gates", args.gates)
        if uses_net(args.methods):
            run.add_input("net", args.net)
            run.add_input("thresholds", args.thresholds)

        rows, predictions, samples, plans = [], {}, [], []
        curves = {m.name: {"success_curve": [], "precision_curve": []} for m in methods}
        for index, name in enumerate(names, 1):
            sequence = load_sequence(name, args.root)
            hidden = None
            if args.synthetic_occlusion:
                clip = make_clip(sequence, args.occlusion_seed)
                if clip is None:
                    print(f"[{index}/{len(names)}] {name:14s} atlandı: yapay kapanma için çok kısa", flush=True)
                    continue
                sequence, frames, hidden = clip.sequence, clip.frames, clip.hidden
                plans.append({"sequence": name, "start": clip.start, "length": clip.length, "kind": clip.kind,
                              "mode": clip.mode, "hidden_frames": int(hidden.sum()), "frames": len(sequence)})
                run.log_table("occlusions", plans)
            else:
                if args.max_frames:
                    sequence = replace(sequence, frame_paths=sequence.frame_paths[:args.max_frames],
                                       boxes=sequence.boxes[:args.max_frames])
                frames = sequence.load_frames()
            outputs = benchmark.run_sequence(sequence, frames, methods,
                                             lambda: OpenCVTracker("vit", args.model))
            new_rows, measured = benchmark.sequence_rows(sequence, outputs, name in occlusion, hidden)
            rows += new_rows
            for method, values in measured.items():
                for key in curves[method]:
                    curves[method][key].append(values[key])
                predictions[f"{name}|{method}"] = outputs[method]["boxes"].astype(np.float32)
            if benchmark.REFERENCE in outputs:
                samples.append(benchmark.confidence_samples(sequence, outputs[benchmark.REFERENCE], hidden))
            line = "  ".join(f"{r['method']} {r['success_auc']:.3f}" for r in new_rows)
            print(f"[{index}/{len(names)}] {name:14s} AUC: {line}", flush=True)
            run.log_table("per_sequence", rows)  # her sekanstan sonra: yarıda kalırsa sonuçlar durur

        if not rows:
            raise SystemExit("Hiçbir sekans ölçülemedi")
        summary = benchmark.summarize(rows)
        run.log_table("summary", summary)
        run.log_metrics({"summary": {s["method"]: s for s in summary}})
        np.savez_compressed(run.path("predictions.npz"), **predictions)
        save_plots(run, curves, samples)
        print()
        print(benchmark.format_summary(summary))
        print(f"deney kaydı: {run.dir}")


if __name__ == "__main__":
    main()
