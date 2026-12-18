"""Kịch bản D (đa seed + đối chứng): đánh giá độ bền vững với nhiễu trắng trên 5 seed
cho Mean-pool-D16, Circle-D16 và Circle-D32 trên cùng bộ waveform/phổ log-Mel GSC v2.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F

from circlematch.preprocessing import MelFrontend
from scenario_common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_WEIGHTS_ROOT,
    FeatureStore,
    ScenarioError,
    add_white_noise,
    choose_device,
    configure_terminal,
    load_checked_model,
    load_waveform_store,
    metrics_from_confusion,
    resolve_checkpoint,
    resolve_data_root,
    sample_mean_std,
)


MODEL_GROUPS: list[tuple[str, list[str]]] = [
    (
        "Mean-pool-D16",
        [
            "checkpoints/gsc_v2/D16_mean_linear_01_best.pt",
            "checkpoints/gsc_v2/D16_mean_linear_02_best.pt",
            "checkpoints/gsc_v2/D16_mean_linear_03_best.pt",
            "checkpoints/gsc_v2/D16_mean_linear_04_best.pt",
            "checkpoints/gsc_v2/D16_mean_linear_05_best.pt",
        ],
    ),
    (
        "Circle-D16",
        [
            "D16_09.pt",
            "D16_10.pt",
            "D16_11.pt",
            "D16_12.pt",
            "D16_13.pt",
        ],
    ),
    (
        "Circle-D32",
        [
            "D32_01.pt",
            "D32_02.pt",
            "D32_03.pt",
            "D32_04.pt",
            "D32_05.pt",
        ],
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--data-seed", type=int, default=59185)
    parser.add_argument("--noise-seed", type=int, default=59185)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--snr-levels", type=float, nargs="+", default=[20.0, 10.0, 0.0])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/scenario_d_multiseed.json"),
    )
    return parser.parse_args()


def extract_mel_features(
    waveforms: torch.Tensor,
    frontend: torch.nn.Module,
    device: str,
    batch_size: int,
) -> torch.Tensor:
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(waveforms), batch_size):
            audio = waveforms[start : start + batch_size].to(device)
            chunks.append(frontend(audio).cpu())
    return torch.cat(chunks, dim=0).contiguous()


def evaluate_cached_features(
    model: torch.nn.Module,
    features: torch.Tensor,
    targets: torch.Tensor,
    device: str,
    batch_size: int,
) -> dict[str, Any]:
    model.eval()
    classes = int(model.model_args["num_classes"])
    confusion = torch.zeros(classes, classes, dtype=torch.long)
    loss_sum = 0.0
    confidences = []
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(targets), batch_size):
            batch_feat = features[start : start + batch_size].to(device)
            batch_tgt = targets[start : start + batch_size].to(device)
            logits = model(batch_feat).float()
            if not torch.isfinite(logits).all():
                raise FloatingPointError("non-finite logits")
            loss_sum += F.cross_entropy(logits, batch_tgt, reduction="sum").item()
            indices = batch_tgt.cpu() * classes + logits.argmax(dim=1).cpu()
            confusion += torch.bincount(indices, minlength=classes * classes).reshape(
                classes, classes
            )
            confidences.append(logits.softmax(dim=1).amax(dim=1).cpu())
    result = metrics_from_confusion(confusion, loss_sum)
    result["elapsed_seconds"] = time.perf_counter() - started
    result["mean_confidence"] = float(torch.cat(confidences).mean().item())
    return result


def summarize_group(per_seed: list[dict[str, Any]], condition_keys: list[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key in condition_keys:
        accs = [row["conditions"][key]["accuracy"] for row in per_seed]
        deltas = [row["conditions"][key]["delta_vs_clean_pp"] for row in per_seed]
        f1s = [row["conditions"][key]["macro_f1"] for row in per_seed]
        fars = [row["conditions"][key]["false_alarm_rate"] for row in per_seed]
        confs = [row["conditions"][key]["mean_confidence"] for row in per_seed]

        acc_m, acc_s = sample_mean_std(accs)
        del_m, del_s = sample_mean_std(deltas)
        f1_m, f1_s = sample_mean_std(f1s)
        far_m, far_s = sample_mean_std(fars)
        cnf_m, cnf_s = sample_mean_std(confs)

        summary[key] = {
            "accuracy_mean": round(acc_m, 4),
            "accuracy_sd": round(acc_s, 4),
            "delta_vs_clean_mean_pp": round(del_m, 4),
            "delta_vs_clean_sd_pp": round(del_s, 4),
            "macro_f1_mean": round(f1_m, 4),
            "macro_f1_sd": round(f1_s, 4),
            "false_alarm_rate_mean": round(far_m, 4),
            "false_alarm_rate_sd": round(far_s, 4),
            "mean_confidence_mean": round(cnf_m, 4),
            "mean_confidence_sd": round(cnf_s, 4),
        }
    return summary


def main() -> int:
    configure_terminal()
    args = parse_args()
    t0 = time.perf_counter()
    try:
        args.device = choose_device(args.device)
        torch.set_num_threads(args.threads)
        root = resolve_data_root(args.data_root, "gsc_v2")
        store = load_waveform_store(
            "gsc_v2",
            root,
            args.batch_size,
            args.workers,
            args.data_seed,
            args.max_samples,
        )
        frontend = MelFrontend().to(args.device).eval()

        # Precompute Mel features ONCE per SNR condition (exact match with scenario_d.py)
        condition_specs: list[tuple[str, str, int | None]] = [("clean", "Sạch", None)]
        for index, snr in enumerate(args.snr_levels):
            condition_specs.append((f"white_{snr:g}db", f"Nhiễu trắng {snr:g} dB", args.noise_seed + index))

        cached_features: dict[str, torch.Tensor] = {}
        for key, label, seed in condition_specs:
            if seed is None:
                wave = store.waveforms
            else:
                snr_val = float(key.replace("white_", "").replace("db", ""))
                wave = add_white_noise(store.waveforms, snr_val, seed)
            cached_features[key] = extract_mel_features(wave, frontend, args.device, args.batch_size)
            if seed is not None:
                del wave
        del frontend
        gc.collect()

        condition_keys = [k for k, _, _ in condition_specs]
        report_groups: dict[str, Any] = {}

        for group_name, ckpt_list in MODEL_GROUPS:
            per_seed_rows: list[dict[str, Any]] = []
            params_count = None
            for ckpt_spec in ckpt_list:
                ckpt_path = resolve_checkpoint(ckpt_spec, args.weights_root, "gsc_v2")
                model, info = load_checked_model(ckpt_path, "gsc_v2", store.labels, args.device)
                params_count = int(info["parameters"])
                cond_results: dict[str, Any] = {}
                clean_acc = None
                for key, _, _ in condition_specs:
                    metrics = evaluate_cached_features(
                        model,
                        cached_features[key],
                        store.targets,
                        args.device,
                        args.batch_size,
                    )
                    if key == "clean":
                        clean_acc = metrics["accuracy"]
                    metrics["delta_vs_clean_pp"] = metrics["accuracy"] - clean_acc
                    cond_results[key] = {
                        "accuracy": round(metrics["accuracy"], 4),
                        "delta_vs_clean_pp": round(metrics["delta_vs_clean_pp"], 4),
                        "macro_f1": round(metrics["macro_f1"], 4),
                        "macro_recall": round(metrics["macro_recall"], 4),
                        "false_alarm_rate": round(metrics["false_alarm_rate"], 4),
                        "mean_confidence": round(metrics["mean_confidence"], 4),
                    }
                per_seed_rows.append(
                    {
                        "checkpoint": ckpt_path.name,
                        "path": str(ckpt_path),
                        "parameters": params_count,
                        "conditions": cond_results,
                    }
                )
                del model
                gc.collect()

            report_groups[group_name] = {
                "parameters": params_count,
                "num_seeds": len(per_seed_rows),
                "summary": summarize_group(per_seed_rows, condition_keys),
                "per_seed": per_seed_rows,
            }

        # Direct comparisons: Circle-D16 vs Mean-pool-D16, and Circle-D32 vs Circle-D16
        comparisons: dict[str, Any] = {}
        for key in condition_keys:
            c16 = report_groups["Circle-D16"]["summary"][key]
            m16 = report_groups["Mean-pool-D16"]["summary"][key]
            c32 = report_groups["Circle-D32"]["summary"][key]
            comparisons[key] = {
                "circle_d16_minus_mean_pool_acc_pp": round(c16["accuracy_mean"] - m16["accuracy_mean"], 4),
                "circle_d16_minus_mean_pool_far_pp": round(c16["false_alarm_rate_mean"] - m16["false_alarm_rate_mean"], 4),
                "circle_d32_minus_circle_d16_acc_pp": round(c32["accuracy_mean"] - c16["accuracy_mean"], 4),
                "circle_d32_minus_circle_d16_far_pp": round(c32["false_alarm_rate_mean"] - c16["false_alarm_rate_mean"], 4),
            }

        payload = {
            "dataset": "gsc_v2",
            "split": "testing",
            "samples": len(store),
            "data_seed": args.data_seed,
            "noise_seed": args.noise_seed,
            "snr_levels": args.snr_levels,
            "provenance": store.provenance,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "groups": report_groups,
            "comparisons": comparisons,
        }

        out_path = args.output
        if not out_path.is_absolute():
            out_path = Path(__file__).resolve().parent / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        # Print full-metric tables (keeping all 4 metrics: Accuracy, Delta vs Clean, FAR, Mean Confidence)
        print(f"Kịch bản D (5 seed) | GSC v2 testing ({len(store):,} mẫu) | hoàn tất trong {payload['elapsed_seconds']:.1f}s")
        for group_name, _ in MODEL_GROUPS:
            g = report_groups[group_name]
            print(f"\n--- {group_name} ({g['parameters']:,} tham số | trung bình ± SD trên {g['num_seeds']} seed) ---")
            h = (
                f"{'Điều kiện':<18} | {'Accuracy (%)':>16} | {'Δ so với sạch (pp)':>18} | "
                f"{'False Alarm (%)':>16} | {'Mean Confidence':>16}"
            )
            print(h)
            print("-" * len(h))
            for key, label, _ in condition_specs:
                s = g["summary"][key]
                delta_str = "+0.00 ± 0.00" if key == "clean" else f"{s['delta_vs_clean_mean_pp']:+6.2f} ± {s['delta_vs_clean_sd_pp']:4.2f}"
                print(
                    f"{label:<18} | "
                    f"{s['accuracy_mean']:6.2f} ± {s['accuracy_sd']:4.2f}% | "
                    f"{delta_str:>18} | "
                    f"{s['false_alarm_rate_mean']:6.2f} ± {s['false_alarm_rate_sd']:4.2f}% | "
                    f"{s['mean_confidence_mean']:6.3f} ± {s['mean_confidence_sd']:5.3f}"
                )

        print("\n=== ĐỐI CHIẾU SONG SONG (Circle-D16 vs Mean-pool-D16 & Circle-D32) ===")
        header = f"{'Điều kiện':<18} | {'Mean-pool-D16':>16} | {'Circle-D16':>16} | {'Circle-D32':>16} | {'D16 − Mean':>11}"
        print(header)
        print("-" * len(header))
        for key, label, _ in condition_specs:
            m16 = report_groups["Mean-pool-D16"]["summary"][key]
            c16 = report_groups["Circle-D16"]["summary"][key]
            c32 = report_groups["Circle-D32"]["summary"][key]
            diff = comparisons[key]["circle_d16_minus_mean_pool_acc_pp"]
            print(
                f"{label:<18} | "
                f"{m16['accuracy_mean']:6.2f} ± {m16['accuracy_sd']:4.2f}% | "
                f"{c16['accuracy_mean']:6.2f} ± {c16['accuracy_sd']:4.2f}% | "
                f"{c32['accuracy_mean']:6.2f} ± {c32['accuracy_sd']:4.2f}% | "
                f"{diff:+9.2f} pp"
            )

        print(f"\nĐã lưu kết quả chi tiết tại: {out_path}")
        return 0
    except (ScenarioError, FileNotFoundError, OSError, ValueError, RuntimeError, FloatingPointError) as error:
        print(f"[LỖI] {type(error).__name__}: {error}")
        return 2
    finally:
        gc.collect()


if __name__ == "__main__":
    raise SystemExit(main())
