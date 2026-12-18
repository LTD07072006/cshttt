"""Kịch bản C mở rộng (stress-test biên độ lớn): dịch ±40 khung (cắt/đệm biên và dịch vòng)
cùng nén thời gian mạnh (80%, 60%, 50%, 40%) trên mẫu 'yes' và kiểm chứng 50 mẫu (10 lớp).
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from circlematch.datasets import build_loader
from circlematch.preprocessing import MelFrontend, WaveformPreprocessor
from scenario_c import compress_features, find_default_audio, shift_features
from scenario_common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_WEIGHTS_ROOT,
    ScenarioError,
    choose_device,
    configure_terminal,
    load_checked_model,
    relative_l2,
    resolve_checkpoint,
    resolve_data_root,
)


def circular_roll_features(features: torch.Tensor, shift_frames: int) -> torch.Tensor:
    """Exact circular shift along the temporal axis (for theoretical comparison)."""
    return torch.roll(features, shifts=int(shift_frames), dims=-1)


def inspect_single_condition(model, features: torch.Tensor, labels: list[str], target_id: int, device: str):
    with torch.inference_mode():
        logits, details = model.forward_with_details(features.to(device))
    probs = logits.float().softmax(dim=-1)[0]
    pred_id = int(probs.argmax().item())
    weights = details["location_weights"][0, target_id]
    peaks = weights.argmax(dim=-1).cpu().tolist()
    ordering = [i + 1 for i in sorted(range(len(peaks)), key=lambda i: peaks[i])]
    # Exact 18 shift-invariant circular statistics (10 magnitudes + 8 cross moments)
    inv_circ = details["phase_features"][0, target_id, 5:23].cpu()
    return {
        "predicted": labels[pred_id],
        "correct": pred_id == target_id,
        "confidence": float(probs[pred_id].item()),
        "target_prob": float(probs[target_id].item()),
        "peak_positions": peaks,
        "peak_span": int(max(peaks) - min(peaks)),
        "ordering": ordering,
        "inv_circ": inv_circ,
    }


def evaluate_multi_audio(model, frontend, root: Path, labels: list[str], data_seed: int,
                         device: str, per_class: int = 5):
    loader = build_loader("gsc_v2", "validation", batch_size=1, workers=0, data_seed=data_seed, root=root)
    pre = WaveformPreprocessor(training=False)
    keyword_classes = [lbl for lbl in labels if lbl not in {"unknown", "silence"}]
    counts = {lbl: 0 for lbl in keyword_classes}
    feats_list = []
    targets_list = []

    for index, record in enumerate(loader.dataset.records):
        lbl = labels[record["label"]]
        if lbl in counts and counts[lbl] < per_class:
            wf, tgt = loader.dataset.load_origin(index)
            wf = pre(wf).unsqueeze(0).float()
            with torch.inference_mode():
                feat = frontend(wf.to(device)).cpu()
            feats_list.append(feat)
            targets_list.append(int(tgt))
            counts[lbl] += 1
            if all(v >= per_class for v in counts.values()):
                break

    base_feats = torch.cat(feats_list, dim=0)
    targets = torch.tensor(targets_list, dtype=torch.long)

    conds = [
        ("Gốc", lambda x: x),
        ("Dịch -20 khung", lambda x: shift_features(x, -20)),
        ("Dịch +20 khung", lambda x: shift_features(x, 20)),
        ("Dịch -40 khung", lambda x: shift_features(x, -40)),
        ("Dịch +40 khung", lambda x: shift_features(x, 40)),
        ("Dịch vòng -40 khung", lambda x: circular_roll_features(x, -40)),
        ("Dịch vòng +40 khung", lambda x: circular_roll_features(x, 40)),
        ("Nén còn 80%", lambda x: compress_features(x, 0.8)),
        ("Nén còn 60%", lambda x: compress_features(x, 0.6)),
        ("Nén còn 50%", lambda x: compress_features(x, 0.5)),
        ("Nén còn 40%", lambda x: compress_features(x, 0.4)),
    ]

    orig_orders = None
    orig_preds = None
    out_rows = []
    for name, fn in conds:
        transformed = fn(base_feats)
        with torch.inference_mode():
            logits, details = model.forward_with_details(transformed.to(device))
        probs = logits.float().softmax(dim=-1).cpu()
        preds = probs.argmax(dim=-1)
        confs = probs.amax(dim=-1)
        acc = 100.0 * (preds == targets).float().mean().item()
        mean_conf = float(confs.mean().item())

        # Peak order retention on true class
        weights = details["location_weights"].cpu()
        orders = []
        for idx_s in range(len(targets)):
            peaks = weights[idx_s, targets[idx_s]].argmax(dim=-1).tolist()
            orders.append(tuple(sorted(range(len(peaks)), key=lambda i: peaks[i])))

        if orig_orders is None:
            orig_orders = orders
            orig_preds = preds
            order_ret = 100.0
            pred_flip = 0.0
        else:
            order_ret = 100.0 * sum(a == b for a, b in zip(orders, orig_orders)) / len(orders)
            pred_flip = 100.0 * (preds != orig_preds).float().mean().item()

        out_rows.append({
            "condition": name,
            "samples": len(targets),
            "accuracy": round(acc, 2),
            "mean_confidence": round(mean_conf, 4),
            "pred_change_vs_orig_pct": round(pred_flip, 2),
            "order_retention_pct": round(order_ret, 2),
        })
    return out_rows


def main() -> int:
    configure_terminal()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--checkpoint", default="D32_01.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--data-seed", type=int, default=59185)
    parser.add_argument("--output", type=Path, default=Path("results/scenario_c_extreme.json"))
    args = parser.parse_args()

    try:
        args.device = choose_device(args.device)
        torch.set_num_threads(args.threads)
        root = resolve_data_root(args.data_root, "gsc_v2")
        waveform, source, labels = find_default_audio(root, args.data_seed)
        target_id = labels.index("yes")
        waveform = waveform.unsqueeze(0).float().contiguous()

        ckpt_path = resolve_checkpoint(args.checkpoint, args.weights_root, "gsc_v2")
        model, info = load_checked_model(ckpt_path, "gsc_v2", labels, args.device)
        frontend = MelFrontend().to(args.device).eval()

        with torch.inference_mode():
            orig_feat = frontend(waveform.to(args.device)).cpu()

        single_specs = [
            ("Gốc", orig_feat),
            ("Dịch -20 khung", shift_features(orig_feat, -20)),
            ("Dịch +20 khung", shift_features(orig_feat, 20)),
            ("Dịch -40 khung", shift_features(orig_feat, -40)),
            ("Dịch +40 khung", shift_features(orig_feat, 40)),
            ("Dịch vòng -40 khung", circular_roll_features(orig_feat, -40)),
            ("Dịch vòng +40 khung", circular_roll_features(orig_feat, 40)),
            ("Nén còn 80%", compress_features(orig_feat, 0.8)),
            ("Nén còn 60%", compress_features(orig_feat, 0.6)),
            ("Nén còn 50%", compress_features(orig_feat, 0.5)),
            ("Nén còn 40%", compress_features(orig_feat, 0.4)),
        ]

        print(f"KỊCH BẢN C MỞ RỘNG (Dịch ±40 khung & Nén mạnh) | {ckpt_path.name} ({info['parameters']:,} tham số)")
        print(f"Mẫu đơn 'yes': {Path(source).name}\n")

        base_inv = None
        base_order = None
        single_rows = []
        hdr = (
            f"{'Điều kiện':<22} | {'Dự đoán':<8} | {'Tin cậy':>7} | {'P(yes)':>7} | "
            f"{'Vị trí 5 đỉnh (P1..P5)':<24} | {'Trải':>4} | {'Thứ tự':<15} | {'L2 bất biến':>11}"
        )
        print(hdr)
        print("-" * len(hdr))
        for name, feat in single_specs:
            r = inspect_single_condition(model, feat, labels, target_id, args.device)
            if base_inv is None:
                base_inv = r["inv_circ"]
                base_order = r["ordering"]
            inv_l2 = float(relative_l2(r["inv_circ"], base_inv))
            peaks_str = str(r["peak_positions"])
            ord_str = str(r["ordering"])
            print(
                f"{name:<22} | {r['predicted']:<8} | {r['confidence']*100:6.2f}% | "
                f"{r['target_prob']*100:6.2f}% | {peaks_str:<24} | {r['peak_span']:>4} | "
                f"{ord_str:<15} | {inv_l2:11.4f}"
            )
            single_rows.append({
                "condition": name,
                "predicted": r["predicted"],
                "correct": r["correct"],
                "confidence": round(r["confidence"], 4),
                "target_prob": round(r["target_prob"], 4),
                "peak_positions": r["peak_positions"],
                "peak_span": r["peak_span"],
                "ordering": r["ordering"],
                "order_same_as_orig": r["ordering"] == base_order,
                "invariant_circular_rel_l2": round(inv_l2, 5),
            })

        print("\n=== KIỂM CHỨNG ĐỊNH LƯỢNG TRÊN 50 MẪU VALIDATION (10 TỪ KHÓA × 5 MẪU) ===")
        multi_rows = evaluate_multi_audio(model, frontend, root, labels, args.data_seed, args.device, per_class=5)
        mh = f"{'Điều kiện':<22} | {'Accuracy (%)':>12} | {'Độ tin cậy TB':>13} | {'Đổi dự đoán':>11} | {'Giữ thứ tự 5 đỉnh':>17}"
        print(mh)
        print("-" * len(mh))
        for row in multi_rows:
            print(
                f"{row['condition']:<22} | {row['accuracy']:11.2f}% | "
                f"{row['mean_confidence']:13.4f} | {row['pred_change_vs_orig_pct']:10.2f}% | "
                f"{row['order_retention_pct']:16.2f}%"
            )

        out_path = args.output
        if not out_path.is_absolute():
            out_path = Path(__file__).resolve().parent / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "checkpoint": ckpt_path.name,
                    "parameters": int(info["parameters"]),
                    "single_audio_source": source,
                    "single_audio": single_rows,
                    "multi_audio_50": multi_rows,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"\nĐã lưu kết quả tại: {out_path}")
        return 0
    except (ScenarioError, FileNotFoundError, OSError, ValueError, RuntimeError) as error:
        print(f"[LỖI] {type(error).__name__}: {error}")
        return 2
    finally:
        gc.collect()


if __name__ == "__main__":
    raise SystemExit(main())
