"""Kịch bản chẩn đoán mở rộng trên các mô hình CircleMatch gốc (trước khi cải tiến).

Thực hiện 3 thực nghiệm chẩn đoán trên toàn bộ 4.890 mẫu kiểm thử GSC v2 (data_seed=59185):
1. Phân tích lỗi từng lớp & Ma trận nhầm lẫn (Clean vs Nhiễu trắng 10 dB & 0 dB) trên Circle-D16 (D16_09.pt).
2. Mở rộng Kịch bản D sang 4 tạp âm môi trường thực tế tách riêng + Nhiễu hồng + Tổng hợp trên 5 hạt Circle-D16.
3. Đường cong đánh đổi FRR-FAR (DET curve) & Kiểm định độ hiệu chuẩn tự tin (ECE) cho Circle-D4/D8/D16/D32.

Xuất báo cáo JSON xác minh và 3 hình PNG chuẩn in ấn A4.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from circlematch.datasets import build_dataset
from circlematch.preprocessing import MelFrontend
from scenario_common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_WEIGHTS_ROOT,
    GSC_V2_FULL_D16,
    add_white_noise,
    configure_terminal,
    load_checked_model,
    metrics_from_confusion,
    resolve_checkpoint,
    resolve_data_root,
)

TASK = "gsc_v2"
DATA_SEED = 59185
BG_SEED0 = 61185
WHITE_SEEDS = {20: 59185, 10: 59186, 5: 59188, 0: 59187}
WIDTH_CHECKPOINTS = {
    "D4": [f"D4_{i:02d}.pt" for i in range(1, 6)],
    "D8": [f"D8_{i:02d}.pt" for i in range(1, 6)],
    "D16": list(GSC_V2_FULL_D16),  # D16_09..D16_13
    "D32": [f"D32_{i:02d}.pt" for i in range(1, 6)],
}
CHROME_CANDIDATES = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
)

NOISE_VI_LABELS = {
    "white_noise": "Nhiễu trắng (Gaussian)",
    "pink_noise.wav": "Nhiễu hồng (pink_noise.wav)",
    "doing_the_dishes.wav": "Rửa bát (doing_the_dishes)",
    "dude_miaowing.wav": "Tiếng mèo (dude_miaowing)",
    "exercise_bike.wav": "Xe đạp tập (exercise_bike)",
    "running_tap.wav": "Vòi nước (running_tap)",
    "realbg_combined": "Hỗn hợp 4 tạp âm thật",
}

NOISE_COLORS = {
    "white_noise": "#dc2626",
    "pink_noise.wav": "#db2777",
    "doing_the_dishes.wav": "#2563eb",
    "dude_miaowing.wav": "#7c3aed",
    "exercise_bike.wav": "#059669",
    "running_tap.wav": "#d97706",
    "realbg_combined": "#0f172a",
}


def load_gsc_bg_noises(root: Path) -> tuple[dict[str, torch.Tensor], list[str]]:
    bgdir = root / "_background_noise_"
    exclude = {"white_noise.wav", "pink_noise.wav"}
    real_names = sorted(p.name for p in bgdir.glob("*.wav") if p.name not in exclude)
    out: dict[str, torch.Tensor] = {}
    for name in real_names + ["pink_noise.wav"]:
        data, sr = sf.read(str(bgdir / name), dtype="float32", always_2d=True)
        assert sr == 16000, f"Unexpected sample rate {sr} for {name}"
        out[name] = torch.from_numpy(data.mean(axis=1))
    return out, real_names


def mix_bg_segments(
    waveforms: torch.Tensor,
    noises: dict[str, torch.Tensor],
    names: list[str],
    snr_db: float,
    seed0: int = BG_SEED0,
) -> torch.Tensor:
    segs = []
    for i in range(len(waveforms)):
        g = torch.Generator().manual_seed(seed0 + i)
        if len(names) == 1:
            fname = names[0]
        else:
            fname = names[int(torch.randint(len(names), (1,), generator=g))]
        off = int(torch.randint(0, len(noises[fname]) - 16000 + 1, (1,), generator=g))
        segs.append(noises[fname][off:off + 16000])
    n = torch.stack(segs).unsqueeze(1)
    sp = waveforms.float().square().mean(dim=-1, keepdim=True).clamp_min(1e-12)
    npow = n.float().square().mean(dim=-1, keepdim=True).clamp_min(1e-12)
    return waveforms + (n * (sp / (10.0 ** (snr_db / 10.0)) / npow).sqrt()).to(waveforms.dtype)


@torch.no_grad()
def precompute_mels(frontend: MelFrontend, wavs: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    outs = []
    for s in range(0, len(wavs), batch_size):
        outs.append(frontend(wavs[s:s + batch_size]))
    return torch.cat(outs, dim=0)


@torch.no_grad()
def run_logits(model: torch.nn.Module, mels: torch.Tensor, batch_size: int = 512) -> torch.Tensor:
    outs = []
    for s in range(0, len(mels), batch_size):
        outs.append(model(mels[s:s + batch_size]).float())
    return torch.cat(outs, dim=0)


def eval_summary_from_logits(logits: torch.Tensor, targets: torch.Tensor, num_classes: int = 12) -> tuple[dict[str, Any], torch.Tensor]:
    preds = logits.argmax(dim=-1)
    indices = targets * num_classes + preds
    conf = torch.bincount(indices, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    loss_sum = float(F.cross_entropy(logits, targets, reduction="sum").item())
    m = metrics_from_confusion(conf, loss_sum)
    probs = F.softmax(logits, dim=-1)
    max_probs = probs.amax(dim=-1)
    return {
        "accuracy": round(m["accuracy"], 2),
        "macro_f1": round(m["macro_f1"], 2),
        "macro_recall": round(m["macro_recall"], 2),
        "far": round(float(m["false_alarm_rate"]), 2),
        "mean_confidence": round(float(max_probs.mean().item()), 3),
    }, conf


def compute_exp1_confusion(
    d16_09_model: torch.nn.Module,
    labels: list[str],
    targets: torch.Tensor,
    mels_map: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """Experiment 1: Per-class recall/F1 & 12x12 Confusion Matrix on Clean, 10 dB, 0 dB."""
    results: dict[str, Any] = {}
    num_classes = len(labels)
    total_n = int(targets.numel())

    for cond in ("clean", "white_10db", "white_0db"):
        logits = run_logits(d16_09_model, mels_map[cond])
        summary, conf = eval_summary_from_logits(logits, targets, num_classes)
        mat = conf.double()
        row_sums = mat.sum(dim=1).clamp_min(1)
        col_sums = mat.sum(dim=0).clamp_min(1)
        diag = mat.diag()
        row_norm = (mat / row_sums[:, None] * 100.0).tolist()

        per_class = []
        for k, name in enumerate(labels):
            tp = float(diag[k].item())
            support = int(conf[k].sum().item())
            pred_cnt = int(conf[:, k].sum().item())
            rec = 100.0 * tp / max(1, support)
            prec = 100.0 * tp / max(1, pred_cnt)
            f1 = 2.0 * prec * rec / max(1e-8, prec + rec)
            per_class.append({
                "index": k,
                "label": name,
                "support": support,
                "predicted_count": pred_cnt,
                "recall": round(rec, 2),
                "precision": round(prec, 2),
                "f1": round(f1, 2),
            })

        # Off-diagonal top confusion pairs
        pairs = []
        for r in range(num_classes):
            rs = int(conf[r].sum().item())
            for c in range(num_classes):
                if r == c:
                    continue
                cnt = int(conf[r, c].item())
                if cnt > 0:
                    pairs.append({
                        "true_label": labels[r],
                        "pred_label": labels[c],
                        "count": cnt,
                        "pct_of_true_class": round(100.0 * cnt / max(1, rs), 2),
                    })
        pairs.sort(key=lambda x: x["count"], reverse=True)

        # Collapse rate into class 0 (unknown) and class 1 (silence), especially from true keywords (y >= 2)
        pred_counts = conf.sum(dim=0)
        kw_mask = targets >= 2
        kw_total = int(kw_mask.sum().item())
        kw_preds = logits.argmax(dim=-1)[kw_mask]
        kw_to_unknown = int((kw_preds == 0).sum().item())
        kw_to_silence = int((kw_preds == 1).sum().item())

        results[cond] = {
            "summary": summary,
            "counts_matrix": conf.tolist(),
            "row_norm_pct_matrix": [[round(v, 1) for v in row] for row in row_norm],
            "per_class": per_class,
            "top_confusions": pairs[:12],
            "collapse_stats": {
                "all_pred_unknown_pct": round(100.0 * int(pred_counts[0].item()) / total_n, 2),
                "all_pred_silence_pct": round(100.0 * int(pred_counts[1].item()) / total_n, 2),
                "true_kw_total": kw_total,
                "true_kw_to_unknown_count": kw_to_unknown,
                "true_kw_to_unknown_pct": round(100.0 * kw_to_unknown / max(1, kw_total), 2),
                "true_kw_to_silence_count": kw_to_silence,
                "true_kw_to_silence_pct": round(100.0 * kw_to_silence / max(1, kw_total), 2),
                "true_kw_to_nonkw_pct": round(100.0 * (kw_to_unknown + kw_to_silence) / max(1, kw_total), 2),
            },
        }
    return results


def compute_exp2_noise_breakdown(
    d16_models: list[tuple[str, torch.nn.Module]],
    targets: torch.Tensor,
    noise_mels: dict[str, dict[int, torch.Tensor]],
    clean_mel: torch.Tensor,
) -> dict[str, Any]:
    """Experiment 2: 5-seed Circle-D16 + D16_09 across 7 noise conditions x {20, 10, 5, 0} dB."""
    clean_runs = []
    for name, model in d16_models:
        logits = run_logits(model, clean_mel)
        s, _ = eval_summary_from_logits(logits, targets)
        s["checkpoint"] = name
        clean_runs.append(s)

    clean_accs = [r["accuracy"] for r in clean_runs]
    clean_f1s = [r["macro_f1"] for r in clean_runs]
    clean_fars = [r["far"] for r in clean_runs]

    out: dict[str, Any] = {
        "clean_d16_5seed": {
            "accuracy_mean": round(statistics.mean(clean_accs), 2),
            "accuracy_std": round(statistics.stdev(clean_accs), 2),
            "macro_f1_mean": round(statistics.mean(clean_f1s), 2),
            "far_mean": round(statistics.mean(clean_fars), 2),
            "d16_09": clean_runs[0],
        },
        "noise_types": {},
    }

    for ntype, snr_dict in noise_mels.items():
        out["noise_types"][ntype] = {"label_vi": NOISE_VI_LABELS[ntype], "snrs": {}}
        for snr in (20, 10, 5, 0):
            mel = snr_dict[snr]
            runs = []
            for name, model in d16_models:
                logits = run_logits(model, mel)
                s, _ = eval_summary_from_logits(logits, targets)
                s["checkpoint"] = name
                runs.append(s)
            accs = [r["accuracy"] for r in runs]
            f1s = [r["macro_f1"] for r in runs]
            recs = [r["macro_recall"] for r in runs]
            fars = [r["far"] for r in runs]
            out["noise_types"][ntype]["snrs"][str(snr)] = {
                "accuracy_mean": round(statistics.mean(accs), 2),
                "accuracy_std": round(statistics.stdev(accs), 2),
                "macro_f1_mean": round(statistics.mean(f1s), 2),
                "macro_recall_mean": round(statistics.mean(recs), 2),
                "far_mean": round(statistics.mean(fars), 2),
                "d16_09": runs[0],
            }
    return out


def compute_det_and_calibration(
    probs: torch.Tensor,
    targets: torch.Tensor,
) -> dict[str, Any]:
    """Compute KWS FRR-vs-FAR DET curve, EER, FRR@FAR milestones, and calibration (ECE)."""
    kw_probs = probs[:, 2:]  # [N, 10]
    s_kw, rel_kw = kw_probs.max(dim=-1)
    pred_kw = rel_kw + 2

    is_non_kw = targets < 2
    is_kw = ~is_non_kw
    n_non_kw = int(is_non_kw.sum().item())
    n_kw = int(is_kw.sum().item())

    s_non_kw = s_kw[is_non_kw]
    s_kw_true = s_kw[is_kw]
    kw_class_match = (pred_kw[is_kw] == targets[is_kw])

    # Dense thresholds: uniform grid + high-resolution upper tail near 1.0
    t_lin = torch.linspace(0.01, 0.99, 197)
    t_tail = torch.tensor([0.992, 0.994, 0.996, 0.998, 0.999])
    quant_pts = torch.quantile(s_non_kw.float(), torch.linspace(0.5, 0.998, 120))
    thresholds = torch.unique(torch.cat((t_lin, t_tail, quant_pts))).sort().values

    curve_points = []
    for tau in thresholds.tolist():
        far = 100.0 * float((s_non_kw >= tau).sum().item()) / max(1, n_non_kw)
        accept_correct = (s_kw_true >= tau) & kw_class_match
        frr = 100.0 * (1.0 - float(accept_correct.sum().item()) / max(1, n_kw))
        curve_points.append({"tau": round(tau, 4), "far": round(far, 3), "frr": round(frr, 3)})

    # Sort by FAR ascending for clean plotting and milestone lookup
    curve_points.sort(key=lambda p: (p["far"], -p["tau"]))

    # EER: closest |FRR - FAR|
    eer_pt = min(curve_points, key=lambda p: abs(p["frr"] - p["far"]))
    eer = 0.5 * (eer_pt["far"] + eer_pt["frr"])

    def frr_at_max_far(max_far: float) -> dict[str, float]:
        eligible = [p for p in curve_points if p["far"] <= max_far]
        if not eligible:
            return {"tau": 1.0, "far": curve_points[0]["far"], "frr": curve_points[0]["frr"]}
        best = min(eligible, key=lambda p: p["frr"])
        return best

    # Confidence & Calibration (ECE, 15 bins)
    max_p, preds_all = probs.max(dim=-1)
    correct = (preds_all == targets).float()
    conf_correct = float(max_p[correct == 1].mean().item())
    conf_wrong = float(max_p[correct == 0].mean().item()) if int((correct == 0).sum().item()) > 0 else 0.0
    bins = torch.linspace(0.0, 1.0, 16)
    ece = 0.0
    n_total = float(targets.numel())
    for i in range(15):
        lo, hi = bins[i].item(), bins[i + 1].item()
        mask = (max_p > lo) & (max_p <= hi) if i > 0 else (max_p >= lo) & (max_p <= hi)
        cnt = int(mask.sum().item())
        if cnt > 0:
            acc_b = float(correct[mask].mean().item())
            conf_b = float(max_p[mask].mean().item())
            ece += (cnt / n_total) * abs(acc_b - conf_b)

    # Strict argmax KWS FAR & Accuracy
    argmax_acc = 100.0 * float(correct.mean().item())
    argmax_far = 100.0 * float((preds_all[is_non_kw] >= 2).sum().item()) / max(1, n_non_kw)

    # Downsample curve nicely for JSON/SVG (keep ~75 well-spaced points)
    step = max(1, len(curve_points) // 75)
    sampled_curve = curve_points[::step]
    if curve_points[-1] != sampled_curve[-1]:
        sampled_curve.append(curve_points[-1])

    return {
        "argmax_accuracy": round(argmax_acc, 2),
        "argmax_far": round(argmax_far, 2),
        "eer": round(eer, 2),
        "eer_tau": eer_pt["tau"],
        "frr_at_far_1pct": frr_at_max_far(1.0),
        "frr_at_far_2pct": frr_at_max_far(2.0),
        "frr_at_far_5pct": frr_at_max_far(5.0),
        "mean_conf_correct": round(conf_correct, 3),
        "mean_conf_wrong": round(conf_wrong, 3),
        "ece_pct": round(100.0 * ece, 2),
        "error_rate_pct": round(100.0 * (1.0 - float(correct.mean().item())), 2),
        "curve": sampled_curve,
    }


def compute_exp3_det(
    root: Path,
    labels: list[str],
    targets: torch.Tensor,
    clean_mel: torch.Tensor,
    noise10_mel: torch.Tensor,
) -> dict[str, Any]:
    """Experiment 3: DET FRR-FAR curves & calibration for Circle-D4, D8, D16, D32 (5 seeds each)."""
    widths_out: dict[str, Any] = {}
    for width, ckpts in WIDTH_CHECKPOINTS.items():
        probs_clean_all = []
        probs_n10_all = []
        tgts_all = []
        params_cnt = 0
        for ck_name in ckpts:
            ck_path = resolve_checkpoint(ck_name, DEFAULT_WEIGHTS_ROOT, TASK)
            model, _ = load_checked_model(ck_path, TASK, labels, "cpu")
            params_cnt = sum(p.numel() for p in model.parameters())
            probs_clean_all.append(F.softmax(run_logits(model, clean_mel), dim=-1))
            probs_n10_all.append(F.softmax(run_logits(model, noise10_mel), dim=-1))
            tgts_all.append(targets)
            del model
        pc = torch.cat(probs_clean_all, dim=0)
        pn = torch.cat(probs_n10_all, dim=0)
        tt = torch.cat(tgts_all, dim=0)
        widths_out[width] = {
            "parameters": params_cnt,
            "clean": compute_det_and_calibration(pc, tt),
            "white_10db": compute_det_and_calibration(pn, tt),
        }
    return widths_out


def find_browser() -> Path:
    for p in CHROME_CANDIDATES:
        if p.is_file():
            return p
    raise FileNotFoundError("Không tìm thấy Chrome hoặc Edge để xuất ảnh PNG.")


def render_png(html_path: Path, png_path: Path, width: int, height: int) -> None:
    browser = find_browser()
    tmp_dir = Path(tempfile.mkdtemp(prefix="cm_diag_"))
    try:
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            f"--window-size={width},{height}",
            f"--user-data-dir={tmp_dir}",
            f"--screenshot={png_path}",
            html_path.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode != 0 or not png_path.is_file():
            raise RuntimeError(f"Chrome screenshot thất bại: rc={res.returncode}\n{res.stderr}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def build_exp1_html(exp1: dict[str, Any], labels: list[str]) -> str:
    """Render side-by-side 12x12 confusion matrices (Clean vs White 0 dB) + Per-class Recall + Top pairs."""
    def cm_table(cond_key: str, title: str, cmap_rgb: tuple[int, int, int]) -> str:
        mat = exp1[cond_key]["row_norm_pct_matrix"]
        cnts = exp1[cond_key]["counts_matrix"]
        acc = exp1[cond_key]["summary"]["accuracy"]
        f1 = exp1[cond_key]["summary"]["macro_f1"]
        rows_html = []
        hdr_cells = "".join(f'<th>{lb[:4] if len(lb) > 5 else lb}</th>' for lb in labels)
        for r_idx, r_name in enumerate(labels):
            cells = []
            for c_idx, val in enumerate(mat[r_idx]):
                alpha = min(1.0, max(0.0, val / 100.0))
                if r_idx == c_idx:
                    bg = f"rgba({cmap_rgb[0]}, {cmap_rgb[1]}, {cmap_rgb[2]}, {0.12 + 0.78 * alpha:.2f})"
                    fg = "#ffffff" if alpha > 0.55 else "#0f172a"
                    fw = "700"
                else:
                    red_a = min(0.82, val / 45.0) if val >= 1.5 else 0.0
                    bg = f"rgba(220, 38, 38, {red_a:.2f})" if red_a > 0 else "#ffffff"
                    fg = "#ffffff" if red_a > 0.5 else ("#991b1b" if val >= 5.0 else "#94a3b8")
                    fw = "700" if val >= 5.0 else "400"
                txt = f"{val:.0f}" if val >= 1.0 or r_idx == c_idx else "·"
                cells.append(f'<td style="background:{bg};color:{fg};font-weight:{fw};" title="{r_name}->{labels[c_idx]}: {cnts[r_idx][c_idx]}">{txt}</td>')
            rows_html.append(f'<tr><td class="rlbl">{r_name}</td>{"".join(cells)}</tr>')
        return f"""
        <div class="cm-card">
          <div class="cm-title">{title} — Acc: <strong>{acc:.2f}%</strong> | Macro-F1: <strong>{f1:.2f}%</strong></div>
          <table class="cm">
            <thead><tr><th>Thật \\ Dự đoán</th>{hdr_cells}</tr></thead>
            <tbody>{"".join(rows_html)}</tbody>
          </table>
        </div>"""

    # SVG grouped horizontal or vertical bars for per-class Recall (Clean, 10dB, 0dB)
    pc_c = exp1["clean"]["per_class"]
    pc_10 = exp1["white_10db"]["per_class"]
    pc_0 = exp1["white_0db"]["per_class"]
    svg_w, svg_h = 650.0, 200.0
    pl, pr, pt, pb = 38.0, 12.0, 18.0, 26.0
    pw, ph = svg_w - pl - pr, svg_h - pt - pb
    grid = []
    for v in (0, 25, 50, 75, 100):
        yy = pt + ph * (1.0 - v / 100.0)
        grid.append(
            f'<line x1="{pl}" y1="{yy:.1f}" x2="{pl + pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{pl - 5}" y="{yy + 3:.1f}" text-anchor="end" font-size="9.5" fill="#475569">{v}%</text>'
        )
    grp_w = pw / len(labels)
    bw = grp_w * 0.24
    bars = []
    for i, lb in enumerate(labels):
        gx = pl + i * grp_w + grp_w * 0.14
        for j, (val, col) in enumerate((
            (pc_c[i]["recall"], "#1d4ed8"),
            (pc_10[i]["recall"], "#d97706"),
            (pc_0[i]["recall"], "#dc2626"),
        )):
            bx = gx + j * (bw + 1.5)
            bh = ph * (val / 100.0)
            by = pt + ph - bh
            bars.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="1.5" fill="{col}"/>')
        bars.append(f'<text x="{pl + (i + 0.5)*grp_w:.1f}" y="{pt + ph + 14}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#1e293b">{lb}</text>')

    col_c = exp1["clean"]["collapse_stats"]
    col_10 = exp1["white_10db"]["collapse_stats"]
    col_0 = exp1["white_0db"]["collapse_stats"]
    top_c = ", ".join(f'{p["true_label"]}→{p["pred_label"]} ({p["count"]})' for p in exp1["clean"]["top_confusions"][:5])
    top_0 = ", ".join(f'{p["true_label"]}→{p["pred_label"]} ({p["count"]})' for p in exp1["white_0db"]["top_confusions"][:5])

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: "Segoe UI", Arial, sans-serif; width: 1200px; background: #fff; color: #0f172a; padding: 16px 18px; }}
  .hdr {{ background: #eff6ff; border-left: 5px solid #1d4ed8; border-radius: 8px; padding: 10px 14px; margin-bottom: 12px; }}
  .hdr h1 {{ font-size: 16.5px; margin-bottom: 3px; }}
  .hdr p {{ font-size: 12px; color: #334155; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }}
  .cm-card {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px; }}
  .cm-title {{ font-size: 12.5px; font-weight: 600; margin-bottom: 6px; color: #1e293b; }}
  table.cm {{ width: 100%; border-collapse: collapse; table-layout: fixed; font-size: 9.5px; }}
  table.cm th, table.cm td {{ border: 1px solid #e2e8f0; text-align: center; height: 22px; }}
  table.cm th {{ background: #f1f5f9; font-size: 8.8px; color: #334155; }}
  table.cm th:first-child {{ width: 64px; }}
  table.cm td.rlbl {{ text-align: left; padding-left: 5px; font-weight: 700; background: #f8fafc; font-size: 9.5px; }}
  .bot {{ display: grid; grid-template-columns: 675px 1fr; gap: 12px; }}
  .panel {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px 12px; }}
  .ptitle {{ font-size: 12.5px; font-weight: 700; color: #1e293b; margin-bottom: 6px; }}
  .leg {{ display: flex; gap: 14px; font-size: 10.5px; margin-bottom: 2px; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }}
  .fact {{ font-size: 11px; line-height: 1.48; color: #1e293b; }}
  .fact li {{ margin-left: 15px; margin-bottom: 5px; }}
  .box-warn {{ margin-top: 6px; background: #fef2f2; border: 1px solid #fecaca; border-radius: 6px; padding: 7px 9px; font-size: 11px; line-height: 1.42; color: #7f1d1d; }}
</style>
</head>
<body>
  <div class="hdr">
    <h1>Thực nghiệm bổ sung 1: Phân tích lỗi từng lớp &amp; Ma trận nhầm lẫn của Circle-D16 gốc (D16_09.pt)</h1>
    <p>Tập kiểm thử chính thức GSC v2 (4.890 mẫu, 12 lớp) — Giá trị trong ô là tỷ lệ % chuẩn hóa theo hàng (nhãn thật).</p>
  </div>
  <div class="grid-2">
    {cm_table("clean", "(a) Trạng thái Sạch (Clean)", (29, 78, 216))}
    {cm_table("white_0db", "(b) Nhiễu trắng SNR 0 dB", (180, 83, 9))}
  </div>
  <div class="bot">
    <div class="panel">
      <div class="ptitle">(c) Độ phủ (Recall %) theo từng lớp khi cường độ nhiễu tăng</div>
      <div class="leg">
        <span><i class="dot" style="background:#1d4ed8"></i>Sạch (95,24%)</span>
        <span><i class="dot" style="background:#d97706"></i>Nhiễu trắng 10 dB (75,24%)</span>
        <span><i class="dot" style="background:#dc2626"></i>Nhiễu trắng 0 dB (48,02%)</span>
      </div>
      <svg width="100%" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}">
        {"".join(grid)}
        {"".join(bars)}
      </svg>
    </div>
    <div class="panel">
      <div class="ptitle">(d) Cơ chế sụp đổ &amp; Cặp nhầm lẫn nổi bật</div>
      <ul class="fact">
        <li><strong>Sạch (5 lỗi đầu):</strong> {top_c}.</li>
        <li><strong>Nhiễu 0 dB (5 lỗi đầu):</strong> {top_0}.</li>
        <li><strong>Hiện tượng lệch lớp:</strong> Tỉ lệ mô hình dự đoán về hai lớp không phải từ khóa (<code>unknown</code> + <code>silence</code>) tăng vọt từ <strong>{col_c["all_pred_unknown_pct"]+col_c["all_pred_silence_pct"]:.1f}%</strong> (sạch) lên <strong>{col_10["all_pred_unknown_pct"]+col_10["all_pred_silence_pct"]:.1f}%</strong> (10 dB) và <strong>{col_0["all_pred_unknown_pct"]+col_0["all_pred_silence_pct"]:.1f}%</strong> (0 dB).</li>
      </ul>
      <div class="box-warn">
        <strong>Kết luận chẩn đoán:</strong> Ở 0 dB, tới <strong>{col_0["true_kw_to_unknown_pct"]:.1f}%</strong> mẫu từ khóa thật bị nuốt vào lớp <code>unknown</code> (thêm {col_0["true_kw_to_silence_pct"]:.1f}% vào <code>silence</code>), đẩy tổng <strong>{col_0["true_kw_to_nonkw_pct"]:.1f}%</strong> từ khóa thật bị bỏ sót về lớp nền — lý do <code>Macro-F1</code> sụp sâu xuống <strong>{exp1["white_0db"]["summary"]["macro_f1"]:.2f}%</strong>.
      </div>
    </div>
  </div>
</body>
</html>"""


def build_exp2_html(exp2: dict[str, Any]) -> str:
    """Render Accuracy vs SNR curves across 7 noise types + comparison table at 10 dB and 0 dB."""
    c_acc = exp2["clean_d16_5seed"]["accuracy_mean"]
    ntypes = exp2["noise_types"]
    snrs_x = [20, 10, 5, 0]
    x_labels = ["Sạch", "20 dB", "10 dB", "5 dB", "0 dB"]

    svg_w, svg_h = 640.0, 395.0
    pl, pr, pt, pb = 46.0, 14.0, 18.0, 32.0
    pw, ph = svg_w - pl - pr, svg_h - pt - pb
    y_min, y_max = 30.0, 100.0

    grid = []
    for yv in (30, 40, 50, 60, 70, 80, 90, 100):
        yy = pt + ph * (1.0 - (yv - y_min) / (y_max - y_min))
        grid.append(
            f'<line x1="{pl}" y1="{yy:.1f}" x2="{pl + pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{pl - 6}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10" fill="#475569">{yv}%</text>'
        )
    for xi, xl in enumerate(x_labels):
        xx = pl + xi * (pw / 4.0)
        grid.append(
            f'<line x1="{xx:.1f}" y1="{pt}" x2="{xx:.1f}" y2="{pt + ph}" stroke="#f1f5f9" stroke-width="1"/>'
            f'<text x="{xx:.1f}" y="{pt + ph + 16}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#334155">{xl}</text>'
        )

    order = [
        "pink_noise.wav",
        "dude_miaowing.wav",
        "running_tap.wav",
        "realbg_combined",
        "doing_the_dishes.wav",
        "exercise_bike.wav",
        "white_noise",
    ]
    lines_svg = []
    rows_tbl = []
    for key in order:
        info = ntypes[key]
        col = NOISE_COLORS[key]
        vals = [c_acc] + [info["snrs"][str(s)]["accuracy_mean"] for s in snrs_x]
        pts = []
        dots = []
        for xi, val in enumerate(vals):
            xx = pl + xi * (pw / 4.0)
            yy = pt + ph * (1.0 - (val - y_min) / (y_max - y_min))
            pts.append(f"{xx:.1f},{yy:.1f}")
            dots.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.6" fill="{col}" stroke="#fff" stroke-width="1.2"/>')
        dash = ' stroke-dasharray="5,3"' if key == "realbg_combined" else ""
        sw = 2.8 if key in ("white_noise", "pink_noise.wav", "realbg_combined") else 2.0
        lines_svg.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="{sw}"{dash}/>')
        lines_svg.extend(dots)

        s10 = info["snrs"]["10"]
        s0 = info["snrs"]["0"]
        rows_tbl.append(
            f'<tr>'
            f'<td><span class="sw" style="background:{col}"></span>{info["label_vi"]}</td>'
            f'<td>{info["snrs"]["20"]["accuracy_mean"]:.2f}%</td>'
            f'<td><strong>{s10["accuracy_mean"]:.2f}%</strong> <span class="std">±{s10["accuracy_std"]:.2f}</span></td>'
            f'<td>{s10["far_mean"]:.2f}%</td>'
            f'<td><strong>{s0["accuracy_mean"]:.2f}%</strong> <span class="std">±{s0["accuracy_std"]:.2f}</span></td>'
            f'<td>{s0["macro_f1_mean"]:.2f}%</td>'
            f'</tr>'
        )

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: "Segoe UI", Arial, sans-serif; width: 1200px; background: #fff; color: #0f172a; padding: 16px 18px; }}
  .hdr {{ background: #eff6ff; border-left: 5px solid #1d4ed8; border-radius: 8px; padding: 10px 14px; margin-bottom: 12px; }}
  .hdr h1 {{ font-size: 16.5px; margin-bottom: 3px; }}
  .hdr p {{ font-size: 12px; color: #334155; }}
  .main {{ display: grid; grid-template-columns: 660px 1fr; gap: 14px; align-items: start; }}
  .card {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px 12px; }}
  .ctitle {{ font-size: 13px; font-weight: 700; color: #1e293b; margin-bottom: 6px; }}
  table.tb {{ width: 100%; border-collapse: collapse; font-size: 10.8px; }}
  table.tb th, table.tb td {{ padding: 6px 5px; border-bottom: 1px solid #e2e8f0; text-align: right; }}
  table.tb th:first-child, table.tb td:first-child {{ text-align: left; }}
  table.tb th {{ background: #f1f5f9; color: #1e293b; font-weight: 700; }}
  .sw {{ display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }}
  .std {{ font-size: 9.5px; color: #64748b; }}
  .note {{ margin-top: 10px; background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 8px 10px; font-size: 11px; line-height: 1.45; color: #1e293b; }}
</style>
</head>
<body>
  <div class="hdr">
    <h1>Thực nghiệm bổ sung 2: Chẩn đoán độ bền Circle-D16 gốc trên từng môi trường nhiễu thực tế &amp; nhiễu hồng</h1>
    <p>Trung bình ± độ lệch chuẩn trên 5 hạt công khai Circle-D16 (<code>D16_09..D16_13</code>, 4.890 mẫu test GSC v2, clean = {c_acc:.2f}%).</p>
  </div>
  <div class="main">
    <div class="card">
      <div class="ctitle">(a) Độ chính xác trung bình theo mức SNR (Sạch → 20 → 10 → 5 → 0 dB)</div>
      <svg width="100%" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}">
        {"".join(grid)}
        <text x="{pl + pw/2:.1f}" y="{svg_h - 3}" text-anchor="middle" font-size="10.5" fill="#334155">Mức tỷ số tín hiệu trên nhiễu (SNR)</text>
        {"".join(lines_svg)}
      </svg>
    </div>
    <div class="card">
      <div class="ctitle">(b) Chi tiết từng loại tạp âm (5-seed mean Circle-D16)</div>
      <table class="tb">
        <thead>
          <tr>
            <th>Loại nhiễu</th>
            <th>20 dB</th>
            <th>10 dB (±đlc)</th>
            <th>FAR 10dB</th>
            <th>0 dB (±đlc)</th>
            <th>F1 0dB</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_tbl)}
        </tbody>
      </table>
      <div class="note">
        <strong>Nhận xét chẩn đoán trước cải tiến (trên trung bình 5 hạt Circle-D16):</strong>
        <br/>• <strong>Vòi nước (<code>running_tap</code>) gây suy giảm mạnh ở 10 dB:</strong> Đạt <strong>{ntypes["running_tap.wav"]["snrs"]["10"]["accuracy_mean"]:.2f}%</strong> (thấp hơn cả nhiễu trắng <strong>{ntypes["white_noise"]["snrs"]["10"]["accuracy_mean"]:.2f}%</strong>) và giảm còn <strong>{ntypes["running_tap.wav"]["snrs"]["0"]["accuracy_mean"]:.2f}%</strong> ở 0 dB.
        <br/>• <strong>Xe đạp tập (<code>exercise_bike</code>) giảm sâu nhất trong 4 tạp âm thật ở 0 dB:</strong> Đạt <strong>{ntypes["exercise_bike.wav"]["snrs"]["0"]["accuracy_mean"]:.2f}% ± {ntypes["exercise_bike.wav"]["snrs"]["0"]["accuracy_std"]:.2f}%</strong> (Macro-F1 <strong>{ntypes["exercise_bike.wav"]["snrs"]["0"]["macro_f1_mean"]:.2f}%</strong>) do nhiễu cơ khí liên tục dải trung–thấp làm méo kéo dài phổ log-Mel.
        <br/>• <strong>Rửa bát, tiếng mèo &amp; nhiễu hồng:</strong> Ít gắt hơn ở 10 dB (<strong>{ntypes["doing_the_dishes.wav"]["snrs"]["10"]["accuracy_mean"]:.2f}%</strong>, <strong>{ntypes["dude_miaowing.wav"]["snrs"]["10"]["accuracy_mean"]:.2f}%</strong>, <strong>{ntypes["pink_noise.wav"]["snrs"]["10"]["accuracy_mean"]:.2f}%</strong>), nhưng tại 0 dB vẫn mất <strong>29–44 đpt</strong> so với nền sạch ({c_acc:.2f}%).
      </div>
    </div>
  </div>
</body>
</html>"""


def build_exp3_html(exp3: dict[str, Any]) -> str:
    """Render DET curves (FRR vs FAR) for D4, D8, D16, D32 + Calibration & EER table."""
    w_colors = {"D4": "#7c3aed", "D8": "#0284c7", "D16": "#d97706", "D32": "#16a34a"}
    svg_w, svg_h = 620.0, 320.0
    pl, pr, pt, pb = 48.0, 14.0, 16.0, 34.0
    pw, ph = svg_w - pl - pr, svg_h - pt - pb
    max_far, max_frr = 25.0, 70.0

    grid = []
    for yv in (0, 10, 20, 30, 40, 50, 60, 70):
        yy = pt + ph * (1.0 - yv / max_frr)
        grid.append(
            f'<line x1="{pl}" y1="{yy:.1f}" x2="{pl + pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{pl - 6}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10" fill="#475569">{yv}%</text>'
        )
    for xv in (0, 5, 10, 15, 20, 25):
        xx = pl + pw * (xv / max_far)
        grid.append(
            f'<line x1="{xx:.1f}" y1="{pt}" x2="{xx:.1f}" y2="{pt + ph}" stroke="#f1f5f9" stroke-width="1"/>'
            f'<text x="{xx:.1f}" y="{pt + ph + 15}" text-anchor="middle" font-size="10" fill="#475569">{xv}%</text>'
        )
    # Reference vertical lines at FAR = 1% and 5%
    for ref_x, lbl in ((1.0, "FAR=1%"), (5.0, "FAR=5%")):
        xx = pl + pw * (ref_x / max_far)
        grid.append(
            f'<line x1="{xx:.1f}" y1="{pt}" x2="{xx:.1f}" y2="{pt + ph}" stroke="#64748b" stroke-dasharray="3,3" stroke-width="1.1"/>'
            f'<text x="{xx + 3:.1f}" y="{pt + ph - 6}" font-size="9" font-weight="600" fill="#475569">{lbl}</text>'
        )

    curves = []
    rows_tbl = []
    for w in ("D4", "D8", "D16", "D32"):
        col = w_colors[w]
        info = exp3[w]
        for cond, dash in (("clean", ""), ("white_10db", ' stroke-dasharray="5,3"')):
            pts = []
            for p in info[cond]["curve"]:
                if p["far"] <= max_far + 0.5:
                    fx = min(p["far"], max_far)
                    fy = min(p["frr"], max_frr)
                    xx = pl + pw * (fx / max_far)
                    yy = pt + ph * (1.0 - fy / max_frr)
                    pts.append(f"{xx:.1f},{yy:.1f}")
            if pts:
                curves.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="2.1"{dash}/>')

        c_d = info["clean"]
        n_d = info["white_10db"]
        rows_tbl.append(
            f'<tr>'
            f'<td><strong style="color:{col}">{w}</strong> ({info["parameters"]:,})</td>'
            f'<td>{c_d["eer"]:.2f}%</td>'
            f'<td>{c_d["frr_at_far_1pct"]["frr"]:.2f}%</td>'
            f'<td>{c_d["frr_at_far_5pct"]["frr"]:.2f}%</td>'
            f'<td>{c_d["mean_conf_wrong"]*100:.1f}%</td>'
            f'<td>{c_d["ece_pct"]:.2f}%</td>'
            f'<td><strong>{n_d["eer"]:.2f}%</strong></td>'
            f'<td>{n_d["frr_at_far_5pct"]["frr"]:.2f}%</td>'
            f'</tr>'
        )

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: "Segoe UI", Arial, sans-serif; width: 1200px; background: #fff; color: #0f172a; padding: 16px 18px; }}
  .hdr {{ background: #eff6ff; border-left: 5px solid #1d4ed8; border-radius: 8px; padding: 10px 14px; margin-bottom: 12px; }}
  .hdr h1 {{ font-size: 16.5px; margin-bottom: 3px; }}
  .hdr p {{ font-size: 12px; color: #334155; }}
  .main {{ display: grid; grid-template-columns: 640px 1fr; gap: 14px; align-items: start; }}
  .card {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px 12px; }}
  .ctitle {{ font-size: 13px; font-weight: 700; color: #1e293b; margin-bottom: 6px; }}
  .leg {{ display: flex; gap: 12px; flex-wrap: wrap; font-size: 10.5px; margin-bottom: 4px; }}
  .sw {{ display: inline-block; width: 12px; height: 3px; vertical-align: middle; margin-right: 4px; }}
  table.tb {{ width: 100%; border-collapse: collapse; font-size: 10.8px; }}
  table.tb th, table.tb td {{ padding: 6px 5px; border-bottom: 1px solid #e2e8f0; text-align: right; }}
  table.tb th:first-child, table.tb td:first-child {{ text-align: left; }}
  table.tb th {{ background: #f1f5f9; color: #1e293b; font-weight: 700; }}
  .note {{ margin-top: 10px; background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 8px 10px; font-size: 11px; line-height: 1.45; color: #1e293b; }}
</style>
</head>
<body>
  <div class="hdr">
    <h1>Thực nghiệm bổ sung 3: Đường cong đánh đổi FRR–FAR (DET) &amp; Độ hiệu chuẩn tự tin (4 cỡ mô hình gốc)</h1>
    <p>Gộp 5 hạt công khai mỗi cỡ (24.450 lượt dự đoán/cỡ, GSC v2 test) khi quét ngưỡng kích hoạt từ khóa s_kw ≥ τ.</p>
  </div>
  <div class="main">
    <div class="card">
      <div class="ctitle">(a) Đường cong DET: Tỉ lệ bỏ sót FRR (%) theo tỉ lệ báo nhầm FAR (%)</div>
      <div class="leg">
        <span><i class="sw" style="background:#7c3aed"></i>D4</span>
        <span><i class="sw" style="background:#0284c7"></i>D8</span>
        <span><i class="sw" style="background:#d97706"></i>D16</span>
        <span><i class="sw" style="background:#16a34a"></i>D32</span>
        <span>|&nbsp; <strong>Nét liền:</strong> Sạch &nbsp; <strong>Nét đứt:</strong> Nhiễu trắng 10 dB</span>
      </div>
      <svg width="100%" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}">
        {"".join(grid)}
        <text x="13" y="{pt + ph/2:.1f}" transform="rotate(-90 13 {pt + ph/2:.1f})" text-anchor="middle" font-size="10.5" fill="#334155">Tỉ lệ bỏ sót từ khóa FRR (%)</text>
        <text x="{pl + pw/2:.1f}" y="{svg_h - 4}" text-anchor="middle" font-size="10.5" fill="#334155">Tỉ lệ báo nhầm FAR (%)</text>
        {"".join(curves)}
      </svg>
    </div>
    <div class="card">
      <div class="ctitle">(b) Điểm cân bằng EER, mốc FAR chuẩn &amp; độ tự tin khi đoán sai</div>
      <table class="tb">
        <thead>
          <tr>
            <th>Mô hình</th>
            <th>EER (Sạch)</th>
            <th>FRR @1%</th>
            <th>FRR @5%</th>
            <th>Conf (Sai)</th>
            <th>ECE</th>
            <th>EER (10dB)</th>
            <th>FRR@5% (10dB)</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_tbl)}
        </tbody>
      </table>
      <div class="note">
        <strong>Ba phát hiện vận hành KWS từ thực nghiệm 3:</strong>
        <br/>• <strong>Ngưỡng khắt khe làm rõ cách biệt mô hình:</strong> Ở mức khắt khe <code>FAR ≤ 1%</code> (Sạch), tỷ lệ bỏ sót giảm dần mạnh từ <code>D4</code> (<strong>{exp3["D4"]["clean"]["frr_at_far_1pct"]["frr"]:.1f}%</strong>) → <code>D16</code> (<strong>{exp3["D16"]["clean"]["frr_at_far_1pct"]["frr"]:.1f}%</strong>) → <code>D32</code> (<strong>{exp3["D32"]["clean"]["frr_at_far_1pct"]["frr"]:.1f}%</strong>).
        <br/>• <strong>Báo động ở 10 dB:</strong> Để giữ <code>FAR ≤ 5%</code> dưới nhiễu trắng 10 dB, <code>Circle-D16</code> gốc phải chịu bỏ sót tới <strong>{exp3["D16"]["white_10db"]["frr_at_far_5pct"]["frr"]:.1f}%</strong> từ khóa thật!
        <br/>• <strong>Quá tự tin khi đoán sai:</strong> Dù <code>ECE</code> sạch khá thấp (<strong>{exp3["D16"]["clean"]["ece_pct"]:.2f}%</strong>), độ tự tin trung bình trên chính các mẫu <strong>đoán sai</strong> vẫn ở mức <strong>{exp3["D16"]["clean"]["mean_conf_wrong"]*100:.1f}%</strong>, khiến khó lọc lỗi chỉ bằng một ngưỡng mềm.
      </div>
    </div>
  </div>
</body>
</html>"""


def main() -> None:
    configure_terminal()
    parser = argparse.ArgumentParser(description="3 baseline diagnostic experiments.")
    parser.add_argument("--render-only", action="store_true", help="Re-render PNGs from existing JSON.")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "baseline_diagnostics_3exp.json"

    if args.render_only:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        labels = payload["labels"]
        exp1 = payload["exp1_confusion"]
        exp2 = payload["exp2_noise_breakdown"]
        exp3 = payload["exp3_det_calibration"]
        specs = (
            ("baseline_exp1_confusion_matrix", build_exp1_html(exp1, labels), 710),
            ("baseline_exp2_real_noise_types", build_exp2_html(exp2), 545),
            ("baseline_exp3_det_frr_far", build_exp3_html(exp3), 500),
        )
        for stem, html_str, vh in specs:
            hp = out_dir / f"{stem}.html"
            pp = out_dir / f"{stem}.png"
            hp.write_text(html_str, encoding="utf-8")
            render_png(hp, pp, width=1200, height=vh)
            print(f"Rendered {pp}")
        return

    torch.set_num_threads(4)
    root = resolve_data_root(DEFAULT_DATA_ROOT, TASK)

    test_ds = build_dataset(TASK, "testing", root=root, data_seed=DATA_SEED)
    labels = list(test_ds.labels)
    loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)
    wf_list, y_list = [], []
    for wf, y in loader:
        wf_list.append(wf)
        y_list.append(y)
    test_wavs = torch.cat(wf_list, dim=0)
    targets = torch.cat(y_list, dim=0).long()

    frontend = MelFrontend().eval()
    clean_mel = precompute_mels(frontend, test_wavs)
    white_mels = {
        snr: precompute_mels(frontend, add_white_noise(test_wavs, snr_db=float(snr), seed=WHITE_SEEDS[snr]))
        for snr in (20, 10, 5, 0)
    }

    bg_noises, real_bg_names = load_gsc_bg_noises(root)
    noise_mels: dict[str, dict[int, torch.Tensor]] = {"white_noise": white_mels}
    for bg_name in real_bg_names + ["pink_noise.wav"]:
        noise_mels[bg_name] = {
            snr: precompute_mels(frontend, mix_bg_segments(test_wavs, bg_noises, [bg_name], float(snr), BG_SEED0))
            for snr in (20, 10, 5, 0)
        }
    noise_mels["realbg_combined"] = {
        snr: precompute_mels(frontend, mix_bg_segments(test_wavs, bg_noises, real_bg_names, float(snr), BG_SEED0))
        for snr in (20, 10, 5, 0)
    }
    del test_wavs

    # Load 5 Circle-D16 models once for Exp 1 & Exp 2
    d16_models = []
    for ck in WIDTH_CHECKPOINTS["D16"]:
        p = resolve_checkpoint(ck, DEFAULT_WEIGHTS_ROOT, TASK)
        m, _ = load_checked_model(p, TASK, labels, "cpu")
        d16_models.append((ck, m))

    print("Running Experiment 1 (Confusion Matrix & Per-class Error)...")
    exp1 = compute_exp1_confusion(
        d16_models[0][1],
        labels,
        targets,
        {"clean": clean_mel, "white_10db": white_mels[10], "white_0db": white_mels[0]},
    )

    print("Running Experiment 2 (Individual Real Noise & Pink Noise, 5-seed Circle-D16)...")
    exp2 = compute_exp2_noise_breakdown(d16_models, targets, noise_mels, clean_mel)
    del d16_models

    print("Running Experiment 3 (KWS DET FRR-FAR Curves & Calibration for D4/D8/D16/D32)...")
    exp3 = compute_exp3_det(root, labels, targets, clean_mel, white_mels[10])

    payload = {
        "task": TASK,
        "test_samples": int(targets.numel()),
        "labels": labels,
        "real_bg_files": real_bg_names,
        "exp1_confusion": exp1,
        "exp2_noise_breakdown": exp2,
        "exp3_det_calibration": exp3,
    }
    json_path = out_dir / "baseline_diagnostics_3exp.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render 3 PNGs
    specs = (
        ("baseline_exp1_confusion_matrix", build_exp1_html(exp1, labels), 710),
        ("baseline_exp2_real_noise_types", build_exp2_html(exp2), 545),
        ("baseline_exp3_det_frr_far", build_exp3_html(exp3), 500),
    )
    for stem, html_str, vh in specs:
        hp = out_dir / f"{stem}.html"
        pp = out_dir / f"{stem}.png"
        hp.write_text(html_str, encoding="utf-8")
        render_png(hp, pp, width=1200, height=vh)
        print(f"Rendered {pp}")

    # Verification summary printout
    print("\n=== VERIFICATION SUMMARY ===")
    print(f"Exp1 D16_09 Clean Acc={exp1['clean']['summary']['accuracy']}% | 10dB={exp1['white_10db']['summary']['accuracy']}% | 0dB={exp1['white_0db']['summary']['accuracy']}%")
    print(f"Exp1 Collapse to unknown/silence from true keywords at 0dB: {exp1['white_0db']['collapse_stats']['true_kw_to_nonkw_pct']}%")
    print("Exp2 D16_09 combined realbg 10/5/0 dB:",
          exp2["noise_types"]["realbg_combined"]["snrs"]["10"]["d16_09"]["accuracy"],
          exp2["noise_types"]["realbg_combined"]["snrs"]["5"]["d16_09"]["accuracy"],
          exp2["noise_types"]["realbg_combined"]["snrs"]["0"]["d16_09"]["accuracy"])
    print("Exp2 D16_09 pink_noise 10/5/0 dB:",
          exp2["noise_types"]["pink_noise.wav"]["snrs"]["10"]["d16_09"]["accuracy"],
          exp2["noise_types"]["pink_noise.wav"]["snrs"]["5"]["d16_09"]["accuracy"],
          exp2["noise_types"]["pink_noise.wav"]["snrs"]["0"]["d16_09"]["accuracy"])
    print(f"JSON saved to {json_path}")


if __name__ == "__main__":
    main()
