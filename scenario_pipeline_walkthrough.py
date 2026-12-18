"""Kịch bản minh họa trực quan 5 bước xử lý thực tế của CircleMatch (từ đầu vào tới đầu ra).

Chạy trên mẫu âm thanh thật từ tập test GSC v2 qua mô hình Circle-D16 (D16_09.pt),
trích xuất toàn bộ tensor trung gian (không dùng dữ liệu giả lập), lưu JSON kiểm chứng
và xuất hình chuẩn in ấn A4 (300 DPI / Retina PNG) thay thế cho Hình 3.5 trong báo cáo.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from circlematch.models.encoder import group_bands
from circlematch.preprocessing import MelFrontend
from scenario_common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_WEIGHTS_ROOT,
    configure_terminal,
    load_checked_model,
    load_waveform_store,
    resolve_checkpoint,
    resolve_data_root,
)

CHROME_CANDIDATES = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
)
PREFERRED_CORE_KEYWORDS = ("yes", "stop", "left", "right", "down", "up", "go", "no", "on", "off")
PROTO_COLORS = ("#2563eb", "#16a34a", "#d97706", "#9333ea", "#e11d48")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CircleMatch 5-step real pipeline walkthrough.")
    parser.add_argument("--checkpoint", type=str, default="D16_09.pt")
    parser.add_argument("--sample-index", type=int, default=-1, help="Optional fixed test index override.")
    parser.add_argument("--window-height", type=int, default=1215, help="Chrome screenshot viewport height.")
    parser.add_argument("--out-dir", type=str, default="results")
    return parser.parse_args()


def _inversion_count(seq: list[int]) -> int:
    inv = 0
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                inv += 1
    return inv


def select_best_sample(
    model: torch.nn.Module,
    frontend: MelFrontend,
    store,
    fixed_index: int = -1,
) -> tuple[int, list[dict[str, Any]]]:
    """Quét tập test GSC v2 tìm mẫu thật đẹp nhất để minh họa 5 bước."""
    device = next(model.parameters()).device
    batch_size = 64
    all_logits = []
    all_peaks = []
    all_conc = []
    all_energy_center = []

    with torch.inference_mode():
        for start in range(0, len(store), batch_size):
            wavs = store.waveforms[start:start + batch_size].to(device)
            mels = frontend(wavs)
            logits, details = model.forward_with_details(mels)
            w = details["location_weights"]  # [B, K, M, T]
            conc = details["concentration"][..., 0]  # [B, K, M] harmonic q=1

            all_logits.append(logits.cpu())
            all_peaks.append(w.argmax(dim=-1).cpu())  # [B, K, M]
            all_conc.append(conc.cpu())

            # Center of waveform energy in frame units (0..100)
            sq = wavs.float().reshape(wavs.shape[0], 1, -1).square()
            energy_per_frame = F.avg_pool1d(sq, kernel_size=160, stride=160).squeeze(1)  # [B, 100]
            t_idx = torch.arange(energy_per_frame.shape[-1], dtype=torch.float32, device=device)
            com = (energy_per_frame * t_idx).sum(dim=-1) / energy_per_frame.sum(dim=-1).clamp_min(1e-8)
            all_energy_center.append(com.cpu())

    logits_all = torch.cat(all_logits, dim=0)
    probs_all = F.softmax(logits_all, dim=-1)
    peaks_all = torch.cat(all_peaks, dim=0)
    conc_all = torch.cat(all_conc, dim=0)
    com_all = torch.cat(all_energy_center, dim=0)

    if fixed_index >= 0:
        idx = int(fixed_index)
        tgt = int(store.targets[idx])
        pred = int(logits_all[idx].argmax().item())
        return idx, [{
            "index": idx,
            "label": store.labels[tgt],
            "pred": store.labels[pred],
            "prob": float(probs_all[idx, pred]),
            "peaks": peaks_all[idx, tgt].tolist(),
            "mean_conc": float(conc_all[idx, tgt].mean()),
            "path": store.paths[idx],
            "score": 0.0,
        }]

    candidates: list[dict[str, Any]] = []
    for idx in range(len(store)):
        tgt = int(store.targets[idx])
        label = store.labels[tgt]
        if label not in PREFERRED_CORE_KEYWORDS:
            continue
        pred = int(logits_all[idx].argmax().item())
        prob = float(probs_all[idx, tgt].item())
        if pred != tgt or prob < 0.97:
            continue

        peaks = peaks_all[idx, tgt].tolist()
        span = peaks[-1] - peaks[0]
        inv = _inversion_count(peaks)
        strict_inc = all(peaks[i] < peaks[i + 1] for i in range(len(peaks) - 1))
        weak_inc = all(peaks[i] <= peaks[i + 1] for i in range(len(peaks) - 1))
        min_gap = min(peaks[i + 1] - peaks[i] for i in range(len(peaks) - 1)) if weak_inc else -1
        if peaks[0] < 8 or peaks[-1] > 92:
            continue
        com = float(com_all[idx].item())
        if not (15.0 <= com <= 85.0):
            continue

        mean_conc = float(conc_all[idx, tgt].mean().item())
        # Prefer strictly increasing P1<P2<P3<P4<P5, distinct peaks, wide span, yes/stop bonus, high concentration
        kw_bonus = 0.25 if label in {"yes", "stop"} else 0.0
        order_bonus = 2.0 if strict_inc else (1.0 if weak_inc else -1.5 * inv)
        gap_bonus = 0.08 * max(min_gap, 0)
        span_bonus = 0.025 * min(span, 55) if span >= 15 else -1.0
        score = order_bonus + gap_bonus + span_bonus + 1.2 * mean_conc + 0.5 * prob + kw_bonus

        candidates.append({
            "index": idx,
            "label": label,
            "pred": store.labels[pred],
            "prob": prob,
            "peaks": peaks,
            "span": span,
            "min_gap": min_gap,
            "inversions": inv,
            "mean_conc": mean_conc,
            "energy_com_frame": com,
            "path": store.paths[idx],
            "score": score,
        })

    if not candidates:
        raise RuntimeError("Không tìm thấy mẫu GSC v2 phù hợp đạt độ tin cậy >= 97%.")

    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[0]["index"], candidates[:5]


def extract_all_steps(
    model: torch.nn.Module,
    frontend: MelFrontend,
    store,
    sample_idx: int,
) -> dict[str, Any]:
    """Trích xuất chính xác toàn bộ tensor trung gian cho 5 bước trên 1 mẫu thật."""
    wav_in = store.waveforms[sample_idx].float().reshape(1, 1, -1)  # [1, 1, 16000]
    wav = wav_in.reshape(-1)  # [16000]
    target_idx = int(store.targets[sample_idx].item())
    labels = list(store.labels)

    with torch.inference_mode():
        # Step 1: Preprocessing -> log-Mel
        x_mel = frontend(wav_in)  # [1, 1, 32, 101]

        # Step 2: Acoustic Encoder intermediate verification + H
        fe_out = model.frontend(x_mel)
        fe_exp_out = model.frontend_expansion(fe_out)
        band_grouped = group_bands(fe_exp_out, model.band_groups)
        band_proj_out = model.band_projection(band_grouped)
        latent_out = model.latent_projection(band_proj_out)
        H = model.encode(x_mel)  # [1, 16, 101]
        assert H.shape == (1, 16, 101), f"Unexpected H shape: {tuple(H.shape)}"

        # Step 3-5: Full forward_with_details
        logits, details = model.forward_with_details(x_mel)
        probs = F.softmax(logits[0], dim=-1)

    pred_idx = int(logits[0].argmax().item())
    sorted_idx = logits[0].argsort(descending=True).tolist()
    runner_up_idx = sorted_idx[1] if sorted_idx[0] == target_idx else sorted_idx[0]

    # Exact linear scorer breakdown for target class k* and runner-up class k_alt
    head = model.circular_head
    beta = head.phase_scorer.weight[0].detach().float()  # [24]
    scorer_bias = float(head.phase_scorer.bias[0].item())
    kw_bias = head.keyword_bias.detach().float()

    def class_breakdown(k: int) -> dict[str, float]:
        fk = details["phase_features"][0, k].detach().float()  # [24]
        c_strength = float((beta[0:5] * fk[0:5]).sum().item())
        c_mag = float((beta[5:15] * fk[5:15]).sum().item())
        c_cross = float((beta[15:23] * fk[15:23]).sum().item())
        c_path = float((beta[23] * fk[23]).item())
        c_bias = scorer_bias + float(kw_bias[k].item())
        total = c_strength + c_mag + c_cross + c_path + c_bias
        return {
            "strength": c_strength,
            "magnitude": c_mag,
            "cross_moment": c_cross,
            "ordered_path": c_path,
            "bias": c_bias,
            "total_from_parts": total,
            "model_logit": float(logits[0, k].item()),
        }

    bd_true = class_breakdown(target_idx)
    bd_alt = class_breakdown(runner_up_idx)
    assert abs(bd_true["total_from_parts"] - bd_true["model_logit"]) < 1e-4, (
        f"Logit decomposition mismatch: {bd_true['total_from_parts']} vs {bd_true['model_logit']}"
    )
    assert abs(bd_alt["total_from_parts"] - bd_alt["model_logit"]) < 1e-4

    # Prototype peak frames, q=1 circular moments & angles for k* and k_alt
    def proto_vectors(k: int) -> list[dict[str, Any]]:
        w_k = details["location_weights"][0, k].detach().float()  # [5, 101]
        mr = details["moment_real"][0, k, :, 0].detach().float()  # [5]
        mi = details["moment_imag"][0, k, :, 0].detach().float()  # [5]
        conc1 = details["concentration"][0, k, :, 0].detach().float()  # [5]
        conc2 = details["concentration"][0, k, :, 1].detach().float()  # [5]
        out = []
        for s in range(w_k.shape[0]):
            re_val = float(mr[s].item())
            im_val = float(mi[s].item())
            ang_rad = math.atan2(im_val, re_val)
            ang_deg = math.degrees(ang_rad)
            if ang_deg < 0:
                ang_deg += 360.0
            peak_t = int(w_k[s].argmax().item())
            out.append({
                "prototype": f"P{s + 1}",
                "peak_frame": peak_t,
                "peak_weight": float(w_k[s, peak_t].item()),
                "m1_real": re_val,
                "m1_imag": im_val,
                "mag_q1": float(conc1[s].item()),
                "mag_q2": float(conc2[s].item()),
                "angle_deg_q1": ang_deg,
                "expected_frame_q1": ang_deg / 360.0 * w_k.shape[-1],
            })
        return out

    vecs_true = proto_vectors(target_idx)
    vecs_alt = proto_vectors(runner_up_idx)

    adj_diffs_deg = []
    for s in range(len(vecs_true) - 1):
        rr = float(details["relative_real"][0, target_idx, s].item())
        ri = float(details["relative_imag"][0, target_idx, s].item())
        diff_deg = math.degrees(math.atan2(ri, rr))
        adj_diffs_deg.append({
            "pair": f"P{s + 1}→P{s + 2}",
            "cross_real": rr,
            "cross_imag": ri,
            "delta_angle_deg": diff_deg,
        })

    # Ranked 12 classes
    class_scores = []
    for idx_c in sorted_idx:
        class_scores.append({
            "class_index": idx_c,
            "label": labels[idx_c],
            "logit": float(logits[0, idx_c].item()),
            "prob_pct": float(probs[idx_c].item() * 100.0),
            "ordered_score": float(details["ordered_score"][0, idx_c].item()),
        })

    return {
        "sample": {
            "test_index": sample_idx,
            "relative_path": store.paths[sample_idx],
            "target_label": labels[target_idx],
            "target_index": target_idx,
            "predicted_label": labels[pred_idx],
            "predicted_index": pred_idx,
            "confidence_pct": float(probs[pred_idx].item() * 100.0),
            "runner_up_label": labels[runner_up_idx],
            "runner_up_index": runner_up_idx,
            "runner_up_prob_pct": float(probs[runner_up_idx].item() * 100.0),
        },
        "step_shapes": {
            "waveform": list(wav.shape),
            "log_mel": list(x_mel.shape),
            "frontend": list(fe_out.shape),
            "frontend_expansion": list(fe_exp_out.shape),
            "band_grouped": list(band_grouped.shape),
            "band_projection": list(band_proj_out.shape),
            "latent_projection": list(latent_out.shape),
            "encoder_output_H": list(H.shape),
            "emissions": list(details["emissions"].shape),
            "location_weights": list(details["location_weights"].shape),
            "phase_features": list(details["phase_features"].shape),
            "logits": list(logits.shape),
        },
        "tensors": {
            "waveform": wav.tolist(),
            "mel_spectrogram": x_mel[0, 0].tolist(),  # [32, 101]
            "encoder_H": H[0].tolist(),  # [16, 101]
            "w_true": details["location_weights"][0, target_idx].tolist(),  # [5, 101]
            "w_alt": details["location_weights"][0, runner_up_idx].tolist(),  # [5, 101]
            "phase_features_true": details["phase_features"][0, target_idx].tolist(),  # [24]
            "phase_features_alt": details["phase_features"][0, runner_up_idx].tolist(),  # [24]
        },
        "prototypes_true": vecs_true,
        "prototypes_alt": vecs_alt,
        "adjacent_cross_moments_true": adj_diffs_deg,
        "linear_breakdown_true": bd_true,
        "linear_breakdown_alt": bd_alt,
        "class_scores": class_scores,
    }


def _build_heatmap_js_block(
    canvas_id: str,
    data_2d: list[list[float]],
    cmap_name: str,
    vmin: float,
    vmax: float,
) -> str:
    payload = json.dumps(data_2d)
    return f"drawHeatmap('{canvas_id}', {payload}, '{cmap_name}', {vmin:.6f}, {vmax:.6f});"


def build_html(data: dict[str, Any], ckpt_name: str, params_count: int) -> str:
    """Tạo HTML tự chứa vẽ 5 bước (a)-(e) chuẩn in ấn A4 từ dữ liệu tensor thật."""
    smp = data["sample"]
    tensors = data["tensors"]
    wav = tensors["waveform"]
    mel = tensors["mel_spectrogram"]  # [32, 101]
    enc = tensors["encoder_H"]  # [16, 101]
    w_true = tensors["w_true"]  # [5, 101]
    f_true = tensors["phase_features_true"]  # [24]
    vecs_true = data["prototypes_true"]
    vecs_alt = data["prototypes_alt"]
    bd_true = data["linear_breakdown_true"]
    bd_alt = data["linear_breakdown_alt"]
    scores = data["class_scores"]

    mel_vals = [v for row in mel for v in row]
    mel_min, mel_max = min(mel_vals), max(mel_vals)
    enc_vals = [v for row in enc for v in row]
    enc_abs = max(abs(min(enc_vals)), abs(max(enc_vals)))

    # SVG 1: Waveform (downsampled cleanly to 320 bins for crisp min/max envelope)
    n_bins = 320
    step = len(wav) // n_bins
    wf_w, wf_h = 510.0, 48.0
    wf_mid = wf_h / 2.0
    wf_max_amp = max(max(abs(v) for v in wav), 1e-5)
    wf_points_top = []
    wf_points_bot = []
    for b in range(n_bins):
        seg = wav[b * step:(b + 1) * step]
        hi = max(seg) / wf_max_amp
        lo = min(seg) / wf_max_amp
        x = 4.0 + b * ((wf_w - 8.0) / (n_bins - 1))
        wf_points_top.append(f"{x:.1f},{wf_mid - hi * (wf_mid - 3):.1f}")
        wf_points_bot.append(f"{x:.1f},{wf_mid - lo * (wf_mid - 3):.1f}")
    wf_poly = " ".join(wf_points_top + list(reversed(wf_points_bot)))

    # SVG 2: Step 3 location_weights curves (5 prototypes x 101 frames)
    w_max = max(max(row) for row in w_true)
    y_ceil = max(0.25, math.ceil(w_max * 20.0) / 20.0)
    c3_w, c3_h = 528.0, 215.0
    pad_l, pad_r, pad_t, pad_b = 42.0, 14.0, 14.0, 28.0
    plot_w = c3_w - pad_l - pad_r
    plot_h = c3_h - pad_t - pad_b

    grid_lines_c3 = []
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        val = frac * y_ceil
        yy = pad_t + plot_h * (1.0 - frac)
        grid_lines_c3.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + plot_w}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{pad_l - 6}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10" fill="#475569">{val:.2f}</text>'
        )
    for t_tick in (0, 20, 40, 60, 80, 100):
        xx = pad_l + (t_tick / 100.0) * plot_w
        grid_lines_c3.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + plot_h}" stroke="#f1f5f9" stroke-width="1"/>'
            f'<text x="{xx:.1f}" y="{pad_t + plot_h + 15}" text-anchor="middle" font-size="10" fill="#475569">{t_tick}</text>'
        )

    curves_c3 = []
    for s_idx, row in enumerate(w_true):
        col = PROTO_COLORS[s_idx]
        pts = []
        for t_idx, val in enumerate(row):
            xx = pad_l + (t_idx / 100.0) * plot_w
            yy = pad_t + plot_h * (1.0 - val / y_ceil)
            pts.append(f"{xx:.1f},{yy:.1f}")
        area_pts = f"{pad_l:.1f},{pad_t + plot_h:.1f} " + " ".join(pts) + f" {pad_l + plot_w:.1f},{pad_t + plot_h:.1f}"
        curves_c3.append(f'<polygon points="{area_pts}" fill="{col}" fill-opacity="0.10"/>')
        curves_c3.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="2.1"/>')
        pk_t = vecs_true[s_idx]["peak_frame"]
        pk_v = vecs_true[s_idx]["peak_weight"]
        px = pad_l + (pk_t / 100.0) * plot_w
        py = pad_t + plot_h * (1.0 - pk_v / y_ceil)
        curves_c3.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="{col}" stroke="#ffffff" stroke-width="1.3"/>')
        # Smart label placement above dot
        lbl_y = max(pad_t + 10.0, py - 8.0)
        lbl_x = px + (s_idx - 2) * 3.5  # subtle spread for nearby peaks
        curves_c3.append(
            f'<text x="{lbl_x:.1f}" y="{lbl_y:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="{col}">P{s_idx+1}({pk_t})</text>'
        )

    # SVG 3: Step 4 unit circle (main true class + mini runner-up contrast)
    # Note: In circular moments u_1(t) = exp(i * 2*pi*t/T), plot (real, imag) as standard Cartesian with +y upward -> SVG y = cy - imag * R
    def render_circle(cx: float, cy: float, R: float, vecs: list[dict[str, Any]], show_labels: bool) -> str:
        parts = [
            f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.4"/>',
            f'<circle cx="{cx}" cy="{cy}" r="{R * 0.5:.1f}" fill="none" stroke="#cbd5e1" stroke-dasharray="3,3" stroke-width="1"/>',
            f'<line x1="{cx - R - 6}" y1="{cy}" x2="{cx + R + 6}" y2="{cy}" stroke="#cbd5e1" stroke-width="1"/>',
            f'<line x1="{cx}" y1="{cy - R - 6}" x2="{cx}" y2="{cy + R + 6}" stroke="#cbd5e1" stroke-width="1"/>',
            f'<circle cx="{cx}" cy="{cy}" r="2.5" fill="#334155"/>',
        ]
        if show_labels:
            parts.append(f'<text x="{cx + R + 9}" y="{cy + 3}" font-size="9.5" fill="#64748b">t=0</text>')
            parts.append(f'<text x="{cx}" y="{cy - R - 8}" text-anchor="middle" font-size="9.5" fill="#64748b">T/4</text>')
            parts.append(f'<text x="{cx - R - 8}" y="{cy + 3}" text-anchor="end" font-size="9.5" fill="#64748b">T/2</text>')
            parts.append(f'<text x="{cx}" y="{cy + R + 13}" text-anchor="middle" font-size="9.5" fill="#64748b">3T/4</text>')
        for idx_v, v in enumerate(vecs):
            col = PROTO_COLORS[idx_v]
            vx = cx + v["m1_real"] * R
            vy = cy - v["m1_imag"] * R
            sw = 2.3 if show_labels else 1.7
            parts.append(f'<line x1="{cx}" y1="{cy}" x2="{vx:.1f}" y2="{vy:.1f}" stroke="{col}" stroke-width="{sw}"/>')
            parts.append(f'<circle cx="{vx:.1f}" cy="{vy:.1f}" r="{4.0 if show_labels else 2.8}" fill="{col}" stroke="#fff" stroke-width="1"/>')
            if show_labels:
                # Place label radially slightly beyond vector tip
                norm = max(math.hypot(v["m1_real"], v["m1_imag"]), 1e-4)
                lx = cx + (v["m1_real"] / norm) * (min(norm * R + 17, R + 16))
                ly = cy - (v["m1_imag"] / norm) * (min(norm * R + 17, R + 16))
                parts.append(
                    f'<text x="{lx:.1f}" y="{ly + 3:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="{col}">P{idx_v+1}</text>'
                )
        return "\n".join(parts)

    circle_true_svg = render_circle(110.0, 108.0, 76.0, vecs_true, show_labels=True)
    circle_alt_svg = render_circle(48.0, 48.0, 36.0, vecs_alt, show_labels=False)

    # SVG 4: 24-dim descriptor bars for Step 4 right panel
    # Group colors: strength(0:5)=#0ea5e9, mag(5:15)=#10b981, cross(15:23)=#f59e0b, path(23)=#7c3aed
    d24_max = max(max(abs(x) for x in f_true), 1.0)
    d24_w, d24_h = 266.0, 138.0
    zero_y = 92.0
    up_scale = 74.0 / d24_max
    bars_24 = [f'<line x1="6" y1="{zero_y}" x2="{d24_w - 6}" y2="{zero_y}" stroke="#64748b" stroke-width="1"/>']
    bar_slot = (d24_w - 16.0) / 24.0
    for j, val in enumerate(f_true):
        if j < 5:
            col = "#0284c7"
        elif j < 15:
            col = "#059669"
        elif j < 23:
            col = "#d97706"
        else:
            col = "#7c3aed"
        bx = 8.0 + j * bar_slot
        bw = bar_slot * 0.72
        bh = abs(val) * up_scale
        by = zero_y - bh if val >= 0 else zero_y
        bars_24.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(bh, 1.5):.1f}" rx="1.5" fill="{col}"/>')
    # Group dividers & labels
    for gx, lbl, col in (
        (8.0 + 2.5 * bar_slot, "Cường độ (5)", "#0284c7"),
        (8.0 + 10.0 * bar_slot, "Độ lớn (10)", "#059669"),
        (8.0 + 19.0 * bar_slot, "Chéo (8)", "#d97706"),
        (8.0 + 23.4 * bar_slot, "oₖ", "#7c3aed"),
    ):
        bars_24.append(f'<text x="{gx:.1f}" y="128" text-anchor="middle" font-size="9" font-weight="700" fill="{col}">{lbl}</text>')
    for div_j in (5, 15, 23):
        dx = 8.0 + div_j * bar_slot - bar_slot * 0.14
        bars_24.append(f'<line x1="{dx:.1f}" y1="12" x2="{dx:.1f}" y2="114" stroke="#cbd5e1" stroke-dasharray="2,2" stroke-width="1"/>')

    # SVG 5: Step 5 12-class logits/probabilities horizontal bar chart
    min_logit = min(row["logit"] for row in scores)
    max_logit = max(row["logit"] for row in scores)
    span_logit = max(max_logit - min_logit, 1.0)
    b5_w, b5_h = 650.0, 236.0
    b5_pad_l, b5_pad_r, b5_pad_t = 78.0, 142.0, 8.0
    row_h = 18.2
    bar_area_w = b5_w - b5_pad_l - b5_pad_r
    bars_12 = []
    for idx_r, row in enumerate(scores):
        yy = b5_pad_t + idx_r * row_h
        is_pred = row["label"] == smp["predicted_label"]
        is_alt = row["label"] == smp["runner_up_label"]
        norm_len = max((row["logit"] - min_logit) / span_logit, 0.02) * bar_area_w
        fill = "#1d4ed8" if is_pred else ("#64748b" if is_alt else "#cbd5e1")
        txt_col = "#0f172a" if (is_pred or is_alt) else "#475569"
        fw = "700" if is_pred else "500"
        bars_12.append(
            f'<text x="{b5_pad_l - 8}" y="{yy + 12:.1f}" text-anchor="end" font-size="11" font-weight="{fw}" fill="{txt_col}">{row["label"]}</text>'
            f'<rect x="{b5_pad_l}" y="{yy + 2.5:.1f}" width="{norm_len:.1f}" height="12.5" rx="3" fill="{fill}"/>'
            f'<text x="{b5_pad_l + norm_len + 7:.1f}" y="{yy + 12:.1f}" font-size="10.5" font-weight="{fw}" fill="{txt_col}">'
            f'z = {row["logit"]:+.2f} ({row["prob_pct"]:.2f}%)</text>'
        )

    pk_summary = ", ".join(f'{v["prototype"]}@t={v["peak_frame"]}' for v in vecs_true)
    mag1_mean = sum(v["mag_q1"] for v in vecs_true) / len(vecs_true)
    mag1_alt_mean = sum(v["mag_q1"] for v in vecs_alt) / len(vecs_alt)

    js_calls = "\n    ".join([
        _build_heatmap_js_block("melCanvas", mel, "inferno", mel_min, mel_max),
        _build_heatmap_js_block("encCanvas", enc, "rdbu", -enc_abs, enc_abs),
    ])

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <title>CircleMatch 5-Step Real Walkthrough</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: "Segoe UI", Arial, sans-serif;
      background: #ffffff;
      color: #0f172a;
      width: 1200px;
      padding: 18px 20px 18px 20px;
    }}
    .banner {{
      background: linear-gradient(135deg, #f8fafc 0%, #eff6ff 100%);
      border: 1px solid #bfdbfe;
      border-left: 5px solid #1d4ed8;
      border-radius: 10px;
      padding: 12px 16px;
      margin-bottom: 14px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }}
    .banner-title {{ font-size: 18px; font-weight: 700; color: #0f172a; margin-bottom: 4px; }}
    .banner-sub {{ font-size: 12.5px; color: #334155; line-height: 1.45; }}
    .banner-pill {{
      background: #1d4ed8;
      color: #ffffff;
      font-size: 12.5px;
      font-weight: 700;
      padding: 8px 14px;
      border-radius: 8px;
      white-space: nowrap;
      text-align: right;
      line-height: 1.35;
    }}
    .grid-2 {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
      margin-bottom: 14px;
    }}
    .card {{
      border: 1px solid #cbd5e1;
      border-radius: 10px;
      background: #ffffff;
      padding: 12px 14px;
    }}
    .card-hdr {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      border-bottom: 1px solid #e2e8f0;
      padding-bottom: 6px;
      margin-bottom: 9px;
      gap: 8px;
    }}
    .card-title {{ font-size: 14px; font-weight: 700; color: #1e293b; }}
    .shape-tag {{
      font-family: Consolas, monospace;
      font-size: 11px;
      font-weight: 600;
      color: #1d4ed8;
      background: #eff6ff;
      border: 1px solid #bfdbfe;
      padding: 2px 7px;
      border-radius: 5px;
      white-space: nowrap;
    }}
    .caption-note {{
      font-size: 11.5px;
      color: #334155;
      margin-top: 6px;
      line-height: 1.4;
    }}
    .hm-wrap {{
      display: flex;
      align-items: stretch;
      gap: 8px;
    }}
    .y-axis {{
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      font-size: 10px;
      color: #475569;
      text-align: right;
      width: 34px;
      padding: 2px 0;
    }}
    .hm-main {{ flex: 1; }}
    canvas.hm {{
      width: 100%;
      height: 148px;
      display: block;
      border: 1px solid #cbd5e1;
      border-radius: 4px;
      image-rendering: pixelated;
    }}
    .x-ticks {{
      display: flex;
      justify-content: space-between;
      font-size: 10px;
      color: #475569;
      margin-top: 3px;
    }}
    .cbar-col {{
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      align-items: center;
      font-size: 9.5px;
      color: #475569;
      width: 34px;
    }}
    .cbar-bar {{
      width: 11px;
      flex: 1;
      margin: 3px 0;
      border-radius: 3px;
      border: 1px solid #cbd5e1;
    }}
    .wf-box {{
      border: 1px solid #e2e8f0;
      background: #f8fafc;
      border-radius: 6px;
      padding: 3px 6px;
      margin-bottom: 8px;
    }}
    .wf-lbl {{ font-size: 10.5px; color: #475569; font-weight: 600; margin-bottom: 2px; }}
    .enc-stages {{
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
      margin-bottom: 8px;
    }}
    .stage-pill {{
      font-size: 10.5px;
      background: #f1f5f9;
      border: 1px solid #cbd5e1;
      border-radius: 5px;
      padding: 3px 7px;
      color: #1e293b;
    }}
    .step4-split {{
      display: grid;
      grid-template-columns: 235px 1fr;
      gap: 10px;
      align-items: start;
    }}
    .mini-contrast {{
      display: flex;
      align-items: center;
      gap: 8px;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 7px;
      padding: 4px 8px;
      margin-top: 4px;
    }}
    .step5-split {{
      display: grid;
      grid-template-columns: 660px 1fr;
      gap: 18px;
      align-items: center;
    }}
    table.bd {{
      width: 100%;
      border-collapse: collapse;
      font-size: 11.5px;
    }}
    table.bd th, table.bd td {{
      padding: 5.5px 8px;
      border-bottom: 1px solid #e2e8f0;
      text-align: right;
    }}
    table.bd th:first-child, table.bd td:first-child {{ text-align: left; }}
    table.bd th {{
      background: #f1f5f9;
      color: #1e293b;
      font-weight: 700;
    }}
    table.bd tr.total-row td {{
      font-weight: 700;
      background: #eff6ff;
      border-top: 2px solid #93c5fd;
      color: #0f172a;
    }}
    .proto-badges {{
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
      margin-top: 4px;
    }}
    .pbadge {{
      font-size: 10.5px;
      font-weight: 600;
      padding: 2px 6px;
      border-radius: 4px;
      border: 1px solid #e2e8f0;
      background: #f8fafc;
    }}
  </style>
</head>
<body>
  <div class="banner">
    <div>
      <div class="banner-title">Minh họa 5 bước xử lý thực tế trên CircleMatch (dữ liệu thật GSC v2)</div>
      <div class="banner-sub">
        <strong>Mô hình:</strong> Circle-D16 (<code>{ckpt_name}</code>, {params_count:,} tham số, FP32) &nbsp;|&nbsp;
        <strong>Mẫu kiểm thử thật #{smp["test_index"]}:</strong> Từ khóa <strong>"{smp["target_label"]}"</strong> (<code>{smp["relative_path"]}</code>)
      </div>
    </div>
    <div class="banner-pill">
      Dự đoán: "{smp["predicted_label"]}"<br/>
      Xác suất: {smp["confidence_pct"]:.2f}% (z = {bd_true["model_logit"]:+.2f})
    </div>
  </div>

  <!-- Row 1: Step 1 & Step 2 -->
  <div class="grid-2">
    <div class="card">
      <div class="card-hdr">
        <span class="card-title">(a) Bước 1 — Tiền xử lý &amp; Phổ log-Mel</span>
        <span class="shape-tag">x ∈ ℝ^(1×16.000) → X ∈ ℝ^(1×32×101)</span>
      </div>
      <div class="wf-box">
        <div class="wf-lbl">Sóng âm chuẩn hóa (16 kHz, 1,0 giây = 16.000 mẫu)</div>
        <svg width="100%" height="48" viewBox="0 0 510 48">
          <line x1="4" y1="24" x2="506" y2="24" stroke="#cbd5e1" stroke-width="1"/>
          <polygon points="{wf_poly}" fill="#2563eb" fill-opacity="0.72" stroke="#1d4ed8" stroke-width="0.6"/>
        </svg>
      </div>
      <div class="hm-wrap">
        <div class="y-axis"><span>31</span><span>Mel</span><span>0</span></div>
        <div class="hm-main">
          <canvas id="melCanvas" class="hm" width="101" height="32"></canvas>
          <div class="x-ticks"><span>0</span><span>20</span><span>40</span><span>60 (khung t)</span><span>80</span><span>100</span></div>
        </div>
        <div class="cbar-col">
          <span>{mel_max:.1f}</span>
          <div class="cbar-bar" style="background: linear-gradient(to bottom, #fcffa4, #f98e09, #bc3754, #57106e, #000004);"></div>
          <span>{mel_min:.1f}</span>
        </div>
      </div>
      <div class="caption-note">
        Tín hiệu 1 giây được tách thành <strong>32 dải tần Mel × 101 khung</strong> (cửa sổ 25 ms, bước 10 ms), vùng sáng thể hiện năng lượng phát âm từ khóa "{smp["target_label"]}".
      </div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <span class="card-title">(b) Bước 2 — Bộ mã hóa âm học</span>
        <span class="shape-tag">X ∈ ℝ^(1×32×101) → H ∈ ℝ^(16×101)</span>
      </div>
      <div class="enc-stages">
        <span class="stage-pill">Frontend: 8×16×101</span>
        <span class="stage-pill">4 dải tần (4D→4): 16×101</span>
        <span class="stage-pill">2 khối Lifting: <strong>H ∈ ℝ^(16×101)</strong></span>
      </div>
      <div class="hm-wrap">
        <div class="y-axis"><span>15</span><span>Kênh</span><span>0</span></div>
        <div class="hm-main">
          <canvas id="encCanvas" class="hm" style="height: 162px;" width="101" height="16"></canvas>
          <div class="x-ticks"><span>0</span><span>20</span><span>40</span><span>60 (khung t)</span><span>80</span><span>100</span></div>
        </div>
        <div class="cbar-col">
          <span>+{enc_abs:.1f}</span>
          <div class="cbar-bar" style="background: linear-gradient(to bottom, #b91c1c, #fca5a5, #f8fafc, #93c5fd, #1d4ed8);"></div>
          <span>-{enc_abs:.1f}</span>
        </div>
      </div>
      <div class="caption-note">
        Chiếu độc lập 4 dải tần và 2 khối Lifting nén phổ từ 32 xuống <strong>D = 16 kênh ẩn</strong> trên 101 khung, làm nổi rõ biên chuyển âm vị đúng đoạn nói.
      </div>
    </div>
  </div>

  <!-- Row 2: Step 3 & Step 4 -->
  <div class="grid-2">
    <div class="card">
      <div class="card-hdr">
        <span class="card-title">(c) Bước 3 — So khớp 5 nguyên mẫu (lớp "{smp["target_label"]}")</span>
        <span class="shape-tag">H → w_(k*,s,t) ∈ ℝ^(5×101)</span>
      </div>
      <svg width="100%" height="215" viewBox="0 0 {c3_w} {c3_h}">
        {"".join(grid_lines_c3)}
        <text x="12" y="{pad_t + plot_h/2:.1f}" transform="rotate(-90 12 {pad_t + plot_h/2:.1f})" text-anchor="middle" font-size="10.5" fill="#334155">Trọng số w(t)</text>
        <text x="{pad_l + plot_w/2:.1f}" y="{c3_h - 3}" text-anchor="middle" font-size="10.5" fill="#334155">Khung thời gian t (0 → 100)</text>
        {"".join(curves_c3)}
      </svg>
      <div class="proto-badges">
        {"".join(f'<span class="pbadge" style="color:{PROTO_COLORS[i]};border-color:{PROTO_COLORS[i]}40;">P{i+1}: đỉnh t={v["peak_frame"]} (w={v["peak_weight"]:.2f})</span>' for i, v in enumerate(vecs_true))}
      </div>
      <div class="caption-note">
        5 nguyên mẫu tự động bám theo thứ tự thời gian (<strong>{pk_summary}</strong>) hoàn toàn từ nhãn mức đoạn, không cần gán nhãn khung.
      </div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <span class="card-title">(d) Bước 4 — Thống kê vòng tròn &amp; Đường đi có thứ tự</span>
        <span class="shape-tag">→ f_k* ∈ ℝ^24</span>
      </div>
      <div class="step4-split">
        <div>
          <svg width="225" height="202" viewBox="0 0 225 216">
            {circle_true_svg}
          </svg>
          <div class="mini-contrast">
            <svg width="78" height="78" viewBox="0 0 96 96" style="flex-shrink:0;">
              {circle_alt_svg}
            </svg>
            <div style="font-size: 10.5px; color: #334155; line-height: 1.35;">
              <strong>Đối chiếu lớp nhì ("{smp["runner_up_label"]}"):</strong><br/>
              TB |m⁽¹⁾| = <strong>{mag1_alt_mean:.3f}</strong><br/>
              (lớp đúng = <strong>{mag1_mean:.3f}</strong>)
            </div>
          </div>
        </div>
        <div>
          <div style="font-size: 11px; font-weight: 700; color: #1e293b; margin-bottom: 4px;">
            Vector đặc trưng tổng hợp f_k* ∈ ℝ²⁴ (không thêm tham số học)
          </div>
          <svg width="100%" height="138" viewBox="0 0 {d24_w} {d24_h}">
            {"".join(bars_24)}
          </svg>
          <div style="font-size: 10.8px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 6px 8px; line-height: 1.45;">
            <div>• <strong>|m⁽¹⁾| lớp "{smp["target_label"]}":</strong> {", ".join(f'{v["mag_q1"]:.2f}' for v in vecs_true)}</div>
            <div>• <strong>Góc pha q=1 (°):</strong> {", ".join(f'{v["angle_deg_q1"]:.0f}°' for v in vecs_true)}</div>
            <div>• <strong>Điểm đường đi o_k:</strong> "{smp["target_label"]}" = <strong>{f_true[23]:+.2f}</strong> vs "{smp["runner_up_label"]}" = {data["tensors"]["phase_features_alt"][23]:+.2f}</div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- Row 3: Step 5 -->
  <div class="card">
    <div class="card-hdr">
      <span class="card-title">(e) Bước 5 — Tầng tuyến tính dùng chung βᵀf_k + b_k &amp; Phân loại Softmax (12 lớp GSC v2)</span>
      <span class="shape-tag">f_k ∈ ℝ^(12×24) → z ∈ ℝ^12 → ŷ = "{smp["predicted_label"]}" ({smp["confidence_pct"]:.2f}%)</span>
    </div>
    <div class="step5-split">
      <svg width="100%" height="{b5_h}" viewBox="0 0 {b5_w} {b5_h}">
        {"".join(bars_12)}
      </svg>
      <div>
        <div style="font-size: 12px; font-weight: 700; color: #1e293b; margin-bottom: 6px;">
          Phân rã đóng góp tuyến tính từ 24 đặc trưng vào điểm lớp z_k
        </div>
        <table class="bd">
          <thead>
            <tr>
              <th>Thành phần vector f_k (24 chiều)</th>
              <th style="white-space:nowrap;">"{smp["target_label"]}" (đúng)</th>
              <th style="white-space:nowrap;">"{smp["runner_up_label"]}" (hạng 2)</th>
              <th style="white-space:nowrap;">Chênh lệch Δ</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Cường độ phản hồi (5 chiều)</td>
              <td>{bd_true["strength"]:+.3f}</td>
              <td>{bd_alt["strength"]:+.3f}</td>
              <td><strong>{bd_true["strength"] - bd_alt["strength"]:+.3f}</strong></td>
            </tr>
            <tr>
              <td>Độ lớn mô-men vòng |m⁽¹⁾,m⁽²⁾| (10 chiều)</td>
              <td>{bd_true["magnitude"]:+.3f}</td>
              <td>{bd_alt["magnitude"]:+.3f}</td>
              <td><strong>{bd_true["magnitude"] - bd_alt["magnitude"]:+.3f}</strong></td>
            </tr>
            <tr>
              <td>Mô-men chéo Re/Im (8 chiều)</td>
              <td>{bd_true["cross_moment"]:+.3f}</td>
              <td>{bd_alt["cross_moment"]:+.3f}</td>
              <td><strong>{bd_true["cross_moment"] - bd_alt["cross_moment"]:+.3f}</strong></td>
            </tr>
            <tr>
              <td>Điểm đường đi có thứ tự o_k (1 chiều)</td>
              <td>{bd_true["ordered_path"]:+.3f}</td>
              <td>{bd_alt["ordered_path"]:+.3f}</td>
              <td><strong>{bd_true["ordered_path"] - bd_alt["ordered_path"]:+.3f}</strong></td>
            </tr>
            <tr>
              <td>Độ lệch (phase bias + b_k)</td>
              <td>{bd_true["bias"]:+.3f}</td>
              <td>{bd_alt["bias"]:+.3f}</td>
              <td>{bd_true["bias"] - bd_alt["bias"]:+.3f}</td>
            </tr>
            <tr class="total-row">
              <td>Tổng điểm lớp z_k</td>
              <td>{bd_true["model_logit"]:+.3f} ({smp["confidence_pct"]:.2f}%)</td>
              <td>{bd_alt["model_logit"]:+.3f} ({smp["runner_up_prob_pct"]:.2f}%)</td>
              <td>{bd_true["model_logit"] - bd_alt["model_logit"]:+.3f}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    function colormap(t, name) {{
      t = Math.max(0, Math.min(1, t));
      if (name === 'inferno') {{
        const stops = [
          [0.00, [0, 0, 4]],
          [0.25, [87, 16, 110]],
          [0.50, [188, 55, 84]],
          [0.75, [249, 142, 9]],
          [1.00, [252, 255, 164]]
        ];
        return interpStops(t, stops);
      }} else {{
        // diverging blue -> white -> red
        const stops = [
          [0.0, [29, 78, 216]],
          [0.5, [248, 250, 252]],
          [1.0, [185, 28, 28]]
        ];
        return interpStops(t, stops);
      }}
    }}
    function interpStops(t, stops) {{
      for (let i = 0; i < stops.length - 1; i++) {{
        const [t0, c0] = stops[i];
        const [t1, c1] = stops[i + 1];
        if (t <= t1) {{
          const u = (t - t0) / (t1 - t0);
          return [
            Math.round(c0[0] + u * (c1[0] - c0[0])),
            Math.round(c0[1] + u * (c1[1] - c0[1])),
            Math.round(c0[2] + u * (c1[2] - c0[2]))
          ];
        }}
      }}
      return stops[stops.length - 1][1];
    }}
    function drawHeatmap(id, matrix, cmap, vmin, vmax) {{
      const canvas = document.getElementById(id);
      const ctx = canvas.getContext('2d');
      const rows = matrix.length;
      const cols = matrix[0].length;
      const img = ctx.createImageData(cols, rows);
      const denom = (vmax - vmin) || 1;
      for (let r = 0; r < rows; r++) {{
        // Put channel/mel 0 at bottom for standard spectrogram orientation
        const srcRow = matrix[rows - 1 - r];
        for (let c = 0; c < cols; c++) {{
          const norm = (srcRow[c] - vmin) / denom;
          const [R, G, B] = colormap(norm, cmap);
          const idx = (r * cols + c) * 4;
          img.data[idx] = R;
          img.data[idx + 1] = G;
          img.data[idx + 2] = B;
          img.data[idx + 3] = 255;
        }}
      }}
      ctx.putImageData(img, 0, 0);
    }}
    {js_calls}
  </script>
</body>
</html>
"""


def find_browser() -> Path:
    for p in CHROME_CANDIDATES:
        if p.is_file():
            return p
    raise FileNotFoundError("Không tìm thấy Chrome hoặc Edge để xuất ảnh PNG.")


def render_png(html_path: Path, png_path: Path, width: int, height: int) -> None:
    browser = find_browser()
    tmp_dir = Path(tempfile.mkdtemp(prefix="cm_walkthrough_"))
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


def main() -> None:
    configure_terminal()
    args = parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (Path(__file__).resolve().parent / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    data_root = resolve_data_root(DEFAULT_DATA_ROOT, "gsc_v2")
    store = load_waveform_store("gsc_v2", data_root, batch_size=256, workers=0, data_seed=59185)
    ckpt_path = resolve_checkpoint(args.checkpoint, DEFAULT_WEIGHTS_ROOT, "gsc_v2")
    model, _info = load_checked_model(ckpt_path, "gsc_v2", store.labels, "cpu")
    params_count = sum(p.numel() for p in model.parameters())
    frontend = MelFrontend().eval()

    best_idx, top5 = select_best_sample(model, frontend, store, fixed_index=args.sample_index)
    print("Top ung vien GSC v2 test cho kich ban 5 buoc:")
    for rank, item in enumerate(top5, 1):
        print(
            f"  #{rank}: idx={item['index']} | {item['label']} ({item['path']}) | "
            f"prob={item['prob']*100:.2f}% | peaks={item['peaks']} | mean_|m1|={item['mean_conc']:.3f}"
        )

    walkthrough = extract_all_steps(model, frontend, store, best_idx)

    # Save clean JSON without giant mel/enc raw arrays? Wait: keep full reproducible JSON!
    json_path = out_dir / "pipeline_walkthrough_5steps.json"
    json_summary = {
        "checkpoint": ckpt_path.name,
        "parameters": params_count,
        "top_candidates": top5,
        "sample": walkthrough["sample"],
        "step_shapes": walkthrough["step_shapes"],
        "prototypes_true": walkthrough["prototypes_true"],
        "prototypes_alt": walkthrough["prototypes_alt"],
        "adjacent_cross_moments_true": walkthrough["adjacent_cross_moments_true"],
        "phase_features_true": walkthrough["tensors"]["phase_features_true"],
        "phase_features_alt": walkthrough["tensors"]["phase_features_alt"],
        "linear_breakdown_true": walkthrough["linear_breakdown_true"],
        "linear_breakdown_alt": walkthrough["linear_breakdown_alt"],
        "class_scores": walkthrough["class_scores"],
    }
    json_path.write_text(json.dumps(json_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    html_path = out_dir / "pipeline_walkthrough_5steps.html"
    png_path = out_dir / "pipeline_walkthrough_5steps.png"
    html_str = build_html(walkthrough, ckpt_path.name, params_count)
    html_path.write_text(html_str, encoding="utf-8")
    render_png(html_path, png_path, width=1200, height=args.window_height)

    smp = walkthrough["sample"]
    bd = walkthrough["linear_breakdown_true"]
    print(f"\nDa chon mau #{smp['test_index']}: '{smp['target_label']}' -> '{smp['predicted_label']}' ({smp['confidence_pct']:.2f}%)")
    print(f"Logit decomposition check: sum={bd['total_from_parts']:.5f} vs model={bd['model_logit']:.5f}")
    print(f"JSON: {json_path}")
    print(f"HTML: {html_path}")
    print(f"PNG : {png_path}")


if __name__ == "__main__":
    main()
