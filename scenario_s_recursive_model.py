"""Scenario S: GatedCircleMatch — Xây dựng mô hình mới + Tự cải tiến đệ quy.

Bài toán XÂY DỰNG MÔ HÌNH mới (không đóng băng checkpoint gốc):
1. Kiến trúc mới ``GatedCircleMatch``: bổ sung nhánh học độ tin cậy khung hình
   (Learnable Frame-Reliability Gate, +50 tham số cho D16 -> 3.288 tham số)
   tích hợp trực tiếp vào bộ tổng hợp vòng tròn và Banded Ordered-Path DP.
   Toàn bộ tham số (encoder, frame_gate, prototypes, head) được huấn luyện
   end-to-end.
2. Vòng lặp Tự cải tiến đệ quy M^(0) -> M^(1) -> ... -> M^(R):
   - Tự chẩn đoán lỗi M^(t) trên mẫu nhiễu -> sinh trọng số mẫu khó w_i^(t).
   - Tự chưng cất sạch-sang-nhiễu (Clean-to-Noisy Self-Distillation) ở cả mức
     logits và đường cong đáp ứng prototype E^(t)(x_clean).
   - Huấn luyện end-to-end M^(t+1) với Weighted CE + Margin + KL + Proto MSE.
   - Cổng kiểm định Validation Gate tự động chấp nhận hoặc dừng đệ quy.
3. Đối chiếu trực tiếp trên toàn bộ tập test chuẩn GSC v2 (4.890 mẫu) với
   benchmark công bố trong bài báo PDF (Bảng 1 & Bảng 2).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from circlematch.datasets import build_dataset, build_loader
from circlematch.models import CircleMatch
from circlematch.preprocessing import MelFrontend
from scenario_common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_WEIGHTS_ROOT,
    PAPER_TABLE_1,
    PAPER_TABLE_2,
    add_white_noise,
    configure_terminal,
    load_checked_model,
    metrics_from_confusion,
    resolve_checkpoint,
    resolve_data_root,
)
from scenario_h_ordered_path import ordered_path_banded


TASK = "gsc_v2"
EVAL_SNRS = (20.0, 10.0, 0.0)
TRAIN_SNRS = (15.0, 10.0, 5.0)


class GatedCircleMatch(CircleMatch):
    """CircleMatch mở rộng với nhánh học độ tin cậy khung hình (end-to-end)."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        width = self.model_args["width"]
        self.frame_gate = nn.Conv1d(width, 1, kernel_size=3, padding=1, bias=True)
        self.gate_strength = nn.Parameter(torch.tensor(0.5))
        nn.init.zeros_(self.frame_gate.weight)
        nn.init.constant_(self.frame_gate.bias, 2.0)

    def forward_with_gate(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        encoded = self.encode(x)
        gate_prob = torch.sigmoid(self.frame_gate(encoded)).clamp(min=0.05, max=1.0)
        log_prior = F.softplus(self.gate_strength) * gate_prob.log()

        head = self.circular_head
        emissions = head.state_emissions(encoded)
        prior = log_prior.unsqueeze(2)

        strength = torch.logsumexp(emissions + prior, dim=-1) - torch.logsumexp(prior, dim=-1)
        locations = (emissions / head.location_temperature + prior).softmax(dim=-1)
        real, imag = head.circular_moments(locations)
        magnitude = (real.square() + imag.square() + 1e-8).sqrt().flatten(start_dim=2)
        first_real, first_imag = real[..., 0], imag[..., 0]
        cross_real = first_real[..., 1:] * first_real[..., :-1] + first_imag[..., 1:] * first_imag[..., :-1]
        cross_imag = first_imag[..., 1:] * first_real[..., :-1] - first_real[..., 1:] * first_imag[..., :-1]
        ordered = ordered_path_banded(head, emissions)

        features = torch.cat((strength, magnitude, cross_real, cross_imag, ordered.unsqueeze(-1)), dim=-1)
        logits = head.phase_scorer(features).squeeze(-1)
        if head.class_phase_residual is not None:
            logits = logits + torch.einsum("bkf,kf->bk", features, head.class_phase_residual)
        logits = logits + head.keyword_bias
        return {"logits": logits, "emissions": emissions, "gate_prob": gate_prob}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_gate(x)["logits"]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--width", type=int, choices=(4, 8, 16, 32), default=16)
    parser.add_argument(
        "--init-backbone",
        default="D16_09.pt",
        help="Khởi tạo khung encoder/prototype để tăng tốc trên CPU (vẫn train end-to-end 100%% tham số); "
             "đặt rỗng '' hoặc dùng --from-scratch để khởi tạo ngẫu nhiên hoàn toàn.",
    )
    parser.add_argument("--from-scratch", action="store_true", help="Khởi tạo ngẫu nhiên 100%% tham số từ đầu")
    parser.add_argument("--generations", type=int, default=3, help="Số thế hệ đệ quy R (M^0 .. M^{R-1})")
    parser.add_argument("--epochs-per-gen", type=int, default=4, help="Số epoch huấn luyện mỗi thế hệ")
    parser.add_argument("--train-samples", type=int, default=4096, help="Số mẫu train GSC v2")
    parser.add_argument("--val-samples", type=int, default=1500, help="Số mẫu validation (0 = toàn bộ 4.445 mẫu)")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--margin-weight", type=float, default=0.3)
    parser.add_argument("--kl-weight", type=float, default=0.4)
    parser.add_argument("--proto-weight", type=float, default=0.05)
    parser.add_argument("--hard-weight", type=float, default=1.0, help="Hệ số ưu tiên mẫu khó tự chẩn đoán")
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--max-clean-drop", type=float, default=0.6, help="Ngưỡng tụt clean tối đa trên val (đpt)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=59185)
    parser.add_argument("--data-seed", type=int, default=59185)
    parser.add_argument("--output", type=Path, default=Path("results/scenario_s_recursive_model.json"))
    parser.add_argument("--checkpoint-out", type=Path, default=Path("checkpoints/experiments/GatedCircleMatch_recursive.pt"))
    return parser.parse_args()


@torch.no_grad()
def prepare_train_pairs(root: Path, frontend: MelFrontend, n_samples: int, data_seed: int, seed: int, batch_size: int):
    dataset = build_dataset(TASK, "training", root=root, data_seed=data_seed)
    indices = list(range(len(dataset)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    selected = indices[: min(n_samples, len(indices))]
    loader = DataLoader(Subset(dataset, selected), batch_size=batch_size, shuffle=False, num_workers=0)

    clean_mels, noisy_mels, targets = [], [], []
    snr_rng = random.Random(seed + 101)
    for batch_idx, (waveforms, y) in enumerate(loader):
        waveforms = waveforms.float()
        snr = TRAIN_SNRS[batch_idx % len(TRAIN_SNRS)]
        noisy_wav = add_white_noise(waveforms, snr, seed + 1000 + batch_idx)
        # Thêm nhẹ một nửa batch với SNR ngẫu nhiên khác để đa dạng
        if snr_rng.random() < 0.5:
            alt_snr = snr_rng.choice(TRAIN_SNRS)
            half = len(waveforms) // 2
            noisy_wav[half:] = add_white_noise(waveforms[half:], alt_snr, seed + 5000 + batch_idx)
        clean_mels.append(frontend(waveforms).cpu())
        noisy_mels.append(frontend(noisy_wav).cpu())
        targets.append(y.long().cpu())
    return torch.cat(clean_mels), torch.cat(noisy_mels), torch.cat(targets), list(dataset.labels)


@torch.no_grad()
def prepare_eval_split(root: Path, subset: str, frontend: MelFrontend, data_seed: int, batch_size: int, max_samples: int = 0):
    loader = build_loader(TASK, subset, batch_size=batch_size, workers=0, data_seed=data_seed, root=root)
    waveforms_list, targets_list = [], []
    remaining = max_samples if max_samples > 0 else None
    for wav, y in loader:
        take = len(y) if remaining is None else min(remaining, len(y))
        waveforms_list.append(wav[:take].float().cpu())
        targets_list.append(y[:take].long().cpu())
        if remaining is not None:
            remaining -= take
            if remaining <= 0:
                break
    waveforms = torch.cat(waveforms_list)
    targets = torch.cat(targets_list)

    features = {"clean": _extract_mels(frontend, waveforms, batch_size)}
    for snr in EVAL_SNRS:
        noisy = add_white_noise(waveforms, snr, data_seed + int(snr * 100))
        features[f"white_{int(snr)}db"] = _extract_mels(frontend, noisy, batch_size)
    return features, targets, list(loader.dataset.labels)


@torch.no_grad()
def _extract_mels(frontend: MelFrontend, waveforms: torch.Tensor, batch_size: int) -> torch.Tensor:
    return torch.cat([frontend(batch).cpu() for batch in waveforms.split(batch_size)])


@torch.no_grad()
def evaluate_conditions(model: nn.Module, features_by_cond: dict[str, torch.Tensor], targets: torch.Tensor, batch_size: int, num_classes: int) -> dict[str, dict]:
    model.eval()
    results = {}
    for cond, feats in features_by_cond.items():
        preds = []
        for batch in feats.split(batch_size):
            preds.append(model(batch).argmax(dim=1))
        pred = torch.cat(preds)
        confusion = torch.bincount(targets * num_classes + pred, minlength=num_classes ** 2).reshape(num_classes, num_classes)
        metrics = metrics_from_confusion(confusion)
        bg_mask = targets < 2
        far = 100.0 * (pred[bg_mask] >= 2).float().mean().item() if bg_mask.any() else 0.0
        results[cond] = {
            "accuracy": round(metrics["accuracy"], 3),
            "macro_f1": round(metrics["macro_f1"], 3),
            "false_alarm_rate": round(far, 3),
        }
    return results


def composite_score(eval_res: dict[str, dict]) -> float:
    return (
        0.35 * eval_res["clean"]["accuracy"]
        + 0.40 * eval_res["white_10db"]["accuracy"]
        + 0.25 * eval_res["white_0db"]["accuracy"]
        - 0.15 * eval_res["white_10db"]["false_alarm_rate"]
    )


def margin_loss(logits: torch.Tensor, targets: torch.Tensor, margin: float) -> torch.Tensor:
    correct = logits.gather(1, targets.unsqueeze(1)).squeeze(1)
    masked = logits.clone()
    masked.scatter_(1, targets.unsqueeze(1), -1e9)
    hardest_wrong = masked.max(dim=1).values
    return F.relu(margin + hardest_wrong - correct)


@torch.no_grad()
def self_diagnose(teacher: GatedCircleMatch, clean_mels: torch.Tensor, noisy_mels: torch.Tensor, targets: torch.Tensor, batch_size: int, hard_weight: float):
    """M^(t) tự chẩn đoán trên tập huấn luyện để sinh tín hiệu tự dạy cho M^(t+1)."""
    teacher.eval()
    clean_logits_list, clean_emiss_list, noisy_margins_list = [], [], []
    for c_batch, n_batch, y_batch in zip(clean_mels.split(batch_size), noisy_mels.split(batch_size), targets.split(batch_size)):
        c_out = teacher.forward_with_gate(c_batch)
        n_logits = teacher(n_batch)
        clean_logits_list.append(c_out["logits"].cpu())
        clean_emiss_list.append(c_out["emissions"].cpu())

        correct = n_logits.gather(1, y_batch.unsqueeze(1)).squeeze(1)
        masked = n_logits.clone()
        masked.scatter_(1, y_batch.unsqueeze(1), -1e9)
        wrong = masked.max(dim=1).values
        noisy_margins_list.append((correct - wrong).cpu())

    clean_logits = torch.cat(clean_logits_list)
    clean_emiss = torch.cat(clean_emiss_list)
    margins = torch.cat(noisy_margins_list)

    # Trọng số mẫu khó tự động: mẫu sai / margin nhỏ nhận trọng số cao hơn
    raw_weights = 1.0 + hard_weight * torch.sigmoid(-margins)
    sample_weights = raw_weights / raw_weights.mean().clamp_min(1e-6)
    hard_fraction = float((margins <= 0).float().mean().item()) * 100.0
    return clean_logits, clean_emiss, sample_weights, hard_fraction


def train_generation(
    model: GatedCircleMatch,
    teacher: GatedCircleMatch | None,
    clean_mels: torch.Tensor,
    noisy_mels: torch.Tensor,
    targets: torch.Tensor,
    val_features: dict[str, torch.Tensor],
    val_targets: torch.Tensor,
    num_classes: int,
    gen_idx: int,
    args: argparse.Namespace,
) -> tuple[GatedCircleMatch, dict]:
    t0 = time.perf_counter()
    if teacher is not None:
        teach_logits, teach_emiss, sample_weights, hard_pct = self_diagnose(
            teacher, clean_mels, noisy_mels, targets, args.batch_size, args.hard_weight
        )
        teach_probs = (teach_logits / args.temperature).softmax(dim=1)
    else:
        teach_probs, teach_emiss, sample_weights, hard_pct = None, None, torch.ones(len(targets)), None

    lr = args.lr * (0.7 ** gen_idx)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs_per_gen, eta_min=lr / 5)
    order = torch.Generator().manual_seed(args.seed + gen_idx * 97)

    best_val_score = -1e9
    best_state = deepcopy(model.state_dict())
    best_val_res = None
    history = []

    for epoch in range(1, args.epochs_per_gen + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for idx in torch.randperm(len(targets), generator=order).split(args.batch_size):
            c_x = clean_mels[idx]
            n_x = noisy_mels[idx]
            y = targets[idx]
            w = sample_weights[idx]

            c_out = model.forward_with_gate(c_x)
            n_out = model.forward_with_gate(n_x)

            ce_clean = F.cross_entropy(c_out["logits"], y, label_smoothing=0.03)
            ce_noisy_vec = F.cross_entropy(n_out["logits"], y, reduction="none", label_smoothing=0.03)
            m_noisy_vec = margin_loss(n_out["logits"], y, args.margin)
            loss = 0.45 * ce_clean + 0.55 * (w * (ce_noisy_vec + args.margin_weight * m_noisy_vec)).mean()

            if teach_probs is not None:
                kl_loss = F.kl_div(
                    (n_out["logits"] / args.temperature).log_softmax(dim=1),
                    teach_probs[idx],
                    reduction="batchmean",
                ) * (args.temperature ** 2)
                proto_loss = F.mse_loss(n_out["emissions"], teach_emiss[idx])
                loss = loss + args.kl_weight * kl_loss + args.proto_weight * proto_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        val_res = evaluate_conditions(model, val_features, val_targets, args.batch_size, num_classes)
        score = composite_score(val_res)
        history.append({"epoch": epoch, "train_loss": round(total_loss / max(1, n_batches), 4), "val_score": round(score, 3), "val": val_res})
        print(
            f"  [Gen M^({gen_idx}) | Ep {epoch}/{args.epochs_per_gen}] "
            f"loss={total_loss/max(1,n_batches):.4f} | "
            f"val clean={val_res['clean']['accuracy']:.2f}% | "
            f"10dB={val_res['white_10db']['accuracy']:.2f}% (FAR {val_res['white_10db']['false_alarm_rate']:.2f}%) | "
            f"0dB={val_res['white_0db']['accuracy']:.2f}% | score={score:.2f}",
            flush=True,
        )
        if score > best_val_score:
            best_val_score = score
            best_val_res = val_res
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    elapsed = time.perf_counter() - t0
    return model, {
        "generation": gen_idx,
        "lr": lr,
        "hard_train_error_pct": round(hard_pct, 2) if hard_pct is not None else None,
        "best_val_score": round(best_val_score, 3),
        "best_val": best_val_res,
        "elapsed_s": round(elapsed, 2),
        "history": history,
    }


def main() -> int:
    configure_terminal()
    args = parse_args()
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    root = resolve_data_root(args.data_root, TASK)
    frontend = MelFrontend().eval()

    print("=" * 100)
    print("SCENARIO S — XÂY DỰNG MÔ HÌNH MỚI (GatedCircleMatch) + TỰ CẢI TIẾN ĐỆ QUY")
    print("=" * 100)
    print(f"Đang chuẩn bị dữ liệu GSC v2 (train={args.train_samples}, val={args.val_samples or 'full'}, test=full 4.890)...", flush=True)

    clean_train, noisy_train, y_train, labels = prepare_train_pairs(
        root, frontend, args.train_samples, args.data_seed, args.seed, args.batch_size
    )
    val_features, val_targets, _ = prepare_eval_split(
        root, "validation", frontend, args.data_seed, args.batch_size, args.val_samples
    )
    test_features, test_targets, _ = prepare_eval_split(
        root, "testing", frontend, args.data_seed, args.batch_size, max_samples=0
    )

    # Đối chứng gốc từ bài báo (D16_09.pt)
    ref_ckpt = resolve_checkpoint(f"D{args.width}_09.pt" if args.width == 16 else f"D{args.width}_01.pt", args.weights_root, TASK)
    ref_model, ref_info = load_checked_model(ref_ckpt, TASK, labels, "cpu")
    ref_val = evaluate_conditions(ref_model, val_features, val_targets, args.batch_size, len(labels))
    ref_test = evaluate_conditions(ref_model, test_features, test_targets, args.batch_size, len(labels))
    ref_val_score = composite_score(ref_val)
    print(
        f"\n[Đối chứng bài báo {ref_ckpt.name} | {ref_info['parameters']:,} params] "
        f"Test clean={ref_test['clean']['accuracy']:.2f}% | 20dB={ref_test['white_20db']['accuracy']:.2f}% | "
        f"10dB={ref_test['white_10db']['accuracy']:.2f}% (FAR {ref_test['white_10db']['false_alarm_rate']:.2f}%) | "
        f"0dB={ref_test['white_0db']['accuracy']:.2f}%",
        flush=True,
    )

    # Khởi tạo kiến trúc MỚI: GatedCircleMatch
    model_kwargs = {"num_classes": len(labels), "width": args.width, "depth": 2}
    current_model = GatedCircleMatch(**model_kwargs)
    init_mode = "from_scratch"
    if not args.from_scratch and args.init_backbone:
        backbone_path = resolve_checkpoint(args.init_backbone, args.weights_root, TASK)
        backbone_model, _ = load_checked_model(backbone_path, TASK, labels, "cpu")
        missing, unexpected = current_model.load_state_dict(backbone_model.state_dict(), strict=False)
        init_mode = f"end_to_end_unfrozen_from_{backbone_path.name} (new_params={missing})"
    total_params = count_parameters(current_model)
    print(f"\nMô hình mới: GatedCircleMatch-D{args.width} | Tổng tham số: {total_params:,} (+{total_params - ref_info['parameters']}) | {init_mode}", flush=True)

    # Vòng lặp Tự cải tiến đệ quy M^(0) -> M^(1) -> ... -> M^(R-1)
    accepted_model: GatedCircleMatch | None = None
    accepted_val_score = -1e9
    clean_floor = ref_val["clean"]["accuracy"] - args.max_clean_drop
    gen_reports = []

    for gen in range(args.generations):
        print(f"\n--- Thế hệ đệ quy M^({gen}) {'(Khởi tạo end-to-end)' if gen == 0 else f'(Tự chẩn đoán & Tự chưng cất từ M^({gen-1}))'} ---", flush=True)
        candidate = deepcopy(current_model if accepted_model is None else accepted_model)
        trained, info = train_generation(
            candidate,
            accepted_model,
            clean_train,
            noisy_train,
            y_train,
            val_features,
            val_targets,
            len(labels),
            gen,
            args,
        )
        val_clean = info["best_val"]["clean"]["accuracy"]
        val_score = info["best_val_score"]
        meets_clean = val_clean >= clean_floor or gen == 0
        improved = val_score > accepted_val_score + 0.05
        accepted = meets_clean and improved

        # Đánh giá thêm trên test chỉ để ghi nhận quỹ đạo tiến hóa (không dùng chọn mô hình)
        test_res = evaluate_conditions(trained, test_features, test_targets, args.batch_size, len(labels))
        info["test_snapshot"] = test_res
        info["accepted_by_val_gate"] = accepted
        gen_reports.append(info)

        status_str = "CHẤP NHẬN (cập nhật M*)" if accepted else "TỪ CHỐI / HỘI TỤ (dừng đệ quy)"
        print(
            f"  => Validation Gate: {status_str} | "
            f"Test clean={test_res['clean']['accuracy']:.2f}% | "
            f"10dB={test_res['white_10db']['accuracy']:.2f}% (FAR {test_res['white_10db']['false_alarm_rate']:.2f}%) | "
            f"0dB={test_res['white_0db']['accuracy']:.2f}%",
            flush=True,
        )
        if accepted:
            accepted_model = trained
            accepted_val_score = val_score
        else:
            break

    assert accepted_model is not None
    final_test = evaluate_conditions(accepted_model, test_features, test_targets, args.batch_size, len(labels))

    paper_ref = PAPER_TABLE_1[TASK][f"D{args.width}"]
    report = {
        "task": TASK,
        "model": f"GatedCircleMatch-D{args.width}",
        "init_mode": init_mode,
        "parameters": total_params,
        "paper_table1_benchmark": paper_ref,
        "paper_table2_d16_ablations": PAPER_TABLE_2 if args.width == 16 else None,
        "reference_checkpoint": {
            "name": ref_ckpt.name,
            "parameters": ref_info["parameters"],
            "val": ref_val,
            "val_score": round(ref_val_score, 3),
            "test": ref_test,
        },
        "recursive_generations": gen_reports,
        "final_model_test": final_test,
        "delta_vs_ref_checkpoint": {
            cond: {
                "accuracy_pp": round(final_test[cond]["accuracy"] - ref_test[cond]["accuracy"], 3),
                "far_pp": round(final_test[cond]["false_alarm_rate"] - ref_test[cond]["false_alarm_rate"], 3),
            }
            for cond in final_test
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    args.checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": accepted_model.state_dict(),
            "model_args": accepted_model.model_args,
            "labels": labels,
            "dataset": TASK,
            "architecture": "GatedCircleMatch",
        },
        args.checkpoint_out,
    )

    print("\n" + "=" * 100)
    print("BẢNG ĐỐI CHIẾU CUỐI CÙNG TRÊN TOÀN BỘ TẬP TEST GSC v2 (4.890 MẪU)")
    print("=" * 100)
    print(f"  {'Mô hình / Thế hệ':34s} {'Params':>7s} {'Clean':>9s} {'20 dB':>9s} {'10 dB':>9s} {'0 dB':>9s} {'FAR 10dB':>10s}")
    print("  " + "-" * 92)
    print(f"  {'Paper PDF Table 1 (D16 5-seed)':34s} {paper_ref['parameters']:>7,} {paper_ref['accuracy']:>8.2f}% {'n/a':>9s} {'n/a':>9s} {'n/a':>9s} {'n/a':>10s}")
    print(
        f"  {f'Ref {ref_ckpt.name} (chạy cùng test)':34s} {ref_info['parameters']:>7,} "
        f"{ref_test['clean']['accuracy']:>8.2f}% {ref_test['white_20db']['accuracy']:>8.2f}% "
        f"{ref_test['white_10db']['accuracy']:>8.2f}% {ref_test['white_0db']['accuracy']:>8.2f}% "
        f"{ref_test['white_10db']['false_alarm_rate']:>9.2f}%"
    )
    for g in gen_reports:
        t = g["test_snapshot"]
        tag = f"GatedCircleMatch M^({g['generation']})" + (" *" if g["accepted_by_val_gate"] else " (stop)")
        print(
            f"  {tag:34s} {total_params:>7,} "
            f"{t['clean']['accuracy']:>8.2f}% {t['white_20db']['accuracy']:>8.2f}% "
            f"{t['white_10db']['accuracy']:>8.2f}% {t['white_0db']['accuracy']:>8.2f}% "
            f"{t['white_10db']['false_alarm_rate']:>9.2f}%"
        )
    print(f"\nĐã lưu báo cáo JSON tại: {args.output}")
    print(f"Đã lưu checkpoint mô hình mới tại: {args.checkpoint_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
