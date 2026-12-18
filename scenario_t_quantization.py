"""Scenario T: Lượng tử hóa INT8 (PTQ + QAT tự cải tiến đệ quy) & Bảng tra Sin/Cos thực (LUT).

Khắc phục trực tiếp khoảng trống "without quantization" (Mục 3.2.2) và
"on-device streaming efficiency" (Mục 4) trong bài báo CircleMatch:
1. Gộp Conv + BatchNorm (BN Folding) chuẩn TinyML/CMSIS-NN.
2. Thay hoàn toàn số phức/hàm lượng giác bằng Bảng tra thực (Real Sin/Cos LUT)
   dạng INT8 (404 bytes) và Q15 INT16 (808 bytes).
3. Lượng tử hóa PTQ INT8 (W8A8: per-channel symmetric weights + calibrated
   per-tensor activations) trên cả 4 biến thể D4, D8, D16, D32.
4. Xây dựng mô hình lượng tử hóa end-to-end (QAT INT8 với Straight-Through
   Estimator + Tự cải tiến đệ quy FP32 -> QAT M^(0) -> QAT M^(1)) để phục hồi
   hoàn toàn độ chính xác bị mất do lượng tử hóa.
5. Xuất trọng số đóng gói thực sự dạng torch.int8 và đo kích thước Flash (KB)
   cũng như đối chiếu trên toàn bộ 4.890 mẫu test chuẩn GSC v2 với Bảng 1 PDF.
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
    configure_terminal,
    load_checked_model,
    metrics_from_confusion,
    resolve_checkpoint,
    resolve_data_root,
)
from scenario_h_ordered_path import ordered_path_banded


TASK = "gsc_v2"


# ---------------------------------------------------------------------------
# 1. Straight-Through Estimator (STE) Fake Quantization Primitives (W8A8)
# ---------------------------------------------------------------------------

def fake_quant_per_channel_sym(weight: torch.Tensor, qmax: int = 127) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric INT8 fake quantization with STE."""
    reduce_dims = tuple(range(1, weight.ndim))
    max_abs = weight.detach().abs().amax(dim=reduce_dims, keepdim=True).clamp_min(1e-8)
    scale = max_abs / float(qmax)
    q = torch.clamp(torch.round(weight / scale), -qmax, qmax)
    dequant = q * scale
    return weight + (dequant - weight).detach(), scale.squeeze()


def fake_quant_per_tensor_sym(x: torch.Tensor, scale: torch.Tensor, qmax: int = 127) -> torch.Tensor:
    """Per-tensor symmetric INT8 activation fake quantization with STE."""
    s = scale.clamp_min(1e-8)
    q = torch.clamp(torch.round(x / s), -qmax, qmax)
    dequant = q * s
    return x + (dequant - x).detach()


class ActQuantObserver(nn.Module):
    """Calibrates and applies INT8 symmetric activation quantization (W8A8)."""

    def __init__(self, qmax: int = 127, momentum: float = 0.1) -> None:
        super().__init__()
        self.qmax = qmax
        self.momentum = momentum
        self.register_buffer("scale", torch.tensor(1.0))
        self.register_buffer("initialized", torch.tensor(False))
        self.calibrating = False
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.calibrating or self.training:
            # 99.9th percentile or max abs to avoid extreme outlier distortion
            flat = x.detach().abs().reshape(-1)
            if flat.numel() > 4096:
                cur_max = torch.quantile(flat, 0.9995)
            else:
                cur_max = flat.max()
            cur_scale = (cur_max / float(self.qmax)).clamp_min(1e-6)
            if not bool(self.initialized.item()):
                self.scale.copy_(cur_scale)
                self.initialized.fill_(True)
            else:
                self.scale.mul_(1.0 - self.momentum).add_(cur_scale * self.momentum)
        if not self.enabled or not bool(self.initialized.item()):
            return x
        return fake_quant_per_tensor_sym(x, self.scale, self.qmax)


class QConv2d(nn.Conv2d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.act_quant = ActQuantObserver()
        self.quant_enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.quant_enabled:
            return F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        w_q, _ = fake_quant_per_channel_sym(self.weight)
        out = F.conv2d(x, w_q, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return self.act_quant(out)


class QConv1d(nn.Conv1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.act_quant = ActQuantObserver()
        self.quant_enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.quant_enabled:
            return F.conv1d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        w_q, _ = fake_quant_per_channel_sym(self.weight)
        out = F.conv1d(x, w_q, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return self.act_quant(out)


class QLinear(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.quant_enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.quant_enabled:
            return F.linear(x, self.weight, self.bias)
        w_q, _ = fake_quant_per_channel_sym(self.weight)
        return F.linear(x, w_q, self.bias)


# ---------------------------------------------------------------------------
# 2. Conv + BatchNorm Folding (Chuẩn TinyML / ARM CMSIS-NN)
# ---------------------------------------------------------------------------

def fold_conv_bn_to_qconv(conv: nn.Conv1d | nn.Conv2d, bn: nn.BatchNorm1d | nn.BatchNorm2d | None):
    """Fold Conv + optional BatchNorm into a quantized QConv layer with bias."""
    q_cls = QConv2d if isinstance(conv, nn.Conv2d) else QConv1d
    qconv = q_cls(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    )
    with torch.no_grad():
        w = conv.weight.detach().clone()
        b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(conv.out_channels, dtype=w.dtype)
        if bn is not None:
            inv_std = torch.rsqrt(bn.running_var + bn.eps)
            scale = bn.weight * inv_std
            view_shape = [-1] + [1] * (w.ndim - 1)
            w = w * scale.view(*view_shape)
            b = (b - bn.running_mean) * scale + bn.bias
        qconv.weight.copy_(w)
        qconv.bias.copy_(b)
    return qconv


# ---------------------------------------------------------------------------
# 3. QuantizedCircleMatch với Real-Valued Sin/Cos Lookup Table (INT8 / Q15)
# ---------------------------------------------------------------------------

class QuantizedLiftingUpdate(nn.Module):
    def __init__(self, orig_update) -> None:
        super().__init__()
        self.depthwise = fold_conv_bn_to_qconv(orig_update.depthwise, None)
        self.pointwise = fold_conv_bn_to_qconv(orig_update.pointwise, orig_update.norm)
        self.act = nn.LeakyReLU(negative_slope=1.0 / 8.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.pointwise(self.depthwise(x)))


class QuantizedLiftingBlock(nn.Module):
    def __init__(self, orig_block) -> None:
        super().__init__()
        self.predict = QuantizedLiftingUpdate(orig_block.predict)
        self.update = QuantizedLiftingUpdate(orig_block.update)
        self.update_scale = orig_block.update_scale
        self.out_quant = ActQuantObserver()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=1)
        a = a + self.update_scale * self.predict(b)
        b = b + self.update_scale * self.update(a)
        return self.out_quant(torch.cat((a, b), dim=1))


class QuantizedCircleMatch(nn.Module):
    """CircleMatch đã gộp BN, lượng tử hóa W8A8 và dùng bảng tra Sin/Cos thực (LUT).

    Không sử dụng bất kỳ phép toán số phức nào; toàn bộ trọng số Conv, Prototype,
    Readout đều lượng tử hóa INT8 và hệ số lượng giác được tra từ bảng LUT cố định.
    """

    def __init__(self, fp32_model: CircleMatch, frames: int = 101, lut_bits: int = 8) -> None:
        super().__init__()
        self.model_args = deepcopy(fp32_model.model_args)
        self.band_groups = fp32_model.band_groups
        self.interblock_shuffle = fp32_model.interblock_shuffle
        self.lut_bits = lut_bits
        self.quant_enabled = True

        self.in_quant = ActQuantObserver()
        # Fold frontend: Conv2d + BN + LeakyReLU(1/8)
        self.frontend = nn.Sequential(
            fold_conv_bn_to_qconv(fp32_model.frontend[0], fp32_model.frontend[1]),
            nn.LeakyReLU(negative_slope=1.0 / 8.0),
        )
        # Fold frontend_expansion: DW Conv2d+BN + PW Conv2d+BN
        self.frontend_expansion = nn.Sequential(
            fold_conv_bn_to_qconv(fp32_model.frontend_expansion[0], fp32_model.frontend_expansion[1]),
            nn.LeakyReLU(negative_slope=1.0 / 8.0),
            fold_conv_bn_to_qconv(fp32_model.frontend_expansion[3], fp32_model.frontend_expansion[4]),
            nn.LeakyReLU(negative_slope=1.0 / 8.0),
        )
        # Fold band_projection & latent_projection
        self.band_projection = nn.Sequential(
            fold_conv_bn_to_qconv(fp32_model.band_projection[0], fp32_model.band_projection[1]),
            nn.LeakyReLU(negative_slope=1.0 / 8.0),
        )
        self.latent_projection = nn.Sequential(
            fold_conv_bn_to_qconv(fp32_model.latent_projection[0], fp32_model.latent_projection[1]),
            nn.LeakyReLU(negative_slope=1.0 / 8.0),
        )
        # Fold lifting blocks
        self.blocks = nn.Sequential(*[QuantizedLiftingBlock(b) for b in fp32_model.blocks])

        # Circular head components
        head = fp32_model.circular_head
        self.num_classes = head.num_classes
        self.num_states = head.num_states
        self.harmonics = head.harmonics
        self.path_temperature = head.path_temperature
        self.location_temperature = head.location_temperature

        self.state_norm = deepcopy(head.state_norm)
        self.state_act = nn.SiLU()
        self.embed_quant = ActQuantObserver()
        self.state_prototypes = nn.Parameter(head.state_prototypes.detach().clone())
        self.logit_scale = nn.Parameter(head.logit_scale.detach().clone())

        self.phase_scorer = QLinear(head.phase_scorer.in_features, head.phase_scorer.out_features)
        with torch.no_grad():
            self.phase_scorer.weight.copy_(head.phase_scorer.weight)
            self.phase_scorer.bias.copy_(head.phase_scorer.bias)
        self.keyword_bias = nn.Parameter(head.keyword_bias.detach().clone())

        # Precompute Real-Valued Fixed-Point Sin/Cos Lookup Table (LUT)
        qmax_lut = (1 << (lut_bits - 1)) - 1  # 127 for INT8, 32767 for Q15 INT16
        positions = torch.arange(frames, dtype=torch.float32)
        angles = positions * (2.0 * math.pi / frames)
        orders = torch.arange(1, self.harmonics + 1, dtype=torch.float32)
        phase = orders[:, None] * angles[None, :]
        lut_dtype = torch.int8 if lut_bits == 8 else torch.int16
        self.register_buffer("cos_lut_int", torch.round(phase.cos() * qmax_lut).clamp(-qmax_lut, qmax_lut).to(lut_dtype))
        self.register_buffer("sin_lut_int", torch.round(phase.sin() * qmax_lut).clamp(-qmax_lut, qmax_lut).to(lut_dtype))
        self.lut_scale = 1.0 / float(qmax_lut)

    def set_quant_mode(self, enabled: bool, calibrating: bool = False) -> None:
        self.quant_enabled = enabled
        for module in self.modules():
            if isinstance(module, ActQuantObserver):
                module.enabled = enabled
                module.calibrating = calibrating
            elif isinstance(module, (QConv2d, QConv1d, QLinear)):
                module.quant_enabled = enabled

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        x = self.in_quant(features)
        x = self.frontend(x)
        x = self.frontend_expansion(x)
        batch, channels, mel_bins, frames = x.shape
        band_width = mel_bins // self.band_groups
        x = x.reshape(batch, channels, self.band_groups, band_width, frames)
        x = x.permute(0, 2, 1, 3, 4).contiguous().reshape(batch, channels * mel_bins, frames)
        x = self.band_projection(x)
        x = self.latent_projection(x)
        return self.blocks(x)

    def forward_with_emissions(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encode(features)
        embedding = self.state_act(self.state_norm(encoded))
        embedding = F.normalize(embedding, p=2.0, dim=1, eps=1e-6)
        if self.quant_enabled:
            embedding = self.embed_quant(embedding)

        prototypes = F.normalize(self.state_prototypes, p=2.0, dim=-1, eps=1e-6)
        if self.quant_enabled:
            # Lượng tử hóa INT8 đối xứng cho toàn bộ vector prototype ([-127, 127] / 127)
            proto_scale = torch.tensor(1.0 / 127.0, device=prototypes.device, dtype=prototypes.dtype)
            prototypes = fake_quant_per_tensor_sym(prototypes, proto_scale, 127)

        scale = self.logit_scale.exp().clamp(max=100.0)
        emissions = scale * torch.einsum("bdt,kmd->bkmt", embedding, prototypes)

        # Response strength
        frames = emissions.shape[-1]
        strength = torch.logsumexp(emissions, dim=-1) - math.log(frames)

        # Real-valued Fixed-Point LUT Circular Moments (KHÔNG dùng số phức)
        locations = (emissions / self.location_temperature).softmax(dim=-1)
        cos_table = self.cos_lut_int.float() * self.lut_scale
        sin_table = self.sin_lut_int.float() * self.lut_scale
        real = torch.einsum("bkmt,qt->bkmq", locations, cos_table)
        imag = torch.einsum("bkmt,qt->bkmq", locations, sin_table)

        magnitude = (real.square() + imag.square() + 1e-8).sqrt().flatten(start_dim=2)
        r1, i1 = real[..., 0], imag[..., 0]
        cross_real = r1[..., 1:] * r1[..., :-1] + i1[..., 1:] * i1[..., :-1]
        cross_imag = i1[..., 1:] * r1[..., :-1] - r1[..., 1:] * i1[..., :-1]

        ordered = ordered_path_banded(self, emissions)
        feats = torch.cat((strength, magnitude, cross_real, cross_imag, ordered.unsqueeze(-1)), dim=-1)
        logits = self.phase_scorer(feats).squeeze(-1) + self.keyword_bias
        return logits, emissions

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.forward_with_emissions(features)[0]

    def export_int8_package(self) -> tuple[dict, dict]:
        """Đóng gói trọng số thực sự sang torch.int8 + scales + LUT và tính dung lượng Flash (bytes)."""
        packed = {}
        weight_bytes = 0
        scale_bias_bytes = 0

        for name, module in self.named_modules():
            if isinstance(module, (QConv2d, QConv1d, QLinear)):
                w = module.weight.detach()
                reduce_dims = tuple(range(1, w.ndim))
                s = w.abs().amax(dim=reduce_dims, keepdim=True).clamp_min(1e-8) / 127.0
                w_int8 = torch.clamp(torch.round(w / s), -127, 127).to(torch.int8)
                packed[f"{name}.weight_int8"] = w_int8
                packed[f"{name}.scale_fp16"] = s.squeeze().to(torch.float16)
                packed[f"{name}.bias_fp16"] = module.bias.detach().to(torch.float16)
                weight_bytes += w_int8.numel() * 1
                scale_bias_bytes += (s.numel() + module.bias.numel()) * 2

        # Prototypes quantized to INT8
        protos = F.normalize(self.state_prototypes.detach(), p=2.0, dim=-1, eps=1e-6)
        proto_int8 = torch.clamp(torch.round(protos * 127.0), -127, 127).to(torch.int8)
        packed["state_prototypes_int8"] = proto_int8
        weight_bytes += proto_int8.numel() * 1

        # Remaining tiny params (state_norm + logit_scale + keyword_bias) in FP16
        for name in ("state_norm.weight", "state_norm.bias", "state_norm.running_mean", "state_norm.running_var"):
            tensor = dict(self.named_parameters(), **dict(self.named_buffers()))[name].detach().to(torch.float16)
            packed[name] = tensor
            scale_bias_bytes += tensor.numel() * 2
        packed["logit_scale_fp16"] = self.logit_scale.detach().to(torch.float16)
        packed["keyword_bias_fp16"] = self.keyword_bias.detach().to(torch.float16)
        scale_bias_bytes += (1 + self.keyword_bias.numel()) * 2

        # LUT bytes
        packed["cos_lut_int"] = self.cos_lut_int.detach().clone()
        packed["sin_lut_int"] = self.sin_lut_int.detach().clone()
        lut_bytes = self.cos_lut_int.numel() * self.cos_lut_int.element_size() * 2

        total_int8_bytes = weight_bytes + scale_bias_bytes + lut_bytes
        stats = {
            "int8_weight_bytes": weight_bytes,
            "scale_bias_fp16_bytes": scale_bias_bytes,
            "lut_bytes": lut_bytes,
            "total_on_device_bytes": total_int8_bytes,
            "total_on_device_kb": round(total_int8_bytes / 1024.0, 2),
        }
        return packed, stats


# ---------------------------------------------------------------------------
# 4. Evaluation, Calibration & Recursive QAT Self-Distillation
# ---------------------------------------------------------------------------

@torch.no_grad()
def load_split_mels(task: str, root: Path, subset: str, frontend: MelFrontend, data_seed: int, batch_size: int, max_samples: int = 0, shuffle_subset: bool = False):
    dataset = build_dataset(task, subset, root=root, data_seed=data_seed)
    if max_samples > 0 and max_samples < len(dataset):
        indices = list(range(len(dataset)))
        if shuffle_subset:
            random.Random(data_seed + 17).shuffle(indices)
        dataset = Subset(dataset, indices[:max_samples])
        labels = list(dataset.dataset.labels)
    else:
        labels = list(dataset.labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    mels, targets = [], []
    for wav, y in loader:
        mels.append(frontend(wav.float()).cpu())
        targets.append(y.long().cpu())
    return torch.cat(mels), torch.cat(targets), labels


@torch.no_grad()
def load_train_mels(task: str, root: Path, frontend: MelFrontend, n_samples: int, data_seed: int, seed: int, batch_size: int):
    dataset = build_dataset(task, "training", root=root, data_seed=data_seed)
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    selected = indices[: min(n_samples, len(indices))]
    loader = DataLoader(Subset(dataset, selected), batch_size=batch_size, shuffle=False, num_workers=0)
    mels, targets = [], []
    for wav, y in loader:
        mels.append(frontend(wav.float()).cpu())
        targets.append(y.long().cpu())
    return torch.cat(mels), torch.cat(targets)


@torch.no_grad()
def evaluate_model(model: nn.Module, mels: torch.Tensor, targets: torch.Tensor, batch_size: int, num_classes: int, has_bg: bool = True) -> dict:
    model.eval()
    t0 = time.perf_counter()
    logits_list = [model(batch) for batch in mels.split(batch_size)]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logits = torch.cat(logits_list)
    preds = logits.argmax(dim=1)
    confusion = torch.bincount(targets * num_classes + preds, minlength=num_classes ** 2).reshape(num_classes, num_classes)
    metrics = metrics_from_confusion(confusion)
    far = None
    if has_bg:
        bg_mask = targets < 2
        far = round(100.0 * (preds[bg_mask] >= 2).float().mean().item(), 3) if bg_mask.any() else 0.0
    return {
        "accuracy": round(metrics["accuracy"], 3),
        "macro_f1": round(metrics["macro_f1"], 3),
        "false_alarm_rate": far,
        "ms_per_audio": round(elapsed_ms / len(targets), 3),
        "logits": logits,
    }


@torch.no_grad()
def calibrate_ptq(qmodel: QuantizedCircleMatch, calib_mels: torch.Tensor, batch_size: int) -> None:
    qmodel.eval()
    qmodel.set_quant_mode(enabled=True, calibrating=True)
    for batch in calib_mels.split(batch_size):
        qmodel(batch)
    qmodel.set_quant_mode(enabled=True, calibrating=False)


def recursive_qat_distill(
    fp32_teacher: CircleMatch,
    ptq_model: QuantizedCircleMatch,
    train_mels: torch.Tensor,
    train_targets: torch.Tensor,
    val_mels: torch.Tensor,
    val_targets: torch.Tensor,
    num_classes: int,
    args: argparse.Namespace,
) -> tuple[QuantizedCircleMatch, list[dict]]:
    """Huấn luyện QAT INT8 end-to-end với Tự cải tiến đệ quy M^(0) -> M^(1)."""
    fp32_teacher.eval()
    with torch.no_grad():
        fp32_logits = torch.cat([fp32_teacher(b) for b in train_mels.split(args.batch_size)])
        fp32_probs = (fp32_logits / args.temperature).softmax(dim=1)

    accepted = deepcopy(ptq_model)
    best_val_acc = evaluate_model(accepted, val_mels, val_targets, args.batch_size, num_classes)["accuracy"]
    gen_logs = []

    for gen in range(args.qat_generations):
        candidate = deepcopy(accepted)
        # Tự chẩn đoán mẫu khó bằng chính mô hình lượng tử hóa thế hệ trước
        with torch.no_grad():
            accepted.eval()
            prev_logits = torch.cat([accepted(b) for b in train_mels.split(args.batch_size)])
            correct = prev_logits.gather(1, train_targets.unsqueeze(1)).squeeze(1)
            masked = prev_logits.clone()
            masked.scatter_(1, train_targets.unsqueeze(1), -1e9)
            margins = correct - masked.max(dim=1).values
            raw_w = 1.0 + (0.8 * (gen + 1)) * torch.sigmoid(-margins)
            sample_w = raw_w / raw_w.mean().clamp_min(1e-6)
            # Kết hợp teacher FP32 và thế hệ QAT trước đó (self-distillation)
            if gen == 0:
                soft_targets = fp32_probs
            else:
                prev_probs = (prev_logits / args.temperature).softmax(dim=1)
                soft_targets = 0.7 * fp32_probs + 0.3 * prev_probs

        lr = args.qat_lr * (0.5 ** gen)
        optimizer = torch.optim.AdamW(candidate.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.qat_epochs, eta_min=lr / 5)
        order = torch.Generator().manual_seed(args.seed + gen * 31)

        gen_best_acc = -1.0
        gen_best_state = deepcopy(candidate.state_dict())
        for epoch in range(1, args.qat_epochs + 1):
            candidate.train()
            candidate.set_quant_mode(enabled=True, calibrating=False)
            for idx in torch.randperm(len(train_targets), generator=order).split(args.batch_size):
                x = train_mels[idx]
                y = train_targets[idx]
                w = sample_w[idx]
                logits = candidate(x)
                ce = (w * F.cross_entropy(logits, y, reduction="none", label_smoothing=0.02)).mean()
                kl = F.kl_div(
                    (logits / args.temperature).log_softmax(dim=1),
                    soft_targets[idx],
                    reduction="batchmean",
                ) * (args.temperature ** 2)
                loss = 0.4 * ce + 0.6 * kl
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(candidate.parameters(), 5.0)
                optimizer.step()
            scheduler.step()

            val_acc = evaluate_model(candidate, val_mels, val_targets, args.batch_size, num_classes)["accuracy"]
            if val_acc > gen_best_acc:
                gen_best_acc = val_acc
                gen_best_state = deepcopy(candidate.state_dict())

        candidate.load_state_dict(gen_best_state)
        accepted_flag = gen_best_acc > best_val_acc + 0.01
        gen_logs.append({"generation": gen, "val_accuracy": gen_best_acc, "accepted": accepted_flag})
        if accepted_flag:
            accepted = candidate
            best_val_acc = gen_best_acc
        else:
            break

    return accepted, gen_logs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--datasets", nargs="+", choices=("gsc_v1", "gsc_v2", "mswc_en", "mswc_es"), default=["gsc_v1", "gsc_v2", "mswc_en", "mswc_es"])
    parser.add_argument("--widths", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--qat-widths", type=int, nargs="+", default=[])
    parser.add_argument("--skip-qat", action="store_true", help="Chỉ chạy BN-fold + Real LUT + PTQ INT8 (W8A8) nhanh trên toàn bộ các bộ dữ liệu")
    parser.add_argument("--lut-bits", type=int, choices=(8, 16), default=8, help="8 = INT8 LUT (404B), 16 = Q15 LUT (808B)")
    parser.add_argument("--calib-samples", type=int, default=1024)
    parser.add_argument("--qat-train-samples", type=int, default=4096)
    parser.add_argument("--qat-epochs", type=int, default=3)
    parser.add_argument("--qat-generations", type=int, default=2)
    parser.add_argument("--qat-lr", type=float, default=2.0e-4)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=59185)
    parser.add_argument("--data-seed", type=int, default=59185)
    parser.add_argument("--output", type=Path, default=Path("results/scenario_t_quantization_4datasets.json"))
    parser.add_argument("--export-dir", type=Path, default=Path("checkpoints/int8_export"))
    return parser.parse_args()


def main() -> int:
    configure_terminal()
    args = parse_args()
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    frontend = MelFrontend().eval()
    args.export_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    run_qat = (not args.skip_qat) and bool(args.qat_widths)

    print("=" * 118)
    print(f"SCENARIO T — LƯỢNG TỬ HÓA INT8 (W8A8) + REAL LUT-{args.lut_bits}bit TRÊN {len(args.datasets)} BỘ DỮ LIỆU ({', '.join(args.datasets)})")
    print("=" * 118)

    for task in args.datasets:
        root = resolve_data_root(args.data_root, task)
        has_bg = task.startswith("gsc")
        print(f"\n>>> [{task.upper()}] Đang nạp calib validation ({args.calib_samples} mẫu xáo trộn) + FULL official test split...", flush=True)
        val_mels, val_targets, labels = load_split_mels(
            task, root, "validation", frontend, args.data_seed, args.batch_size, args.calib_samples, shuffle_subset=True
        )
        test_mels, test_targets, _ = load_split_mels(
            task, root, "testing", frontend, args.data_seed, args.batch_size, max_samples=0, shuffle_subset=False
        )
        train_mels, train_targets = (None, None)
        if run_qat:
            train_mels, train_targets = load_train_mels(
                task, root, frontend, args.qat_train_samples, args.data_seed, args.seed, args.batch_size
            )
        print(f"    Đã nạp {task}: {len(labels)} lớp | calib={len(val_targets)} | FULL test={len(test_targets):,} mẫu", flush=True)

        task_export_dir = args.export_dir / task
        task_export_dir.mkdir(parents=True, exist_ok=True)

        for width in args.widths:
            ckpt_name = "D16_09.pt" if (task == "gsc_v2" and width == 16) else f"D{width}_01.pt"
            ckpt_path = resolve_checkpoint(ckpt_name, args.weights_root, task)
            fp32_model, info = load_checked_model(ckpt_path, task, labels, "cpu")
            params = info["parameters"]
            fp32_raw_kb = round(params * 4 / 1024.0, 2)

            fp32_res = evaluate_model(fp32_model, test_mels, test_targets, args.batch_size, len(labels), has_bg=has_bg)

            qmodel = QuantizedCircleMatch(fp32_model, frames=test_mels.shape[-1], lut_bits=args.lut_bits)
            qmodel.set_quant_mode(enabled=False, calibrating=False)
            lut_only_res = evaluate_model(qmodel, test_mels, test_targets, args.batch_size, len(labels), has_bg=has_bg)
            lut_max_err = float((fp32_res["logits"] - lut_only_res["logits"]).abs().max().item())

            calibrate_ptq(qmodel, val_mels, args.batch_size)
            ptq_res = evaluate_model(qmodel, test_mels, test_targets, args.batch_size, len(labels), has_bg=has_bg)
            ptq_max_err = float((fp32_res["logits"] - ptq_res["logits"]).abs().max().item())

            qat_res, qat_logs = None, None
            best_qmodel = qmodel
            if run_qat and width in args.qat_widths:
                best_qmodel, qat_logs = recursive_qat_distill(
                    fp32_model, qmodel, train_mels, train_targets, val_mels, val_targets, len(labels), args
                )
                qat_res = evaluate_model(best_qmodel, test_mels, test_targets, args.batch_size, len(labels), has_bg=has_bg)

            packed, size_stats = best_qmodel.export_int8_package()
            export_path = task_export_dir / f"Circle_D{width}_INT8_LUT{args.lut_bits}.pt"
            torch.save(packed, export_path)
            compression_x = round((params * 4) / size_stats["total_on_device_bytes"], 2)

            row = {
                "dataset": task,
                "num_classes": len(labels),
                "test_samples": len(test_targets),
                "model": f"Circle-D{width}",
                "checkpoint": ckpt_name,
                "parameters": params,
                "paper_table1_fp32_acc": PAPER_TABLE_1[task][f"D{width}"]["accuracy"],
                "fp32_test_acc": fp32_res["accuracy"],
                "lut_only_test_acc": lut_only_res["accuracy"],
                "lut_only_delta_vs_fp32": round(lut_only_res["accuracy"] - fp32_res["accuracy"], 3),
                "lut_only_max_logit_err": round(lut_max_err, 5),
                "ptq_int8_test_acc": ptq_res["accuracy"],
                "ptq_delta_vs_fp32": round(ptq_res["accuracy"] - fp32_res["accuracy"], 3),
                "ptq_delta_vs_paper": round(ptq_res["accuracy"] - PAPER_TABLE_1[task][f"D{width}"]["accuracy"], 3),
                "ptq_max_logit_err": round(ptq_max_err, 4),
                "qat_int8_test_acc": qat_res["accuracy"] if qat_res else None,
                "qat_generations": qat_logs,
                "fp32_raw_weights_kb": fp32_raw_kb,
                "int8_on_device_stats": size_stats,
                "compression_ratio": compression_x,
                "export_file": str(export_path),
            }
            summary_rows.append(row)
            print(
                f"    {task:7s} {row['model']:10s} | Params={params:>5,} | Paper={row['paper_table1_fp32_acc']:5.2f}% | "
                f"FP32={fp32_res['accuracy']:5.2f}% | LUT={lut_only_res['accuracy']:5.2f}% | "
                f"INT8={ptq_res['accuracy']:5.2f}% ({row['ptq_delta_vs_fp32']:+.2f}) | "
                f"{fp32_raw_kb:5.2f} -> {size_stats['total_on_device_kb']:4.2f} KB ({compression_x:.2f}x)",
                flush=True,
            )

    print("\n" + "=" * 118)
    print(f"BẢNG ĐỐI CHIẾU TOÀN DIỆN INT8 + REAL LUT-{args.lut_bits}bit TRÊN CẢ {len(args.datasets)} BỘ DỮ LIỆU (FULL TEST)")
    print("=" * 118)
    print(f"  {'Dataset':8s} {'Model':10s} {'Params':>7s} {'Test N':>7s} {'Paper FP32':>10s} {'Ref FP32':>9s} {'LUT Only':>9s} {'PTQ INT8':>9s} {'Δ vs FP32':>9s} {'FP32 KB':>8s} {'INT8 KB':>8s} {'Nén':>6s}")
    print("  " + "-" * 112)
    for r in summary_rows:
        print(
            f"  {r['dataset']:8s} {r['model']:10s} {r['parameters']:>7,} {r['test_samples']:>7,} "
            f"{r['paper_table1_fp32_acc']:>9.2f}% {r['fp32_test_acc']:>8.2f}% "
            f"{r['lut_only_test_acc']:>8.2f}% {r['ptq_int8_test_acc']:>8.2f}% "
            f"{r['ptq_delta_vs_fp32']:>+8.2f}% {r['fp32_raw_weights_kb']:>7.2f} "
            f"{r['int8_on_device_stats']['total_on_device_kb']:>7.2f} {r['compression_ratio']:>5.2f}x"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"lut_bits": args.lut_bits, "datasets": args.datasets, "results": summary_rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã lưu báo cáo JSON 4 bộ dữ liệu tại: {args.output}")
    print(f"Đã xuất toàn bộ gói trọng số INT8 tại: {args.export_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
