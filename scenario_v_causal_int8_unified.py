"""Scenario V: Hợp nhất Cải tiến Triển khai Biên Thời gian thực
(CausalCircleMatch-D16 + Conv-BN Folding + Lượng tử hóa W8A8 INT8 + Real Sin/Cos LUT-8bit).

Kiểm chứng trực tiếp trên cả 2 checkpoint Kaggle GPU (full 36.923 mẫu train GSC v2):
- Nhánh A (Clean + Speed): CausalCircleMatch_D16_gpu_clean_speed.pt
- Nhánh B (Speed + Noise): CausalCircleMatch_D16_gpu_speed_noise.pt

Đánh giá đầy đủ trên toàn bộ 4.890 mẫu test chính thức GSC v2:
- Clean (Accuracy, Macro-F1, Macro-Recall, FAR)
- Nhiễu trắng 10 dB (Accuracy, FAR)
- Co giãn thời gian 0.8x & 1.2x
- Kiểm chứng nhân quả (future_leakage), sai số streaming từng đoạn (chunk_error),
  dung lượng Flash đóng gói INT8 thực tế (KB), RAM trạng thái INT8 (448 bytes),
  và tỷ lệ nén so với Circle-D16 FP32 gốc.
"""

from __future__ import annotations

import json
import math
import time
from copy import deepcopy
from pathlib import Path

import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from circlematch.datasets import build_dataset
from circlematch.preprocessing import MelFrontend
from scenario_common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_WEIGHTS_ROOT,
    PAPER_TABLE_1,
    add_white_noise,
    configure_terminal,
    load_checked_model,
    metrics_from_confusion,
    resolve_checkpoint,
    resolve_data_root,
    stretch_waveforms,
)
from scenario_t_quantization import (
    ActQuantObserver,
    QConv1d,
    QConv2d,
    QLinear,
    fake_quant_per_channel_sym,
    fake_quant_per_tensor_sym,
    fold_conv_bn_to_qconv,
)
from scenario_u_causal_recursive import CausalCircleMatch, ordered_path_banded


TASK = "gsc_v2"


class QCausalConv2d(nn.Module):
    def __init__(self, orig_causal_conv2d, bn: nn.BatchNorm2d | None) -> None:
        super().__init__()
        self.time_left_pad = orig_causal_conv2d.time_left_pad
        self.conv = fold_conv_bn_to_qconv(orig_causal_conv2d.conv, bn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.time_left_pad > 0:
            x = F.pad(x, (self.time_left_pad, 0, 0, 0))
        return self.conv(x)

    def forward_step(self, chunk: torch.Tensor, state: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        if self.time_left_pad == 0:
            return self.conv(chunk), chunk[..., :0]
        if state is None:
            state = torch.zeros(
                chunk.shape[0], chunk.shape[1], chunk.shape[2], self.time_left_pad,
                dtype=chunk.dtype, device=chunk.device,
            )
        combined = torch.cat((state, chunk), dim=-1)
        new_state = combined[..., -self.time_left_pad:].clone()
        return self.conv(combined), new_state


class QCausalConv1d(nn.Module):
    def __init__(self, orig_causal_conv1d, bn: nn.BatchNorm1d | None) -> None:
        super().__init__()
        self.time_left_pad = orig_causal_conv1d.time_left_pad
        self.conv = fold_conv_bn_to_qconv(orig_causal_conv1d.conv, bn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.time_left_pad > 0:
            x = F.pad(x, (self.time_left_pad, 0))
        return self.conv(x)

    def forward_step(self, chunk: torch.Tensor, state: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        if self.time_left_pad == 0:
            return self.conv(chunk), chunk[..., :0]
        if state is None:
            state = torch.zeros(
                chunk.shape[0], chunk.shape[1], self.time_left_pad,
                dtype=chunk.dtype, device=chunk.device,
            )
        combined = torch.cat((state, chunk), dim=-1)
        new_state = combined[..., -self.time_left_pad:].clone()
        return self.conv(combined), new_state


class QCausalTemporalUpdate(nn.Module):
    def __init__(self, orig_update) -> None:
        super().__init__()
        self.depthwise = QCausalConv1d(orig_update.depthwise, None)
        self.pointwise = fold_conv_bn_to_qconv(orig_update.pointwise, orig_update.norm)
        self.act = nn.LeakyReLU(negative_slope=1.0 / 8.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.pointwise(self.depthwise(x)))

    def forward_step(self, chunk: torch.Tensor, state: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        out, new_state = self.depthwise.forward_step(chunk, state)
        return self.act(self.pointwise(out)), new_state


class QCausalLiftingBlock(nn.Module):
    def __init__(self, orig_block) -> None:
        super().__init__()
        self.predict = QCausalTemporalUpdate(orig_block.predict)
        self.update = QCausalTemporalUpdate(orig_block.update)
        self.update_scale = orig_block.update_scale
        self.out_quant = ActQuantObserver()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=1)
        a = a + self.update_scale * self.predict(b)
        b = b + self.update_scale * self.update(a)
        return self.out_quant(torch.cat((a, b), dim=1))

    def forward_step(self, chunk: torch.Tensor, states: tuple[torch.Tensor | None, torch.Tensor | None]):
        a, b = chunk.chunk(2, dim=1)
        p_out, p_state = self.predict.forward_step(b, states[0])
        a = a + self.update_scale * p_out
        u_out, u_state = self.update.forward_step(a, states[1])
        b = b + self.update_scale * u_out
        return self.out_quant(torch.cat((a, b), dim=1)), (p_state, u_state)


class QuantizedCausalCircleMatch(nn.Module):
    """Mô hình hợp nhất: 100% Nhân quả (Causal Streaming) + Gộp BN + W8A8 INT8 + LUT Sin/Cos 8-bit."""

    def __init__(self, causal_fp32: CausalCircleMatch, frames: int = 101, lut_bits: int = 8) -> None:
        super().__init__()
        self.model_args = deepcopy(causal_fp32.model_args)
        self.band_groups = causal_fp32.band_groups
        self.lut_bits = lut_bits
        self.quant_enabled = True

        self.in_quant = ActQuantObserver()
        self.fe_conv = QCausalConv2d(causal_fp32.fe_conv, causal_fp32.fe_bn)
        self.fe_act = nn.LeakyReLU(negative_slope=1.0 / 8.0)

        self.exp_dw = QCausalConv2d(causal_fp32.exp_dw, causal_fp32.exp_dw_bn)
        self.exp_pw = fold_conv_bn_to_qconv(causal_fp32.exp_pw, causal_fp32.exp_pw_bn)
        self.exp_act = nn.LeakyReLU(negative_slope=1.0 / 8.0)

        self.band_projection = nn.Sequential(
            fold_conv_bn_to_qconv(causal_fp32.band_projection[0], causal_fp32.band_projection[1]),
            nn.LeakyReLU(negative_slope=1.0 / 8.0),
        )
        self.latent_projection = nn.Sequential(
            fold_conv_bn_to_qconv(causal_fp32.latent_projection[0], causal_fp32.latent_projection[1]),
            nn.LeakyReLU(negative_slope=1.0 / 8.0),
        )
        self.blocks = nn.ModuleList([QCausalLiftingBlock(b) for b in causal_fp32.blocks])

        # Circular head with Real Sin/Cos LUT (NO complex numbers)
        head = causal_fp32.circular_head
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

        qmax_lut = (1 << (lut_bits - 1)) - 1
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
        x = self.fe_act(self.fe_conv(x))
        x = self.exp_act(self.exp_pw(self.exp_act(self.exp_dw(x))))
        batch, channels, mel_bins, frames = x.shape
        band_width = mel_bins // self.band_groups
        x = x.reshape(batch, channels, self.band_groups, band_width, frames)
        x = x.permute(0, 2, 1, 3, 4).contiguous().reshape(batch, channels * mel_bins, frames)
        x = self.band_projection(x)
        x = self.latent_projection(x)
        for blk in self.blocks:
            x = blk(x)
        return x

    def encode_step(self, chunk: torch.Tensor, state: dict | None = None) -> tuple[torch.Tensor, dict]:
        if state is None:
            state = {"fe": None, "exp": None, "blocks": [(None, None) for _ in self.blocks]}
        x = self.in_quant(chunk)
        x, fe_s = self.fe_conv.forward_step(x, state["fe"])
        x = self.fe_act(x)
        x, exp_s = self.exp_dw.forward_step(x, state["exp"])
        x = self.exp_act(self.exp_pw(self.exp_act(x)))
        batch, channels, mel_bins, frames = x.shape
        band_width = mel_bins // self.band_groups
        x = x.reshape(batch, channels, self.band_groups, band_width, frames)
        x = x.permute(0, 2, 1, 3, 4).contiguous().reshape(batch, channels * mel_bins, frames)
        x = self.band_projection(x)
        x = self.latent_projection(x)
        new_blocks = []
        for blk, bs in zip(self.blocks, state["blocks"]):
            x, ns = blk.forward_step(x, bs)
            new_blocks.append(ns)
        return x, {"fe": fe_s, "exp": exp_s, "blocks": new_blocks}

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        encoded = self.encode(features)
        embedding = self.state_act(self.state_norm(encoded))
        embedding = F.normalize(embedding, p=2.0, dim=1, eps=1e-6)
        if self.quant_enabled:
            embedding = self.embed_quant(embedding)

        prototypes = F.normalize(self.state_prototypes, p=2.0, dim=-1, eps=1e-6)
        if self.quant_enabled:
            proto_scale = torch.tensor(1.0 / 127.0, device=prototypes.device, dtype=prototypes.dtype)
            prototypes = fake_quant_per_tensor_sym(prototypes, proto_scale, 127)

        scale = self.logit_scale.exp().clamp(max=100.0)
        emissions = scale * torch.einsum("bdt,kmd->bkmt", embedding, prototypes)

        frames = emissions.shape[-1]
        strength = torch.logsumexp(emissions, dim=-1) - math.log(frames)

        # Real-valued LUT Circular Moments
        locations = (emissions / self.location_temperature).softmax(dim=-1)
        cos_table = self.cos_lut_int.float() * self.lut_scale
        sin_table = self.sin_lut_int.float() * self.lut_scale
        if cos_table.shape[-1] != frames:
            positions = torch.arange(frames, device=emissions.device, dtype=torch.float32)
            angles = positions * (2.0 * math.pi / frames)
            orders = torch.arange(1, self.harmonics + 1, device=emissions.device, dtype=torch.float32)
            phase = orders[:, None] * angles[None, :]
            qmax_lut = (1 << (self.lut_bits - 1)) - 1
            cos_table = torch.round(phase.cos() * qmax_lut).clamp(-qmax_lut, qmax_lut) * self.lut_scale
            sin_table = torch.round(phase.sin() * qmax_lut).clamp(-qmax_lut, qmax_lut) * self.lut_scale

        m_real = torch.einsum("bkmt,ht->bkmh", locations, cos_table)
        m_imag = torch.einsum("bkmt,ht->bkmh", locations, sin_table)
        m_mag = torch.sqrt(m_real.square() + m_imag.square() + 1e-12)

        # Cross moments (adjacent pairs, matching circular.py: z_{m+1} * conj(z_m))
        r1, i1 = m_real[..., 0], m_imag[..., 0]
        cross_real = r1[..., 1:] * r1[..., :-1] + i1[..., 1:] * i1[..., :-1]
        cross_imag = i1[..., 1:] * r1[..., :-1] - r1[..., 1:] * i1[..., :-1]

        # Banded Ordered-Path DP
        path_score = ordered_path_banded(self, emissions).unsqueeze(-1)

        descriptors = torch.cat(
            (
                strength,
                m_mag.flatten(start_dim=2),
                cross_real,
                cross_imag,
                path_score,
            ),
            dim=-1,
        )
        logits = self.phase_scorer(descriptors).squeeze(-1) + self.keyword_bias
        return logits

    def export_int8_flash_bytes(self) -> dict:
        """Tính chính xác dung lượng Flash (bytes) của toàn bộ trọng số đóng gói INT8 + scale + bias + LUT."""
        total_int8_weights = 0
        total_scales_biases_bytes = 0

        for name, module in self.named_modules():
            if isinstance(module, (QConv2d, QConv1d, QLinear)):
                total_int8_weights += module.weight.numel()  # 1 byte / weight
                out_ch = module.weight.shape[0]
                total_scales_biases_bytes += out_ch * 2  # FP16 per-channel scale (khớp Scenario T)
                if module.bias is not None:
                    total_scales_biases_bytes += module.bias.numel() * 2  # FP16 bias

        # Prototypes INT8 + remaining tiny params in FP16 (khớp Scenario T)
        proto_bytes = self.state_prototypes.numel() * 1
        total_scales_biases_bytes += (1 + self.keyword_bias.numel()) * 2
        total_scales_biases_bytes += (
            self.state_norm.weight.numel()
            + self.state_norm.bias.numel()
            + self.state_norm.running_mean.numel()
            + self.state_norm.running_var.numel()
        ) * 2

        # LUT bytes (2 * harmonics * frames * 1 byte)
        lut_bytes = self.cos_lut_int.numel() * self.cos_lut_int.element_size() + self.sin_lut_int.numel() * self.sin_lut_int.element_size()

        total_bytes = total_int8_weights + proto_bytes + total_scales_biases_bytes + lut_bytes
        return {
            "int8_weight_bytes": total_int8_weights + proto_bytes,
            "scale_bias_norm_bytes": total_scales_biases_bytes,
            "lut_bytes": lut_bytes,
            "total_flash_bytes": total_bytes,
            "total_flash_kb": round(total_bytes / 1024.0, 2),
        }


def eval_waveforms(model: nn.Module, frontend: MelFrontend, waveforms: torch.Tensor, labels: torch.Tensor, batch_size: int = 256) -> dict:
    model.eval()
    num_classes = 12
    conf = torch.zeros(num_classes, num_classes, dtype=torch.long)
    with torch.inference_mode():
        for i in range(0, len(waveforms), batch_size):
            wf = waveforms[i:i + batch_size]
            y = labels[i:i + batch_size]
            feats = frontend(wf)
            logits = model(feats)
            preds = logits.argmax(dim=-1)
            for t, p in zip(y.tolist(), preds.tolist()):
                conf[t, p] += 1
    m = metrics_from_confusion(conf)
    non_kw = conf[:2].sum().item()
    fa = conf[:2, 2:].sum().item()
    far = 100.0 * fa / max(1, non_kw)
    return {
        "accuracy": round(m["accuracy"], 2),
        "macro_f1": round(m["macro_f1"], 2),
        "macro_recall": round(m["macro_recall"], 2),
        "far": round(far, 2),
    }


def precompute_mels(frontend: MelFrontend, waveforms: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    out = []
    with torch.inference_mode():
        for i in range(0, len(waveforms), batch_size):
            out.append(frontend(waveforms[i:i + batch_size]))
    return torch.cat(out, dim=0)


def eval_mels(model: nn.Module, mels: torch.Tensor, labels: torch.Tensor, batch_size: int = 256) -> dict:
    model.eval()
    conf = torch.zeros(12, 12, dtype=torch.long)
    with torch.inference_mode():
        for i in range(0, len(labels), batch_size):
            feats = mels[i:i + batch_size]
            y = labels[i:i + batch_size]
            logits = model(feats)
            preds = logits.argmax(dim=-1)
            for t, p in zip(y.tolist(), preds.tolist()):
                conf[t, p] += 1
    m = metrics_from_confusion(conf)
    non_kw = conf[:2].sum().item()
    fa = conf[:2, 2:].sum().item()
    far = 100.0 * fa / max(1, non_kw)
    return {
        "accuracy": round(m["accuracy"], 2),
        "macro_f1": round(m["macro_f1"], 2),
        "macro_recall": round(m["macro_recall"], 2),
        "far": round(far, 2),
    }


def verify_causality_and_streaming(qmodel: QuantizedCausalCircleMatch) -> dict:
    qmodel.eval()
    torch.manual_seed(42)
    x1 = torch.randn(1, 1, 32, 101)
    x2 = x1.clone()
    x2[..., 50:] = torch.randn_like(x2[..., 50:])
    with torch.inference_mode():
        y1 = qmodel.encode(x1)
        y2 = qmodel.encode(x2)
        future_leakage = float((y1[..., :50] - y2[..., :50]).abs().max().item())

        # Streaming chunk-by-chunk (hop=10 frames)
        outs = []
        state = None
        for start in range(0, 101, 10):
            chunk = x1[..., start:min(101, start + 10)]
            out_c, state = qmodel.encode_step(chunk, state)
            outs.append(out_c)
        streamed = torch.cat(outs, dim=-1)
        chunk_max_err = float((y1 - streamed).abs().max().item())

        # State SRAM elements
        state_elems = (
            state["fe"].numel()
            + state["exp"].numel()
            + sum(a.numel() + b.numel() for a, b in state["blocks"])
        )
    return {
        "future_leakage": future_leakage,
        "streaming_chunk_max_error": chunk_max_err,
        "state_elements": int(state_elems),
        "state_sram_int8_bytes": int(state_elems),
        "state_sram_fp32_bytes": int(state_elems * 4),
    }


def load_gsc_bg_noises(root: Path) -> tuple[dict[str, torch.Tensor], list[str]]:
    bgdir = root / "_background_noise_"
    exclude = {"white_noise.wav", "pink_noise.wav"}
    real_names = sorted(p.name for p in bgdir.glob("*.wav") if p.name not in exclude)
    out = {}
    for name in real_names + ["pink_noise.wav"]:
        data, sr = sf.read(str(bgdir / name), dtype="float32", always_2d=True)
        assert sr == 16000, f"Unexpected sample rate {sr} for {name}"
        out[name] = torch.from_numpy(data.mean(axis=1))
    return out, real_names


def mix_bg_segments(waveforms: torch.Tensor, noises: dict[str, torch.Tensor], names: list[str], snr_db: float, seed0: int = 61185) -> torch.Tensor:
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


def main() -> int:
    configure_terminal()
    torch.set_num_threads(4)
    root = resolve_data_root(DEFAULT_DATA_ROOT, TASK)
    frontend = MelFrontend().eval()

    # Load full official GSC v2 test split (4,890) & 512 validation samples for PTQ calibration
    test_ds = build_dataset(TASK, "testing", root=root, data_seed=59185)
    val_ds = build_dataset(TASK, "validation", root=root, data_seed=59185)

    cal_loader = DataLoader(Subset(val_ds, list(range(512))), batch_size=64, shuffle=False, num_workers=0)
    cal_feats = []
    with torch.inference_mode():
        for wf, _ in cal_loader:
            cal_feats.append(frontend(wf))

    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)
    wf_list, y_list = [], []
    for wf, y in test_loader:
        wf_list.append(wf)
        y_list.append(y)
    test_wavs = torch.cat(wf_list, dim=0)
    test_labels = torch.cat(y_list, dim=0)

    # Prebuild robustness test waveforms (identical seeds to Scenario B, D, rerun_eval & rerun_bgnoise)
    wavs_noise20 = add_white_noise(test_wavs, snr_db=20.0, seed=59185)
    wavs_noise10 = add_white_noise(test_wavs, snr_db=10.0, seed=59186)
    wavs_noise5 = add_white_noise(test_wavs, snr_db=5.0, seed=59188)
    wavs_noise0 = add_white_noise(test_wavs, snr_db=0.0, seed=59187)
    wavs_stretch08 = stretch_waveforms(test_wavs, 0.8)
    wavs_stretch12 = stretch_waveforms(test_wavs, 1.2)

    bg_noises, real_bg_names = load_gsc_bg_noises(root)
    clean_mels = precompute_mels(frontend, test_wavs)
    extra_mels = {
        "white_20db": precompute_mels(frontend, wavs_noise20),
        "white_10db": precompute_mels(frontend, wavs_noise10),
        "white_5db": precompute_mels(frontend, wavs_noise5),
        "white_0db": precompute_mels(frontend, wavs_noise0),
        "stretch_08x": precompute_mels(frontend, wavs_stretch08),
        "stretch_12x": precompute_mels(frontend, wavs_stretch12),
        "realbg_10db": precompute_mels(frontend, mix_bg_segments(test_wavs, bg_noises, real_bg_names, 10.0, 61185)),
        "realbg_5db": precompute_mels(frontend, mix_bg_segments(test_wavs, bg_noises, real_bg_names, 5.0, 61185)),
        "realbg_0db": precompute_mels(frontend, mix_bg_segments(test_wavs, bg_noises, real_bg_names, 0.0, 61185)),
        "pink_10db": precompute_mels(frontend, mix_bg_segments(test_wavs, bg_noises, ["pink_noise.wav"], 10.0, 61185)),
        "pink_5db": precompute_mels(frontend, mix_bg_segments(test_wavs, bg_noises, ["pink_noise.wav"], 5.0, 61185)),
        "pink_0db": precompute_mels(frontend, mix_bg_segments(test_wavs, bg_noises, ["pink_noise.wav"], 0.0, 61185)),
    }
    del wavs_noise20, wavs_noise10, wavs_noise5, wavs_noise0, wavs_stretch08, wavs_stretch12, test_wavs

    # Reference FP32 non-causal Circle-D16
    ref_ckpt = resolve_checkpoint("D16_09.pt", DEFAULT_WEIGHTS_ROOT, TASK)
    ref_model, ref_info = load_checked_model(ref_ckpt, TASK, test_ds.labels, "cpu")
    fp32_param_bytes = sum(p.numel() * 4 for p in ref_model.parameters())
    fp32_flash_kb = round(fp32_param_bytes / 1024.0, 2)

    branches = [
        ("Branch A (Clean+Speed)", Path("results/kaggle_causal_u/outputs/CausalCircleMatch_D16_gpu_clean_speed.pt"), None),
        ("Branch B (Speed+Noise)", Path("results/kaggle_causal_u/outputs/CausalCircleMatch_D16_gpu_speed_noise.pt"), Path("checkpoints/int8_export/gsc_v2/CausalCircleMatch_D16_branchB_INT8_LUT8.pt")),
        ("Branch C (Speed+White+Pink)", Path("results/kaggle_causal_u/outputs/CausalCircleMatch_D16_gpu_speed_white_pink.pt"), Path("checkpoints/int8_export/gsc_v2/CausalCircleMatch_D16_branchC_INT8_LUT8.pt")),
    ]

    summary = {
        "task": TASK,
        "test_samples": len(test_labels),
        "calibration_samples": 512,
        "fp32_baseline_flash_kb": fp32_flash_kb,
        "paper_table1_d16": PAPER_TABLE_1["gsc_v2"]["D16"],
        "real_bg_files": real_bg_names,
        "locked_final_branch": "Branch C (Speed+White+Pink)",
        "locked_final_mode": "1-stage non-recursive M^(0) (10 epochs) + Causal + Conv-BN Folding + INT8 W8A8 + LUT-8bit",
        "branches": {},
    }

    print("=" * 108)
    print("SCENARIO V — HỢP NHẤT: CAUSAL STREAMING (D16) + CONV-BN FOLDING + INT8 W8A8 + LUT-8BIT (CHỐT NHÁNH C)")
    print("=" * 108)

    for label, ckpt_rel, export_rel in branches:
        ckpt_path = Path(__file__).resolve().parent / ckpt_rel
        if not ckpt_path.is_file():
            print(f"[SKIP] Missing checkpoint: {ckpt_path}")
            continue
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        causal_fp32 = CausalCircleMatch(num_classes=12, width=16)
        state_dict = payload["model"] if "model" in payload else payload.get("state_dict", payload)
        causal_fp32.load_state_dict(state_dict)
        causal_fp32.eval()

        # 1) FP32 Causal baseline (clean + all robustness conditions)
        m_fp32_clean = eval_mels(causal_fp32, clean_mels, test_labels)
        fp32_ext = {k: eval_mels(causal_fp32, m, test_labels) for k, m in extra_mels.items()}
        m_fp32_n10 = fp32_ext["white_10db"]

        # 2) Build Unified QuantizedCausalCircleMatch (LUT-8bit only, FP32 weights first)
        qmodel = QuantizedCausalCircleMatch(causal_fp32, frames=101, lut_bits=8).eval()
        qmodel.set_quant_mode(enabled=False, calibrating=False)
        m_lut_clean = eval_mels(qmodel, clean_mels, test_labels)

        # 3) Calibrate W8A8 on 512 val samples -> Full INT8 + LUT-8bit
        qmodel.set_quant_mode(enabled=True, calibrating=True)
        with torch.inference_mode():
            for cf in cal_feats:
                _ = qmodel(cf)
        qmodel.set_quant_mode(enabled=True, calibrating=False)

        m_int8_clean = eval_mels(qmodel, clean_mels, test_labels)
        int8_ext = {k: eval_mels(qmodel, m, test_labels) for k, m in extra_mels.items()}
        m_int8_n10 = int8_ext["white_10db"]
        m_int8_s08 = int8_ext["stretch_08x"]
        m_int8_s12 = int8_ext["stretch_12x"]

        # 4) Verify causality, streaming chunk exactness & Flash/SRAM
        stream_check = verify_causality_and_streaming(qmodel)
        flash_info = qmodel.export_int8_flash_bytes()
        compression = round(fp32_param_bytes / flash_info["total_flash_bytes"], 2)

        # 5) Export quantized checkpoint if requested
        export_str = None
        if export_rel is not None:
            exp_path = Path(__file__).resolve().parent / export_rel
            exp_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "architecture": "QuantizedCausalCircleMatch",
                    "branch": label,
                    "source_checkpoint": str(ckpt_rel),
                    "quantized_state_dict": qmodel.state_dict(),
                    "flash": flash_info,
                    "streaming_verification": stream_check,
                    "labels": list(test_ds.labels),
                },
                exp_path,
            )
            export_str = str(export_rel)

        res = {
            "checkpoint": str(ckpt_rel),
            "exported_int8_checkpoint": export_str,
            "fp32_causal_clean": m_fp32_clean,
            "fp32_causal_noise10": m_fp32_n10,
            "fp32_causal_robustness": fp32_ext,
            "lut8_only_clean": m_lut_clean,
            "int8_lut8_clean": m_int8_clean,
            "int8_lut8_noise10": m_int8_n10,
            "int8_lut8_stretch08": m_int8_s08,
            "int8_lut8_stretch12": m_int8_s12,
            "int8_lut8_robustness": int8_ext,
            "delta_int8_vs_fp32_causal_pp": round(m_int8_clean["accuracy"] - m_fp32_clean["accuracy"], 2),
            "delta_int8_vs_paper_mean_pp": round(m_int8_clean["accuracy"] - 94.99, 2),
            "flash": flash_info,
            "compression_vs_fp32": compression,
            "streaming_verification": stream_check,
        }
        summary["branches"][label] = res

        print(f"\n[{label}]", flush=True)
        print(f"  Causal FP32           : Clean {m_fp32_clean['accuracy']:.2f}% (FAR {m_fp32_clean['far']:.2f}%) | White 20/10/5/0: {fp32_ext['white_20db']['accuracy']:.2f}/{fp32_ext['white_10db']['accuracy']:.2f}/{fp32_ext['white_5db']['accuracy']:.2f}/{fp32_ext['white_0db']['accuracy']:.2f}%")
        print(f"                          RealBG 10/5/0: {fp32_ext['realbg_10db']['accuracy']:.2f}/{fp32_ext['realbg_5db']['accuracy']:.2f}/{fp32_ext['realbg_0db']['accuracy']:.2f}% | Pink 10/5/0: {fp32_ext['pink_10db']['accuracy']:.2f}/{fp32_ext['pink_5db']['accuracy']:.2f}/{fp32_ext['pink_0db']['accuracy']:.2f}%")
        print(f"  Causal + LUT-8bit     : Clean {m_lut_clean['accuracy']:.2f}% (delta {m_lut_clean['accuracy'] - m_fp32_clean['accuracy']:+.2f} pp)")
        print(f"  Causal + INT8 + LUT8  : Clean {m_int8_clean['accuracy']:.2f}% (FAR {m_int8_clean['far']:.2f}%) | White 20/10/5/0: {int8_ext['white_20db']['accuracy']:.2f}/{int8_ext['white_10db']['accuracy']:.2f}/{int8_ext['white_5db']['accuracy']:.2f}/{int8_ext['white_0db']['accuracy']:.2f}%")
        print(f"                          RealBG 10/5/0: {int8_ext['realbg_10db']['accuracy']:.2f}/{int8_ext['realbg_5db']['accuracy']:.2f}/{int8_ext['realbg_0db']['accuracy']:.2f}% | Pink 10/5/0: {int8_ext['pink_10db']['accuracy']:.2f}/{int8_ext['pink_5db']['accuracy']:.2f}/{int8_ext['pink_0db']['accuracy']:.2f}%")
        print(f"                          Stretch 0.8x/1.2x: {m_int8_s08['accuracy']:.2f}% / {m_int8_s12['accuracy']:.2f}%")
        print(f"  Flash & SRAM          : {fp32_flash_kb:.2f} KB -> {flash_info['total_flash_kb']:.2f} KB ({compression:.2f}x nén, LUT={flash_info['lut_bytes']} B) | State SRAM={stream_check['state_sram_int8_bytes']} B")
        print(f"  Causality & Streaming : future_leakage={stream_check['future_leakage']:.1e} | chunk_max_err={stream_check['streaming_chunk_max_error']:.1e}", flush=True)

    out_path = Path(__file__).resolve().parent / "results/scenario_v_causal_int8_unified.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã lưu kết quả tại: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
