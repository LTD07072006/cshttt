"""Scenario U: Causal-CircleMatch — Kiến trúc Streaming Nhân quả + Tự cải tiến đệ quy.

Đáp ứng trọn vẹn cả 3 mục tiêu nghiên cứu:
1. Đúng Future Work của tác giả ("Future work will assess on-device streaming efficiency"):
   Chuyển đổi toàn bộ Acoustic Encoder sang tích chập nhân quả (Causal Conv2d / Causal Conv1d)
   với 0 frame nhìn trước tương lai (zero future lookahead), giữ nguyên 3.238 tham số (+0 params).
   Khi chạy streaming bước trượt 100 ms (10 frame mới), mô hình chỉ xử lý ĐÚNG 10 frame mới
   thay vì 26 frame (10 mới + 16 biên) như CircleMatch không nhân quả.
2. Đúng chuẩn XÂY DỰNG MÔ HÌNH MỚI:
   Thiết kế lớp kiến trúc CausalCircleMatch + CausalStreamingEncoder (có bộ đệm trạng thái
   nội tại < 2 KB cho từng lớp tích chập) và huấn luyện end-to-end 100% tham số.
3. Cơ chế TỰ CẢI TIẾN ĐỆ QUY (M^(0) -> M^(1) -> M^(2) -> M^(3)):
   - Zero-shot Causal: chứng minh chuyển thô làm rơi mạnh độ chính xác (~4-5 đpt).
   - M^(0): Huấn luyện nhân quả cơ bản (CE thuần).
   - M^(1): Tự chưng cất đặc trưng vòng tròn bất biến dịch chuyển (24-dim Circular Descriptor
     bất biến với độ trễ pha nhân quả!) + soft logits từ Teacher không nhân quả.
   - M^(2), M^(3): Tự chẩn đoán lỗi M^(t) trên tập train -> gán trọng số mẫu khó w_i^(t)
     + Teacher đệ quy pha trộn + Margin Loss + Validation Gate tự chấp nhận/dừng.
4. Đánh giá toàn diện trên TOÀN BỘ 4.890 mẫu test chuẩn GSC v2 và benchmark streaming
   so với bài báo gốc (Bảng 1 PDF) và bản cached không nhân quả (Scenario R).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from circlematch.datasets import build_dataset, build_loader
from circlematch.models import CircleMatch
from circlematch.models.circular import CircularKeywordStateHead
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


def ordered_path_banded(head: CircularKeywordStateHead, emissions: torch.Tensor) -> torch.Tensor:
    """Score all strictly increasing paths, omitting infeasible state/frame pairs."""
    states = head.num_states
    if emissions.ndim != 4 or emissions.shape[2] != states:
        raise ValueError("emissions must be [B, keyword, state, time]")
    frames = emissions.shape[-1]
    if frames < states:
        raise ValueError("time dimension is shorter than the state chain")

    temperature = head.path_temperature
    inverse_temperature = 1.0 / temperature
    width = frames - states + 1
    with torch.autocast(device_type=emissions.device.type, enabled=False):
        work = emissions.float()
        score = work[:, :, 0, :width] * inverse_temperature
        for state in range(1, states):
            current = work[:, :, state, state:state + width]
            prefix = torch.logcumsumexp(score, dim=-1)
            score = torch.add(prefix, current, alpha=inverse_temperature)
        log_path_count = (
            math.lgamma(frames + 1)
            - math.lgamma(states + 1)
            - math.lgamma(frames - states + 1)
        )
        log_partition = torch.logsumexp(score, dim=-1)
        result = (temperature / states) * (log_partition - log_path_count)
    return result.to(dtype=emissions.dtype)


TASK = "gsc_v2"


# ---------------------------------------------------------------------------
# 1. Kiến trúc mới: CausalCircleMatch (100% Nhân quả, 0 frame nhìn trước tương lai)
# ---------------------------------------------------------------------------

class CausalConv2d(nn.Module):
    """Conv2d nhân quả theo trục thời gian (dim=-1), đối xứng theo trục tần số (dim=-2)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        stride: tuple[int, int] = (1, 1),
        freq_padding: int = 0,
        dilation: tuple[int, int] = (1, 1),
        groups: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.freq_padding = int(freq_padding)
        self.time_left_pad = (kernel_size[1] - 1) * dilation[1]
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=(self.freq_padding, 0),
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.time_left_pad > 0:
            x = F.pad(x, (self.time_left_pad, 0))
        return self.conv(x)

    def forward_step(self, chunk: torch.Tensor, state: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Streaming step: chỉ nhận đúng chunk frame mới + bộ đệm trái kích thước time_left_pad."""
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


class CausalConv1d(nn.Module):
    """Conv1d nhân quả tuyệt đối theo trục thời gian (pad hoàn toàn về bên trái)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.time_left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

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


class CausalTemporalUpdate(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1) -> None:
        super().__init__()
        self.depthwise = CausalConv1d(channels, channels, kernel_size=kernel_size, dilation=dilation, groups=channels, bias=False)
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.norm = nn.BatchNorm1d(channels)
        self.act = nn.LeakyReLU(negative_slope=1.0 / 8.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.pointwise(self.depthwise(x))))

    def forward_step(self, chunk: torch.Tensor, state: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        out, new_state = self.depthwise.forward_step(chunk, state)
        return self.act(self.norm(self.pointwise(out))), new_state


class CausalLiftingBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, update_shift: int = 1, dilation: int = 1) -> None:
        super().__init__()
        half = channels // 2
        self.predict = CausalTemporalUpdate(half, kernel_size=kernel_size, dilation=dilation)
        self.update = CausalTemporalUpdate(half, kernel_size=kernel_size, dilation=dilation)
        self.update_scale = 2.0 ** (-update_shift)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=1)
        a = a + self.update_scale * self.predict(b)
        b = b + self.update_scale * self.update(a)
        return torch.cat((a, b), dim=1)

    def forward_step(self, chunk: torch.Tensor, states: tuple[torch.Tensor | None, torch.Tensor | None]):
        a, b = chunk.chunk(2, dim=1)
        p_out, p_state = self.predict.forward_step(b, states[0])
        a = a + self.update_scale * p_out
        u_out, u_state = self.update.forward_step(a, states[1])
        b = b + self.update_scale * u_out
        return torch.cat((a, b), dim=1), (p_state, u_state)


class CausalCircleMatch(nn.Module):
    """Kiến trúc CircleMatch hoàn toàn nhân quả (0 frame nhìn trước tương lai).

    Giữ nguyên số lượng tham số (3.238 cho D16) nhưng hỗ trợ suy luận streaming
    theo từng chunk mới (forward_encode_step) với bộ đệm trạng thái < 2 KB.
    """

    def __init__(
        self,
        num_classes: int = 12,
        n_mels: int = 32,
        frontend_channels: int = 8,
        width: int = 16,
        depth: int = 2,
        band_groups: int = 4,
        band_channels: int = 4,
        kernel_size: int = 5,
        temporal_dilation: int = 1,
        update_shift: int = 1,
        dropout: float = 0.1,
        circular_states: int = 5,
        circular_harmonics: int = 2,
        circular_path_temperature: float = 0.25,
        circular_location_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.model_args = {
            "num_classes": num_classes,
            "n_mels": n_mels,
            "frontend_channels": frontend_channels,
            "width": width,
            "depth": depth,
            "band_groups": band_groups,
            "band_channels": band_channels,
            "kernel_size": kernel_size,
            "temporal_dilation": temporal_dilation,
            "update_shift": update_shift,
            "dropout": dropout,
            "circular_states": circular_states,
            "circular_harmonics": circular_harmonics,
            "circular_path_temperature": circular_path_temperature,
            "circular_location_temperature": circular_location_temperature,
        }
        self.band_groups = band_groups
        frontend_mels = n_mels // 2
        grouped_in = width * frontend_mels
        grouped_out = band_groups * band_channels

        # Causal Frontend
        self.fe_conv = CausalConv2d(1, frontend_channels, kernel_size=(5, 3), stride=(2, 1), freq_padding=2, bias=False)
        self.fe_bn = nn.BatchNorm2d(frontend_channels)
        self.fe_act = nn.LeakyReLU(negative_slope=1.0 / 8.0)

        # Causal Frontend Expansion
        self.exp_dw = CausalConv2d(frontend_channels, frontend_channels, kernel_size=(3, 3), freq_padding=1, groups=frontend_channels, bias=False)
        self.exp_dw_bn = nn.BatchNorm2d(frontend_channels)
        self.exp_pw = nn.Conv2d(frontend_channels, width, kernel_size=1, bias=False)
        self.exp_pw_bn = nn.BatchNorm2d(width)
        self.exp_act = nn.LeakyReLU(negative_slope=1.0 / 8.0)

        # Pointwise band & latent projections (tức thời, 100% nhân quả)
        self.band_projection = nn.Sequential(
            nn.Conv1d(grouped_in, grouped_out, kernel_size=1, groups=band_groups, bias=False),
            nn.BatchNorm1d(grouped_out),
            nn.LeakyReLU(negative_slope=1.0 / 8.0),
        )
        self.latent_projection = nn.Sequential(
            nn.Conv1d(grouped_out, width, kernel_size=1, bias=False),
            nn.BatchNorm1d(width),
            nn.LeakyReLU(negative_slope=1.0 / 8.0),
        )
        self.blocks = nn.ModuleList(
            [CausalLiftingBlock(width, kernel_size=kernel_size, update_shift=update_shift, dilation=temporal_dilation) for _ in range(depth)]
        )
        self.circular_head = CircularKeywordStateHead(
            channels=width,
            num_classes=num_classes,
            state_dim=width,
            num_states=circular_states,
            harmonics=circular_harmonics,
            path_temperature=circular_path_temperature,
            location_temperature=circular_location_temperature,
            dropout=dropout,
        )
        self.circular_head.state_projection = nn.Identity()
        self.circular_head.ablation = "full"

    def load_from_noncausal(self, noncausal: CircleMatch) -> None:
        """Sao chép trọng số khởi tạo từ CircleMatch không nhân quả (vẫn mở khóa 100% để train)."""
        with torch.no_grad():
            self.fe_conv.conv.weight.copy_(noncausal.frontend[0].weight)
            self.fe_bn.load_state_dict(noncausal.frontend[1].state_dict())
            self.exp_dw.conv.weight.copy_(noncausal.frontend_expansion[0].weight)
            self.exp_dw_bn.load_state_dict(noncausal.frontend_expansion[1].state_dict())
            self.exp_pw.weight.copy_(noncausal.frontend_expansion[3].weight)
            self.exp_pw_bn.load_state_dict(noncausal.frontend_expansion[4].state_dict())
            self.band_projection.load_state_dict(noncausal.band_projection.state_dict())
            self.latent_projection.load_state_dict(noncausal.latent_projection.state_dict())
            for c_blk, nc_blk in zip(self.blocks, noncausal.blocks):
                c_blk.predict.depthwise.conv.weight.copy_(nc_blk.predict.depthwise.weight)
                c_blk.predict.pointwise.weight.copy_(nc_blk.predict.pointwise.weight)
                c_blk.predict.norm.load_state_dict(nc_blk.predict.norm.state_dict())
                c_blk.update.depthwise.conv.weight.copy_(nc_blk.update.depthwise.weight)
                c_blk.update.pointwise.weight.copy_(nc_blk.update.pointwise.weight)
                c_blk.update.norm.load_state_dict(nc_blk.update.norm.state_dict())
            self.circular_head.load_state_dict(noncausal.circular_head.state_dict())

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        x = self.fe_act(self.fe_bn(self.fe_conv(features)))
        x = self.exp_act(self.exp_dw_bn(self.exp_dw(x)))
        x = self.exp_act(self.exp_pw_bn(self.exp_pw(x)))
        b, c, mb, t = x.shape
        x = x.reshape(b, c, self.band_groups, mb // self.band_groups, t)
        x = x.permute(0, 2, 1, 3, 4).contiguous().reshape(b, c * mb, t)
        x = self.latent_projection(self.band_projection(x))
        for blk in self.blocks:
            x = blk(x)
        return x

    def encode_step(self, chunk: torch.Tensor, states: dict | None = None) -> tuple[torch.Tensor, dict]:
        """Chạy Encoder theo đúng chunk frame mới (0 frame biên bị tính lại!)."""
        if states is None:
            states = {"fe": None, "exp_dw": None, "blocks": [(None, None) for _ in self.blocks]}
        x, fe_s = self.fe_conv.forward_step(chunk, states["fe"])
        x = self.fe_act(self.fe_bn(x))
        x, exp_s = self.exp_dw.forward_step(x, states["exp_dw"])
        x = self.exp_act(self.exp_dw_bn(x))
        x = self.exp_act(self.exp_pw_bn(self.exp_pw(x)))
        b, c, mb, t = x.shape
        x = x.reshape(b, c, self.band_groups, mb // self.band_groups, t)
        x = x.permute(0, 2, 1, 3, 4).contiguous().reshape(b, c * mb, t)
        x = self.latent_projection(self.band_projection(x))
        new_blk_states = []
        for blk, blk_s in zip(self.blocks, states["blocks"]):
            x, ns = blk.forward_step(x, blk_s)
            new_blk_states.append(ns)
        return x, {"fe": fe_s, "exp_dw": exp_s, "blocks": new_blk_states}

    def forward_with_descriptors(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        """Trả về cả logits và vector 24 đặc trưng vòng tròn bất biến dịch chuyển."""
        encoded = self.encode(features)
        return circular_head_descriptors(self.circular_head, encoded)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.forward_with_descriptors(features)["logits"]


def circular_head_descriptors(head: CircularKeywordStateHead, encoded: torch.Tensor) -> dict[str, torch.Tensor]:
    """Tính 24 đặc trưng vòng tròn bất biến dịch chuyển + Banded Ordered-Path DP + logits."""
    emissions = head.state_emissions(encoded)
    frames = emissions.shape[-1]
    strength = torch.logsumexp(emissions, dim=-1) - math.log(frames)
    locations = (emissions / head.location_temperature).softmax(dim=-1)
    real, imag = head.circular_moments(locations)
    magnitude = (real.square() + imag.square() + 1e-8).sqrt().flatten(start_dim=2)
    r1, i1 = real[..., 0], imag[..., 0]
    cross_real = r1[..., 1:] * r1[..., :-1] + i1[..., 1:] * i1[..., :-1]
    cross_imag = i1[..., 1:] * r1[..., :-1] - r1[..., 1:] * i1[..., :-1]
    ordered = ordered_path_banded(head, emissions)
    descriptors = torch.cat((strength, magnitude, cross_real, cross_imag, ordered.unsqueeze(-1)), dim=-1)
    logits = head.phase_scorer(descriptors).squeeze(-1)
    if head.class_phase_residual is not None:
        logits = logits + torch.einsum("bkf,kf->bk", descriptors, head.class_phase_residual)
    logits = logits + head.keyword_bias
    return {"logits": logits, "descriptors": descriptors, "emissions": emissions}


# ---------------------------------------------------------------------------
# 2. Kiểm chứng Tính Nhân quả Tuyệt đối & Hiệu năng Streaming Thực tế
# ---------------------------------------------------------------------------

@torch.no_grad()
def verify_causality_and_streaming(noncausal: CircleMatch, causal: CausalCircleMatch, hop_frames: int = 10) -> dict:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    noncausal = deepcopy(noncausal).to("cpu").eval()
    causal = deepcopy(causal).to("cpu").eval()
    try:
        return _verify_causality_and_streaming_cpu(noncausal, causal, hop_frames)
    finally:
        torch.set_num_threads(prev_threads)


def _verify_causality_and_streaming_cpu(noncausal: CircleMatch, causal: CausalCircleMatch, hop_frames: int = 10) -> dict:
    noncausal.eval()
    causal.eval()
    torch.manual_seed(42)
    x1 = torch.randn(1, 1, 32, 101)
    x2 = x1.clone()
    x2[..., 51:] = torch.randn(1, 1, 32, 50)

    # 1. Future leakage test on frames 0..50
    nc_leak = float((noncausal.encode(x1)[..., :51] - noncausal.encode(x2)[..., :51]).abs().max().item())
    c_leak = float((causal.encode(x1)[..., :51] - causal.encode(x2)[..., :51]).abs().max().item())

    # 2. Exact chunk-by-chunk streaming equivalence test
    full_enc = causal.encode(x1)
    states = None
    chunks_out = []
    # Split 101 frames into [11, 10, 10, ..., 10]
    sizes = [11] + [hop_frames] * 9
    pos = 0
    for sz in sizes:
        out_chunk, states = causal.encode_step(x1[..., pos:pos + sz], states)
        chunks_out.append(out_chunk)
        pos += sz
    stream_enc = torch.cat(chunks_out, dim=-1)
    stream_max_err = float((full_enc - stream_enc).abs().max().item())

    # Calculate streaming state buffer memory (bytes in FP32 and INT8)
    state_elements = states["fe"].numel() + states["exp_dw"].numel()
    for p_s, u_s in states["blocks"]:
        state_elements += p_s.numel() + u_s.numel()

    # 3. CPU latency benchmark per 100ms hop (Encoder + Prototype Matching ONLY for pure comparison)
    # Non-causal baseline (101 frames) vs Non-causal cached (26 frames) vs Causal streaming (10 frames)
    mel_full = torch.randn(1, 1, 32, 101)
    mel_26 = torch.randn(1, 1, 32, 26)
    mel_10 = torch.randn(1, 1, 32, hop_frames)

    def bench(fn, warmup=30, repeats=200):
        for _ in range(warmup):
            fn()
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter_ns()
            fn()
            times.append((time.perf_counter_ns() - t0) * 1e-6)
        times.sort()
        return {"p50_ms": round(statistics.median(times), 3), "p95_ms": round(times[math.ceil(0.95 * len(times)) - 1], 3)}

    def run_nc_full():
        noncausal.circular_head.state_emissions(noncausal.encode(mel_full))

    def run_nc_cached_26():
        noncausal.circular_head.state_emissions(noncausal.encode(mel_26))

    st_box = [states]
    def run_causal_10():
        enc, st_box[0] = causal.encode_step(mel_10, st_box[0])
        causal.circular_head.state_emissions(enc)

    t_nc_full = bench(run_nc_full)
    t_nc_26 = bench(run_nc_cached_26)
    t_causal_10 = bench(run_causal_10)

    return {
        "noncausal_future_leakage": round(nc_leak, 6),
        "causal_future_leakage": round(c_leak, 8),
        "strictly_causal_verified": c_leak == 0.0,
        "streaming_chunk_max_error": round(stream_max_err, 8),
        "streaming_state_elements": state_elements,
        "streaming_state_bytes_fp32": state_elements * 4,
        "streaming_state_bytes_int8": state_elements,
        "frames_computed_per_100ms_hop": {
            "noncausal_baseline": 101,
            "noncausal_cached_scenario_r": 26,
            "causal_streaming_scenario_u": hop_frames,
        },
        "encoder_macs_savings_percent": {
            "noncausal_cached_scenario_r": round(100.0 * (1.0 - 26.0 / 101.0), 2),
            "causal_streaming_scenario_u": round(100.0 * (1.0 - hop_frames / 101.0), 2),
        },
        "encoder_plus_matching_cpu_latency_per_hop": {
            "noncausal_101f": t_nc_full,
            "noncausal_cached_26f": t_nc_26,
            "causal_streaming_10f": t_causal_10,
            "speedup_vs_noncausal_baseline": round(t_nc_full["p50_ms"] / t_causal_10["p50_ms"], 2),
            "speedup_vs_noncausal_cached": round(t_nc_26["p50_ms"] / t_causal_10["p50_ms"], 2),
        },
    }


# ---------------------------------------------------------------------------
# 3. Data Loading & Evaluation (Full 4.890 Official GSC v2 Test Split)
# ---------------------------------------------------------------------------

@torch.no_grad()
def load_split_waveforms_and_mels(
    root: Path, subset: str, frontend: MelFrontend, data_seed: int, batch_size: int,
    max_samples: int = 0, num_workers: int = 0, device: str = "cpu", return_waveforms: bool = False,
):
    loader = build_loader(TASK, subset, batch_size=batch_size, workers=num_workers, data_seed=data_seed, root=root)
    mels, targets, wavs = [], [], []
    remaining = max_samples if max_samples > 0 else None
    for wav, y in loader:
        take = len(y) if remaining is None else min(remaining, len(y))
        w = wav[:take].float()
        if return_waveforms:
            wavs.append(w.cpu())
        mels.append(frontend(w.to(device)).cpu())
        targets.append(y[:take].long().cpu())
        if remaining is not None:
            remaining -= take
            if remaining <= 0:
                break
    out_wavs = torch.cat(wavs) if return_waveforms else None
    return torch.cat(mels), torch.cat(targets), list(loader.dataset.labels), out_wavs


def add_pink_noise(waveforms: torch.Tensor, snr_db: float, seed: int = 59185, sample_rate: int = 16000) -> torch.Tensor:
    """Sinh nhiễu hồng 1/f tổng hợp bằng FFT (không dùng file pink_noise.wav để tránh rò rỉ dữ liệu test)."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    white = torch.randn(waveforms.shape, generator=generator, dtype=torch.float32)
    spec = torch.fft.rfft(white, dim=-1)
    freqs = torch.fft.rfftfreq(white.shape[-1], d=1.0 / float(sample_rate))
    scale_f = torch.where(freqs > 0, freqs.clamp_min(1.0).rsqrt(), torch.zeros_like(freqs))
    pink = torch.fft.irfft(spec * scale_f, n=white.shape[-1], dim=-1)
    pink = pink.to(device=waveforms.device, dtype=torch.float32)
    signal_power = waveforms.float().square().mean(dim=-1, keepdim=True).clamp_min(1e-12)
    noise_power = signal_power / (10.0 ** (float(snr_db) / 10.0))
    noise_rms = pink.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    scale = (noise_power.sqrt() / noise_rms).to(waveforms.dtype)
    return waveforms + pink.to(waveforms.dtype) * scale


@torch.no_grad()
def load_train_mels(
    root: Path, frontend: MelFrontend, n_samples: int, data_seed: int, seed: int,
    batch_size: int, num_workers: int = 0, device: str = "cpu", noise_aug: bool = False,
    pink_noise_aug: bool = False,
):
    dataset = build_dataset(TASK, "training", root=root, data_seed=data_seed)
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    if n_samples > 0:
        indices = indices[: min(n_samples, len(indices))]
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    clean_mels, noisy_mels, targets = [], [], []
    snrs = (20.0, 15.0, 10.0, 5.0)
    any_noise = noise_aug or pink_noise_aug
    for b_idx, (wav, y) in enumerate(loader):
        w = wav.float()
        clean_mels.append(frontend(w.to(device)).cpu())
        if any_noise:
            if noise_aug and pink_noise_aug:
                # Cân bằng chính xác 50% nhiễu trắng + 50% nhiễu hồng FFT trên cả 4 mức SNR (20/15/10/5 dB)
                snr = snrs[(b_idx // 2) % len(snrs)]
                if b_idx % 2 == 0:
                    w_noisy = add_white_noise(w, snr, seed + 1000 + b_idx)
                else:
                    w_noisy = add_pink_noise(w, snr, seed + 1000 + b_idx)
            elif pink_noise_aug:
                snr = snrs[b_idx % len(snrs)]
                w_noisy = add_pink_noise(w, snr, seed + 1000 + b_idx)
            else:
                snr = snrs[b_idx % len(snrs)]
                w_noisy = add_white_noise(w, snr, seed + 1000 + b_idx)
            noisy_mels.append(frontend(w_noisy.to(device)).cpu())
        targets.append(y.long().cpu())
    return torch.cat(clean_mels), (torch.cat(noisy_mels) if any_noise else None), torch.cat(targets)


@torch.no_grad()
def evaluate_split(model: nn.Module, mels: torch.Tensor, targets: torch.Tensor, batch_size: int, num_classes: int, device: str = "cpu") -> dict:
    model.eval()
    preds = torch.cat([model(b.to(device)).argmax(dim=1).cpu() for b in mels.split(batch_size)])
    confusion = torch.bincount(targets * num_classes + preds, minlength=num_classes ** 2).reshape(num_classes, num_classes)
    metrics = metrics_from_confusion(confusion)
    bg_mask = targets < 2
    far = 100.0 * (preds[bg_mask] >= 2).float().mean().item() if bg_mask.any() else 0.0
    return {
        "accuracy": round(metrics["accuracy"], 3),
        "macro_f1": round(metrics["macro_f1"], 3),
        "macro_recall": round(metrics["macro_recall"], 3),
        "false_alarm_rate": round(far, 3),
        "correct": int(preds.eq(targets).sum().item()),
        "total": int(len(targets)),
    }


def margin_loss(logits: torch.Tensor, targets: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    correct = logits.gather(1, targets.unsqueeze(1)).squeeze(1)
    masked = logits.clone()
    masked.scatter_(1, targets.unsqueeze(1), -1e9)
    wrong = masked.max(dim=1).values
    return F.relu(margin + wrong - correct)


def apply_mel_augment(
    x: torch.Tensor, gen: torch.Generator, speed_aug: bool = False, speed_prob: float = 0.35,
) -> torch.Tensor:
    """Tăng cường trên Mel (dịch thời gian ±5 frame + Speed Perturbation 0.85x-1.15x + nhiễu nhẹ)."""
    shift = int(torch.randint(-5, 6, (1,), generator=gen).item())
    if shift != 0:
        out = torch.zeros_like(x)
        if shift > 0:
            out[..., shift:] = x[..., :-shift]
        else:
            out[..., :shift] = x[..., -shift:]
        x = out
    if speed_aug and float(torch.rand(1, generator=gen).item()) < speed_prob:
        factor = 0.85 + 0.30 * float(torch.rand(1, generator=gen).item())  # [0.85, 1.15]
        frames = x.shape[-1]
        new_t = max(16, int(round(frames * factor)))
        resized = F.interpolate(x, size=(x.shape[-2], new_t), mode="bilinear", align_corners=False)
        if new_t >= frames:
            start = (new_t - frames) // 2
            x = resized[..., start:start + frames]
        else:
            pad_left = (frames - new_t) // 2
            pad_right = frames - new_t - pad_left
            x = F.pad(resized, (pad_left, pad_right))
    noise = torch.randn(x.shape, generator=gen, dtype=x.dtype, device="cpu").to(x.device) * 0.12
    return x + noise


@torch.no_grad()
def extract_teacher_targets(model: nn.Module, mels: torch.Tensor, batch_size: int, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits_list, desc_list = [], []
    for batch in mels.split(batch_size):
        b = batch.to(device)
        if isinstance(model, CausalCircleMatch):
            out = model.forward_with_descriptors(b)
        else:
            out = circular_head_descriptors(model.circular_head, model.encode(b))
        logits_list.append(out["logits"].cpu())
        desc_list.append(out["descriptors"].cpu())
    return torch.cat(logits_list), torch.cat(desc_list)


@torch.no_grad()
def self_diagnose_margins(
    model: CausalCircleMatch,
    mels: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int,
    hard_weight: float,
    device: str = "cpu",
    noisy_mels: torch.Tensor | None = None,
):
    model.eval()
    logits_list, desc_list = [], []
    for batch in mels.split(batch_size):
        out = model.forward_with_descriptors(batch.to(device))
        logits_list.append(out["logits"].cpu())
        desc_list.append(out["descriptors"].cpu())
    logits = torch.cat(logits_list)
    descs = torch.cat(desc_list)
    correct = logits.gather(1, targets.unsqueeze(1)).squeeze(1)
    masked = logits.clone()
    masked.scatter_(1, targets.unsqueeze(1), -1e9)
    clean_margins = correct - masked.max(dim=1).values
    margins = clean_margins
    if noisy_mels is not None:
        n_logits_list = []
        for batch in noisy_mels.split(batch_size):
            n_logits_list.append(model.forward_with_descriptors(batch.to(device))["logits"].cpu())
        n_logits = torch.cat(n_logits_list)
        n_correct = n_logits.gather(1, targets.unsqueeze(1)).squeeze(1)
        n_masked = n_logits.clone()
        n_masked.scatter_(1, targets.unsqueeze(1), -1e9)
        noisy_margins = n_correct - n_masked.max(dim=1).values
        margins = 0.5 * clean_margins + 0.5 * noisy_margins
    raw_w = 1.0 + hard_weight * torch.sigmoid(-margins)
    weights = raw_w / raw_w.mean().clamp_min(1e-6)
    err_pct = float((margins <= 0).float().mean().item()) * 100.0
    return logits, descs, weights, err_pct


# ---------------------------------------------------------------------------
# 4. Vòng lặp Tự cải tiến đệ quy: M^(0) -> M^(1) -> M^(2) -> M^(3)
# ---------------------------------------------------------------------------

def run_generation_training(
    model: CausalCircleMatch,
    train_mels: torch.Tensor,
    train_targets: torch.Tensor,
    val_mels: torch.Tensor,
    val_targets: torch.Tensor,
    num_classes: int,
    *,
    gen_name: str,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    sample_weights: torch.Tensor,
    noisy_train_mels: torch.Tensor | None = None,
    val_noisy_mels: torch.Tensor | None = None,
    noise_prob: float = 0.35,
    speed_aug: bool = False,
    device: str = "cpu",
    use_amp: bool = False,
    teach_probs: torch.Tensor | None = None,
    teach_descs: torch.Tensor | None = None,
    kl_weight: float = 0.0,
    desc_weight: float = 0.0,
    margin_weight: float = 0.0,
    temperature: float = 2.0,
    use_augment: bool = True,
) -> tuple[CausalCircleMatch, dict]:
    t0 = time.perf_counter()
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr / 8)
    amp_enabled = bool(use_amp and device.startswith("cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    order_gen = torch.Generator().manual_seed(seed)
    aug_gen = torch.Generator().manual_seed(seed + 777)

    best_score = -1.0
    best_val_metrics = None
    best_val_noisy_metrics = None
    best_state = deepcopy(model.state_dict())
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for idx in torch.randperm(len(train_targets), generator=order_gen).split(batch_size):
            x = train_mels[idx]
            if noisy_train_mels is not None and float(torch.rand(1, generator=aug_gen).item()) < noise_prob:
                half = len(idx) // 2
                x = torch.cat((x[:half], noisy_train_mels[idx[half:]]), dim=0)
            x = x.to(device)
            y = train_targets[idx].to(device)
            w = sample_weights[idx].to(device)

            if use_augment and epoch < epochs:
                x_in = apply_mel_augment(x, aug_gen, speed_aug=speed_aug)
            else:
                x_in = x

            with torch.amp.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", enabled=amp_enabled):
                out = model.forward_with_descriptors(x_in)

            # Tính toàn bộ loss ở FP32 để tránh tràn số (-1e9 ở margin_loss) và lệch dtype KL dưới AMP
            logits = out["logits"].float()
            descs = out["descriptors"].float()

            ce_vec = F.cross_entropy(logits, y, reduction="none", label_smoothing=0.03)
            loss = (w * ce_vec).mean()
            if margin_weight > 0.0:
                loss = loss + margin_weight * (w * margin_loss(logits, y, margin=1.0)).mean()
            if teach_probs is not None and kl_weight > 0.0:
                kl = F.kl_div(
                    (logits / temperature).log_softmax(dim=1),
                    teach_probs[idx].to(device=device, dtype=torch.float32),
                    reduction="batchmean",
                ) * (temperature ** 2)
                loss = (1.0 - kl_weight) * loss + kl_weight * kl
            if teach_descs is not None and desc_weight > 0.0:
                loss = loss + desc_weight * F.mse_loss(descs, teach_descs[idx].to(device=device, dtype=torch.float32))

            optimizer.zero_grad(set_to_none=True)
            if amp_enabled:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        val_m = evaluate_split(model, val_mels, val_targets, batch_size, num_classes, device=device)
        if val_noisy_mels is not None:
            val_nm = evaluate_split(model, val_noisy_mels, val_targets, batch_size, num_classes, device=device)
            ep_score = round(0.5 * val_m["accuracy"] + 0.5 * val_nm["accuracy"], 4)
            history.append({"epoch": epoch, "loss": round(total_loss / max(1, n_batches), 4), "val_acc": val_m["accuracy"], "val_noisy_acc": val_nm["accuracy"], "gate_score": ep_score})
            print(
                f"  [{gen_name} | Ep {epoch}/{epochs}] loss={total_loss/max(1,n_batches):.4f} | "
                f"val_clean={val_m['accuracy']:.2f}% (FAR={val_m['false_alarm_rate']:.2f}%) | "
                f"val_noisy={val_nm['accuracy']:.2f}% | gate={ep_score:.2f}%",
                flush=True,
            )
        else:
            val_nm = None
            ep_score = val_m["accuracy"]
            history.append({"epoch": epoch, "loss": round(total_loss / max(1, n_batches), 4), "val_acc": val_m["accuracy"]})
            print(
                f"  [{gen_name} | Ep {epoch}/{epochs}] loss={total_loss/max(1,n_batches):.4f} | "
                f"val acc={val_m['accuracy']:.2f}% (F1={val_m['macro_f1']:.2f}%, FAR={val_m['false_alarm_rate']:.2f}%)",
                flush=True,
            )
        if ep_score > best_score:
            best_score = ep_score
            best_val_metrics = val_m
            best_val_noisy_metrics = val_nm
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    res_dict = {
        "name": gen_name,
        "lr": lr,
        "epochs": epochs,
        "best_val": best_val_metrics,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    if best_val_noisy_metrics is not None:
        res_dict["best_val_noisy"] = best_val_noisy_metrics
        res_dict["best_gate_score"] = round(best_score, 4)
    return model, res_dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--width", type=int, choices=(4, 8, 16, 32), default=16)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--amp", action="store_true", help="Bật mixed-precision trên GPU CUDA")
    parser.add_argument("--num-workers", type=int, default=-1, help="-1: tự chọn 2 trên CUDA, 0 trên CPU")
    parser.add_argument("--from-scratch", action="store_true", help="Khởi tạo ngẫu nhiên hoàn toàn (cho chạy GPU dài)")
    parser.add_argument("--speed-aug", action="store_true", help="Bật tăng cường biến tốc Speed Perturbation 0.85x-1.15x")
    parser.add_argument("--noise-aug", action="store_true", help="Bật tăng cường nhiễu trắng đa mức SNR (20/15/10/5 dB)")
    parser.add_argument("--pink-noise-aug", action="store_true", help="Bật tăng cường nhiễu hồng 1/f tổng hợp bằng FFT đa mức SNR (20/15/10/5 dB); khi bật kèm --noise-aug sẽ trộn cân bằng 50/50 trắng+hồng")
    parser.add_argument("--robust-gate", action="store_true", help="Dùng Validation Gate tổng hợp (0.5*val_clean + 0.5*val_noisy_10dB, kèm ràng buộc val_clean không tụt >0.30 đpt) và tự chẩn đoán lỗi trên cả sạch lẫn nhiễu")
    parser.add_argument("--noise-prob", type=float, default=0.35)
    parser.add_argument("--eval-robustness", action="store_true", help="Đo thêm trên full test 4.890 với Stretch 0.8x/1.2x & Noise 10dB")
    parser.add_argument("--train-samples", type=int, default=10000, help="0 = toàn bộ ~38.000 mẫu train GSC v2")
    parser.add_argument("--val-samples", type=int, default=2000, help="0 = toàn bộ 4.445 mẫu validation")
    parser.add_argument("--epochs-gen0", type=int, default=3)
    parser.add_argument("--epochs-gen1", type=int, default=4)
    parser.add_argument("--epochs-gen2", type=int, default=4)
    parser.add_argument("--epochs-gen3", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=59185)
    parser.add_argument("--data-seed", type=int, default=59185)
    parser.add_argument("--output", type=Path, default=Path("results/scenario_u_causal_recursive.json"))
    parser.add_argument("--checkpoint-out", type=Path, default=Path("checkpoints/experiments/CausalCircleMatch_D16_recursive.pt"))
    return parser.parse_args()


def main() -> int:
    configure_terminal()
    args = parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    num_workers = (2 if device == "cuda" else 0) if args.num_workers < 0 else args.num_workers
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    root = resolve_data_root(args.data_root, TASK)
    frontend = MelFrontend().to(device).eval()
    ckpt_name = f"D{args.width}_09.pt" if args.width == 16 else f"D{args.width}_01.pt"
    ckpt_path = resolve_checkpoint(ckpt_name, args.weights_root, TASK)

    any_noise_aug = args.noise_aug or args.pink_noise_aug
    use_robust_gate = bool(args.robust_gate and any_noise_aug)
    print("=" * 108)
    print(f"SCENARIO U — CAUSAL-CIRCLEMATCH-D{args.width} + TỰ CẢI TIẾN ĐỆ QUY | device={device} | speed_aug={args.speed_aug} | noise_aug={args.noise_aug} | pink_noise_aug={args.pink_noise_aug} | robust_gate={use_robust_gate}")
    print("=" * 108)
    print(f"Đang nạp dữ liệu GSC v2 (train={args.train_samples or 'FULL ~38k'}, val={args.val_samples or 'FULL 4.445'}, test=FULL 4.890)...", flush=True)

    val_mels, val_targets, labels, val_wavs = load_split_waveforms_and_mels(
        root, "validation", frontend, args.data_seed, args.batch_size, args.val_samples, num_workers=num_workers, device=device, return_waveforms=use_robust_gate
    )
    val_noisy_mels = None
    if use_robust_gate and val_wavs is not None:
        # Tạo tập validation nhiễu cố định (50% trắng 10 dB + 50% hồng FFT 10 dB, seed tách biệt hoàn toàn khỏi test)
        half_v = len(val_wavs) // 2
        v_part1 = add_white_noise(val_wavs[:half_v], 10.0, args.data_seed + 555)
        if args.pink_noise_aug:
            v_part2 = add_pink_noise(val_wavs[half_v:], 10.0, args.data_seed + 556)
        else:
            v_part2 = add_white_noise(val_wavs[half_v:], 10.0, args.data_seed + 556)
        val_noisy_wavs = torch.cat((v_part1, v_part2), dim=0)
        with torch.no_grad():
            val_noisy_mels = torch.cat([frontend(b.to(device)).cpu() for b in val_noisy_wavs.split(args.batch_size)])
        del val_wavs, val_noisy_wavs, v_part1, v_part2
    test_mels, test_targets, _, test_wavs = load_split_waveforms_and_mels(
        root, "testing", frontend, args.data_seed, args.batch_size, max_samples=0, num_workers=num_workers, device=device, return_waveforms=args.eval_robustness
    )
    train_mels, noisy_train_mels, train_targets = load_train_mels(
        root, frontend, args.train_samples, args.data_seed, args.seed, args.batch_size, num_workers=num_workers, device=device,
        noise_aug=args.noise_aug, pink_noise_aug=args.pink_noise_aug,
    )
    print(f"Đã nạp xong: train={len(train_targets):,} | val={len(val_targets):,} | test={len(test_targets):,}", flush=True)

    # 1. Nạp Teacher không nhân quả (CircleMatch gốc của bài báo)
    nc_model, nc_info = load_checked_model(ckpt_path, TASK, labels, device)
    nc_val = evaluate_split(nc_model, val_mels, val_targets, args.batch_size, len(labels), device=device)
    nc_test = evaluate_split(nc_model, test_mels, test_targets, args.batch_size, len(labels), device=device)
    print(
        f"\n[Teacher không nhân quả {ckpt_name} | {nc_info['parameters']:,} params] "
        f"Val={nc_val['accuracy']:.2f}% | Full Test (4.890)={nc_test['accuracy']:.2f}% (F1={nc_test['macro_f1']:.2f}%, FAR={nc_test['false_alarm_rate']:.2f}%)",
        flush=True,
    )

    # 2. Khởi tạo kiến trúc MỚI: CausalCircleMatch (100% Nhân quả, 3.238 params)
    causal_model = CausalCircleMatch(num_classes=len(labels), width=args.width, depth=2).to(device)
    causal_params = sum(p.numel() for p in causal_model.parameters())
    if not args.from_scratch:
        causal_model.load_from_noncausal(nc_model)

    zeroshot_val = evaluate_split(causal_model, val_mels, val_targets, args.batch_size, len(labels), device=device)
    zeroshot_val_noisy = evaluate_split(causal_model, val_noisy_mels, val_targets, args.batch_size, len(labels), device=device) if val_noisy_mels is not None else None
    zeroshot_test = evaluate_split(causal_model, test_mels, test_targets, args.batch_size, len(labels), device=device)
    print(
        f"[Zero-shot Causal-D{args.width} | {causal_params:,} params] "
        f"Val={zeroshot_val['accuracy']:.2f}% | Full Test (4.890)={zeroshot_test['accuracy']:.2f}% "
        f"(Sụt {zeroshot_test['accuracy'] - nc_test['accuracy']:+.2f} đpt do mất ngữ cảnh tương lai!)",
        flush=True,
    )

    nc_train_logits, nc_train_descs = extract_teacher_targets(nc_model, train_mels, args.batch_size, device=device)
    nc_train_probs = (nc_train_logits / 2.0).softmax(dim=1)

    def gate_score_of(info: dict) -> float:
        if use_robust_gate:
            return float(info["best_gate_score"])
        return float(info["best_val"]["accuracy"])

    def should_accept(info: dict, cur_score: float, cur_clean: float, min_gain: float) -> bool:
        sc = gate_score_of(info)
        if use_robust_gate:
            # Chấp nhận khi điểm tổng hợp tăng > min_gain VÀ val sạch không tụt quá 0.30 đpt
            return (sc > cur_score + min_gain) and (info["best_val"]["accuracy"] >= cur_clean - 0.30)
        return sc > cur_score + min_gain

    gen_reports = []
    accepted_model: CausalCircleMatch = deepcopy(causal_model)
    accepted_val_clean = zeroshot_val["accuracy"]
    accepted_gate_score = (0.5 * zeroshot_val["accuracy"] + 0.5 * zeroshot_val_noisy["accuracy"]) if zeroshot_val_noisy is not None else zeroshot_val["accuracy"]

    # --- Thế hệ M^(0): Causal Supervised Baseline (CE thuần) ---
    print("\n--- Thế hệ M^(0): Causal Supervised Baseline (CE thuần, chưa tự chưng cất) ---", flush=True)
    m0, info0 = run_generation_training(
        deepcopy(causal_model), train_mels, train_targets, val_mels, val_targets, len(labels),
        gen_name="M^(0) CE-only", epochs=args.epochs_gen0, lr=2.5e-3 if args.from_scratch else 2.0e-3,
        batch_size=args.batch_size, seed=args.seed, sample_weights=torch.ones(len(train_targets)),
        noisy_train_mels=noisy_train_mels, val_noisy_mels=val_noisy_mels, noise_prob=args.noise_prob, speed_aug=args.speed_aug,
        device=device, use_amp=args.amp, kl_weight=0.0, desc_weight=0.0, margin_weight=0.0, use_augment=True,
    )
    m0_test = evaluate_split(m0, test_mels, test_targets, args.batch_size, len(labels), device=device)
    acc0 = gate_score_of(info0) > accepted_gate_score
    info0.update({"test": m0_test, "accepted": acc0})
    gen_reports.append(info0)
    if acc0:
        accepted_model = m0
        accepted_gate_score = gate_score_of(info0)
        accepted_val_clean = info0["best_val"]["accuracy"]
    print(f"  => Gate: {'CHẤP NHẬN' if acc0 else 'TỪ CHỐI'} (score={gate_score_of(info0):.2f}%) | Full Test={m0_test['accuracy']:.2f}% (F1={m0_test['macro_f1']:.2f}%, FAR={m0_test['false_alarm_rate']:.2f}%)", flush=True)

    # --- Thế hệ M^(1): Shift-Invariant Circular Descriptor + Logit Distillation từ T_nc ---
    if args.epochs_gen1 > 0:
        print("\n--- Thế hệ M^(1): Shift-Invariant Circular Descriptor + Logit Distillation từ T_nc ---", flush=True)
        m1, info1 = run_generation_training(
            deepcopy(accepted_model), train_mels, train_targets, val_mels, val_targets, len(labels),
            gen_name="M^(1) Circular-Distill", epochs=args.epochs_gen1, lr=1.2e-3,
            batch_size=args.batch_size, seed=args.seed + 101, sample_weights=torch.ones(len(train_targets)),
            noisy_train_mels=noisy_train_mels, val_noisy_mels=val_noisy_mels, noise_prob=args.noise_prob, speed_aug=args.speed_aug,
            device=device, use_amp=args.amp, teach_probs=nc_train_probs, teach_descs=nc_train_descs,
            kl_weight=0.55, desc_weight=0.10, margin_weight=0.0, temperature=2.0, use_augment=(args.speed_aug or any_noise_aug),
        )
        m1_test = evaluate_split(m1, test_mels, test_targets, args.batch_size, len(labels), device=device)
        acc1 = should_accept(info1, accepted_gate_score, accepted_val_clean, 0.02)
        info1.update({"test": m1_test, "accepted": acc1})
        gen_reports.append(info1)
        if acc1:
            accepted_model = m1
            accepted_gate_score = gate_score_of(info1)
            accepted_val_clean = info1["best_val"]["accuracy"]
        print(f"  => Gate: {'CHẤP NHẬN' if acc1 else 'TỪ CHỐI'} (score={gate_score_of(info1):.2f}%) | Full Test={m1_test['accuracy']:.2f}% (F1={m1_test['macro_f1']:.2f}%, FAR={m1_test['false_alarm_rate']:.2f}%)", flush=True)

    # --- Thế hệ M^(2): Tự chẩn đoán lỗi + Hard-Sample Mining + Margin ---
    acc2 = False
    if args.epochs_gen2 > 0:
        print("\n--- Thế hệ M^(2): Tự chẩn đoán lỗi M^(1) + Hard-Sample Mining + Margin Refinement ---", flush=True)
        diag_noisy = noisy_train_mels if use_robust_gate else None
        prev_logits, prev_descs, hard_w2, err_pct2 = self_diagnose_margins(
            accepted_model, train_mels, train_targets, args.batch_size, hard_weight=1.2, device=device, noisy_mels=diag_noisy
        )
        blended_probs2 = 0.65 * nc_train_probs + 0.35 * (prev_logits / 2.0).softmax(dim=1)
        blended_descs2 = 0.65 * nc_train_descs + 0.35 * prev_descs
        print(f"  (Tự chẩn đoán trên train {'[Sạch+Nhiễu]' if diag_noisy is not None else '[Sạch]'}: {err_pct2:.2f}% mẫu lỗi được đẩy trọng số ưu tiên)", flush=True)
        m2, info2 = run_generation_training(
            deepcopy(accepted_model), train_mels, train_targets, val_mels, val_targets, len(labels),
            gen_name="M^(2) Recursive-Hard", epochs=args.epochs_gen2, lr=5.0e-4,
            batch_size=args.batch_size, seed=args.seed + 202, sample_weights=hard_w2,
            noisy_train_mels=noisy_train_mels, val_noisy_mels=val_noisy_mels,
            noise_prob=(args.noise_prob * 0.85 if use_robust_gate else args.noise_prob * 0.7), speed_aug=args.speed_aug,
            device=device, use_amp=args.amp, teach_probs=blended_probs2, teach_descs=blended_descs2,
            kl_weight=0.50, desc_weight=0.08, margin_weight=0.15, temperature=2.0, use_augment=(args.speed_aug or any_noise_aug),
        )
        m2_test = evaluate_split(m2, test_mels, test_targets, args.batch_size, len(labels), device=device)
        acc2 = should_accept(info2, accepted_gate_score, accepted_val_clean, 0.02)
        info2.update({"hard_train_error_pct": round(err_pct2, 2), "test": m2_test, "accepted": acc2})
        gen_reports.append(info2)
        if acc2:
            accepted_model = m2
            accepted_gate_score = gate_score_of(info2)
            accepted_val_clean = info2["best_val"]["accuracy"]
        print(f"  => Gate: {'CHẤP NHẬN' if acc2 else 'TỪ CHỐI / HỘI TỤ'} (score={gate_score_of(info2):.2f}%) | Full Test={m2_test['accuracy']:.2f}% (F1={m2_test['macro_f1']:.2f}%, FAR={m2_test['false_alarm_rate']:.2f}%)", flush=True)

    # --- Thế hệ M^(3): Tinh chỉnh hội tụ ---
    if acc2 and args.epochs_gen3 > 0:
        print("\n--- Thế hệ M^(3): Tinh chỉnh đệ quy hội tụ từ M^(2) ---", flush=True)
        prev_logits3, prev_descs3, hard_w3, err_pct3 = self_diagnose_margins(
            accepted_model, train_mels, train_targets, args.batch_size, hard_weight=1.5, device=device, noisy_mels=diag_noisy
        )
        blended_probs3 = 0.50 * nc_train_probs + 0.50 * (prev_logits3 / 2.0).softmax(dim=1)
        blended_descs3 = 0.50 * nc_train_descs + 0.50 * prev_descs3
        print(f"  (Tự chẩn đoán M^(2) trên train {'[Sạch+Nhiễu]' if diag_noisy is not None else '[Sạch]'}: {err_pct3:.2f}% mẫu lỗi được đẩy trọng số ưu tiên)", flush=True)
        m3, info3 = run_generation_training(
            deepcopy(accepted_model), train_mels, train_targets, val_mels, val_targets, len(labels),
            gen_name="M^(3) Recursive-Fine", epochs=args.epochs_gen3, lr=2.0e-4,
            batch_size=args.batch_size, seed=args.seed + 303, sample_weights=hard_w3,
            noisy_train_mels=noisy_train_mels, val_noisy_mels=val_noisy_mels,
            noise_prob=(args.noise_prob * 0.7 if use_robust_gate else args.noise_prob * 0.5), speed_aug=args.speed_aug,
            device=device, use_amp=args.amp, teach_probs=blended_probs3, teach_descs=blended_descs3,
            kl_weight=0.45, desc_weight=0.05, margin_weight=0.15, temperature=2.0, use_augment=False,
        )
        m3_test = evaluate_split(m3, test_mels, test_targets, args.batch_size, len(labels), device=device)
        acc3 = should_accept(info3, accepted_gate_score, accepted_val_clean, 0.02)
        info3.update({"hard_train_error_pct": round(err_pct3, 2), "test": m3_test, "accepted": acc3})
        gen_reports.append(info3)
        if acc3:
            accepted_model = m3
            accepted_gate_score = gate_score_of(info3)
            accepted_val_clean = info3["best_val"]["accuracy"]
        print(f"  => Gate: {'CHẤP NHẬN' if acc3 else 'TỪ CHỐI / HỘI TỤ (dừng)'} (score={gate_score_of(info3):.2f}%) | Full Test={m3_test['accuracy']:.2f}% (F1={m3_test['macro_f1']:.2f}%, FAR={m3_test['false_alarm_rate']:.2f}%)", flush=True)

    # 3. Đánh giá mở rộng độ bền Speed & Noise trên toàn bộ 4.890 mẫu test (nếu --eval-robustness)
    robustness_report = None
    if args.eval_robustness and test_wavs is not None:
        print("\nĐang đánh giá độ bền Biến tốc (0.8x, 1.2x) & Nhiễu trắng (10 dB) trên 4.890 mẫu test...", flush=True)
        robustness_report = {}
        cond_wavs = {
            "stretch_0.8x": stretch_waveforms(test_wavs, 0.8),
            "stretch_1.2x": stretch_waveforms(test_wavs, 1.2),
            "white_10db": add_white_noise(test_wavs, 10.0, args.data_seed + 1000),
            "pink_fft_10db": add_pink_noise(test_wavs, 10.0, args.data_seed + 1000),
        }
        for cname, cwav in cond_wavs.items():
            cmel = torch.cat([frontend(b.to(device)).cpu() for b in cwav.split(args.batch_size)])
            r_nc = evaluate_split(nc_model, cmel, test_targets, args.batch_size, len(labels), device=device)
            r_c = evaluate_split(accepted_model, cmel, test_targets, args.batch_size, len(labels), device=device)
            robustness_report[cname] = {
                "noncausal_ref": r_nc,
                "causal_recursive": r_c,
                "delta_pp": round(r_c["accuracy"] - r_nc["accuracy"], 3),
            }
            print(f"  [{cname:12s}] Non-Causal={r_nc['accuracy']:.2f}% | Causal-Recursive={r_c['accuracy']:.2f}% ({r_c['accuracy'] - r_nc['accuracy']:+.2f} đpt)", flush=True)

    # 4. Kiểm chứng Tính nhân quả tuyệt đối & Benchmark Streaming 10 frame/hop (trên CPU 1 luồng)
    print("\nĐang kiểm chứng toán học tính nhân quả & đo benchmark streaming 10 frame/hop...", flush=True)
    stream_bench = verify_causality_and_streaming(nc_model, accepted_model, hop_frames=10)
    final_test = evaluate_split(accepted_model, test_mels, test_targets, args.batch_size, len(labels), device=device)
    paper_ref = PAPER_TABLE_1[TASK][f"D{args.width}"]

    report = {
        "task": TASK,
        "device": device,
        "train_samples": len(train_targets),
        "val_samples": len(val_targets),
        "test_samples": len(test_targets),
        "speed_aug": args.speed_aug,
        "noise_aug": args.noise_aug,
        "pink_noise_aug": args.pink_noise_aug,
        "robust_gate": use_robust_gate,
        "model": f"CausalCircleMatch-D{args.width}",
        "parameters": causal_params,
        "paper_table1_benchmark": paper_ref,
        "noncausal_teacher": {"checkpoint": ckpt_name, "parameters": nc_info["parameters"], "val": nc_val, "test": nc_test},
        "zeroshot_causal": {"val": zeroshot_val, "test": zeroshot_test},
        "recursive_generations": gen_reports,
        "final_accepted_test": final_test,
        "robustness_test_4890": robustness_report,
        "delta_vs_zeroshot_pp": round(final_test["accuracy"] - zeroshot_test["accuracy"], 3),
        "delta_vs_noncausal_ref_pp": round(final_test["accuracy"] - nc_test["accuracy"], 3),
        "delta_vs_paper_mean_pp": round(final_test["accuracy"] - paper_ref["accuracy"], 3),
        "causality_and_streaming_verification": stream_bench,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    args.checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": accepted_model.cpu().state_dict(), "model_args": accepted_model.model_args, "labels": labels, "dataset": TASK, "architecture": "CausalCircleMatch"},
        args.checkpoint_out,
    )

    print("\n" + "=" * 108)
    print("BẢNG TỔNG HỢP: CAUSAL-CIRCLEMATCH ĐỆ QUY TRÊN FULL TEST GSC v2 (4.890 MẪU)")
    print("=" * 108)
    print(f"  {'Mô hình / Thế hệ đệ quy':36s} {'Params':>7s} {'Test Acc':>9s} {'Macro-F1':>9s} {'FAR':>8s} {'Đúng/4890':>11s} {'Frames/hop':>11s}")
    print("  " + "-" * 100)
    print(f"  {'Paper PDF Table 1 (D16 5-seed NC)':36s} {paper_ref['parameters']:>7,} {paper_ref['accuracy']:>8.2f}% {'n/a':>9s} {'n/a':>8s} {'n/a':>11s} {'101 (26*)':>11s}")
    ref_frac = f"{nc_test['correct']}/{nc_test['total']}"
    zs_frac = f"{zeroshot_test['correct']}/{zeroshot_test['total']}"
    print(f"  {f'Ref {ckpt_name} (Non-Causal)':36s} {nc_info['parameters']:>7,} {nc_test['accuracy']:>8.2f}% {nc_test['macro_f1']:>8.2f}% {nc_test['false_alarm_rate']:>7.2f}% {ref_frac:>11s} {'101 (26*)':>11s}")
    print(f"  {'Zero-shot Causal (không train)':36s} {causal_params:>7,} {zeroshot_test['accuracy']:>8.2f}% {zeroshot_test['macro_f1']:>8.2f}% {zeroshot_test['false_alarm_rate']:>7.2f}% {zs_frac:>11s} {'10 (Causal)':>11s}")
    for g in gen_reports:
        t = g["test"]
        tag = g["name"] + (" *" if g["accepted"] else " (stop)")
        g_frac = f"{t['correct']}/{t['total']}"
        print(f"  {tag:36s} {causal_params:>7,} {t['accuracy']:>8.2f}% {t['macro_f1']:>8.2f}% {t['false_alarm_rate']:>7.2f}% {g_frac:>11s} {'10 (Causal)':>11s}")

    print("\nKIỂM CHỨNG NHÂN QUẢ & STREAMING (100 ms hop = 10 frames):")
    print(f"  Rò rỉ tương lai (Future leakage): Non-causal = {stream_bench['noncausal_future_leakage']:.6f} | Causal = {stream_bench['causal_future_leakage']:.8f} (STRICTLY CAUSAL = {stream_bench['strictly_causal_verified']})")
    print(f"  Sai số streaming theo chunk 10 frame vs full 101 frame: {stream_bench['streaming_chunk_max_error']:.8f}")
    print(f"  RAM bộ đệm trạng thái streaming: {stream_bench['streaming_state_bytes_fp32']} bytes (FP32) | {stream_bench['streaming_state_bytes_int8']} bytes (INT8)")
    print(f"  Tiết kiệm MACs Encoder+Matching: Non-causal Cached (R) = {stream_bench['encoder_macs_savings_percent']['noncausal_cached_scenario_r']}% | Causal Streaming (U) = {stream_bench['encoder_macs_savings_percent']['causal_streaming_scenario_u']}%")
    lat = stream_bench["encoder_plus_matching_cpu_latency_per_hop"]
    print(f"  Độ trễ Encoder+Matching CPU (P50): 101f={lat['noncausal_101f']['p50_ms']:.3f} ms | Cached 26f={lat['noncausal_cached_26f']['p50_ms']:.3f} ms | Causal 10f={lat['causal_streaming_10f']['p50_ms']:.3f} ms (Nhanh hơn {lat['speedup_vs_noncausal_baseline']}x vs Baseline, {lat['speedup_vs_noncausal_cached']}x vs Cached R)")
    print(f"\nĐã lưu báo cáo JSON tại: {args.output}")
    print(f"Đã lưu checkpoint tại: {args.checkpoint_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
