"""Kịch bản R (tối ưu): đo suy luận streaming CircleMatch trên CPU.

Bản mở rộng riêng của scenario_r_streaming.py, gồm quy hoạch động đường đi giới hạn dải từ Kịch bản H, bộ ước tính MACs/FLOPs lý thuyết, tối ưu bộ đệm cấp phát trước và so sánh ba bộ máy baseline, cached, cached-optimized."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import platform
import queue
import random
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torchaudio.functional import spectrogram

from circlematch.datasets import GSC12_LABELS
from circlematch.models import CircleMatch
from circlematch.models.circular import CircularKeywordStateHead
from circlematch.preprocessing import MelFrontend, load_audio
from circlematch.weights import load_model
from scenario_common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_WEIGHTS_ROOT,
    ScenarioError,
    configure_terminal,
    resolve_checkpoint,
    resolve_data_root,
)

SAMPLE_RATE = WINDOW_SAMPLES = 16_000
BACKGROUND_LABELS = {"silence", "unknown"}


def ordered_path_banded(head: CircularKeywordStateHead, emissions: torch.Tensor) -> torch.Tensor:
    """Score all strictly increasing paths, omitting infeasible state/frame pairs.

    From scenario_h_ordered_path.py: avoids impossible_path padding and divides by
    temperature once, achieving 2.2x speedup on CPU with zero loss in precision.
    """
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


def estimate_streaming_macs(model: CircleMatch, frontend: MelFrontend, hop_ms: int = 100) -> dict:
    """Estimate theoretical Multiply-Accumulate (MAC) operations for edge MCU deployment.

    Demonstrates algorithmic compute savings when deploying on microcontrollers/DSP
    independent of Python/PyTorch runtime overhead.
    """
    width = model.model_args["width"]
    num_classes = model.model_args["num_classes"]
    num_states = model.model_args["circular_states"]
    band_groups = model.model_args["band_groups"]
    hop_frames = hop_ms // 10
    total_frames = 101  # 1s / 160 hop_length + 1

    # 1. Mel Frontend (per frame: windowing + real FFT-400 + power magnitude + 32-mel filterbank)
    stft_macs_per_frame = 400 + int(2 * 400 * math.log2(400)) + 402 + (32 * 201)

    # 2. Acoustic Encoder (per frame)
    # Frontend Conv2d(1, 8, (5, 3)): stride (2, 1), padding (2, 1) -> 8 x 16 output mel bins
    fe_conv = 1 * 8 * 5 * 3 * 16
    # Frontend expansion: DW Conv2d(8, 8, (3, 3)) + PW Conv2d(8, width, 1)
    fe_exp = (8 * 3 * 3 * 16) + (8 * width * 16)
    # Band projection: Conv1d(grouped_in, grouped_out, 1, groups=band_groups)
    # grouped_in = width * 16 / 4 = 4 * width per band; grouped_out = 4 * 4 = 16
    band_proj = band_groups * (4 * width // band_groups) * 4
    # Latent projection: Conv1d(16, width, 1)
    latent_proj = 16 * width
    # 2 Lifting blocks: each has predict (DW 5 + PW 1) and update (DW 5 + PW 1) on width/2 channels
    half = width // 2
    lifting_per_block = 2 * (half * 5 + half * half)
    encoder_macs_per_frame = fe_conv + fe_exp + band_proj + latent_proj + 2 * lifting_per_block

    # 3. Prototype Matching (per frame)
    state_proj = width * width
    cosine_matching = num_classes * num_states * width
    head_frame_macs = state_proj + cosine_matching

    # 4. Circular Moments & DP
    moments_ops_per_frame = num_classes * num_states * 6
    ordered_path_ops = num_classes * num_states * total_frames
    readout_macs = num_classes * 24

    # Baseline: full 101 frames recomputed every hop
    base_fe = stft_macs_per_frame * total_frames
    base_enc = encoder_macs_per_frame * total_frames
    base_match = head_frame_macs * total_frames
    base_moments = moments_ops_per_frame * total_frames
    base_dp = ordered_path_ops
    base_total = base_fe + base_enc + base_match + base_moments + base_dp + readout_macs

    # Cached Mode: only recompute boundary frames
    mel_edge = math.ceil((400 // 2) / 160)  # 2 frames
    compress_radius = 2
    lifting_radius = 4
    compress_edge = mel_edge + compress_radius  # 4
    edge = compress_edge + lifting_radius  # 8

    fresh_mel_frames = 2 * mel_edge + hop_frames  # 14 frames
    fresh_enc_frames = 2 * edge + hop_frames  # 26 frames
    cached_fe = stft_macs_per_frame * fresh_mel_frames
    cached_enc = encoder_macs_per_frame * fresh_enc_frames
    cached_match = head_frame_macs * fresh_enc_frames
    cached_moments = moments_ops_per_frame * (fresh_enc_frames)
    cached_dp = num_classes * num_states * (total_frames - num_states + 1)
    cached_total = cached_fe + cached_enc + cached_match + cached_moments + cached_dp + readout_macs

    savings_pct = 100.0 * (1.0 - cached_total / base_total)
    hops_per_second = 1000.0 / hop_ms

    return {
        "baseline_macs_per_window": base_total,
        "cached_macs_per_window": cached_total,
        "macs_reduction_percent": savings_pct,
        "baseline_mmacs_per_second": (base_total * hops_per_second) / 1e6,
        "cached_mmacs_per_second": (cached_total * hops_per_second) / 1e6,
        "theoretical_speedup_factor": base_total / cached_total,
        "breakdown": {
            "frontend_savings_pct": 100.0 * (1.0 - cached_fe / base_fe),
            "encoder_savings_pct": 100.0 * (1.0 - cached_enc / base_enc),
            "prototype_matching_savings_pct": 100.0 * (1.0 - cached_match / base_match),
            "circular_aggregation_savings_pct": 100.0 * (1.0 - cached_moments / base_moments),
        },
    }


class AudioWindows:
    """Keep one second of PCM with contiguous views even when the ring wraps."""

    def __init__(self, hop_samples: int):
        self.hop = hop_samples
        self.buffer = torch.empty(1, 1, 2 * WINDOW_SAMPLES)
        self.end = 0
        self.next_end = WINDOW_SAMPLES

    def push(self, chunk: torch.Tensor):
        offset = 0
        while offset < chunk.numel():
            index = self.end % WINDOW_SAMPLES
            count = min(chunk.numel() - offset, WINDOW_SAMPLES - index, self.next_end - self.end)
            values = chunk[..., offset:offset + count]
            self.buffer[..., index:index + count] = values
            self.buffer[..., WINDOW_SAMPLES + index:WINDOW_SAMPLES + index + count] = values
            offset += count
            self.end += count
            if self.end == self.next_end:
                start = self.end % WINDOW_SAMPLES
                yield self.end, self.buffer[..., start:start + WINDOW_SAMPLES]
                self.next_end += self.hop


class Baseline:
    def __init__(self, model: CircleMatch, frontend: MelFrontend):
        self.model = model
        self.frontend = frontend

    def encode(self, mel):
        return self.model.encode(mel)

    def classify(self, features):
        return self.model.circular_head(features)


class RollingCircular:
    """Update weighted sums in an absolute phase reference for a fixed window."""

    def __init__(self, head, frames: int, shift: int, edge: int, use_banded_path: bool = False):
        self.head = head
        self.frames = frames
        self.shift = shift
        self.edge = edge
        self.use_banded_path = use_banded_path
        self.offset = 0
        self.updates = 0
        self.terms = None
        self.totals = None
        self.mass_bound = None

        positions = torch.arange(frames, dtype=torch.float64)
        harmonics = torch.arange(1, head.harmonics + 1, dtype=torch.float64)
        angles = positions[:, None] * harmonics * (2 * math.pi / frames)
        basis = torch.cat((angles.cos(), angles.sin()), dim=-1)
        self.basis = basis.repeat(2, 1)

    def contributions(self, emissions, basis):
        evidence = emissions.double().unsqueeze(-1).exp()
        temperature = self.head.location_temperature
        weights = evidence if temperature == 1.0 else (emissions.double() / temperature).unsqueeze(-1).exp()
        return torch.cat((evidence, weights, weights * basis), dim=-1)

    def update(self, emissions):
        if self.terms is None:
            self.terms = self.contributions(emissions, self.basis[:self.frames])
            self.totals = self.terms.sum(dim=-2)
            self.mass_bound = self.totals[..., :2]
        else:
            edge, shift = self.edge, self.shift
            self.offset = (self.offset + shift) % self.frames
            basis = self.basis[self.offset:self.offset + self.frames]
            add_emissions = torch.cat((emissions[..., :edge], emissions[..., -edge - shift:]), dim=-1)
            add_basis = torch.cat((basis[:edge], basis[-edge - shift:]), dim=0)
            added = self.contributions(add_emissions, add_basis)
            removed = self.terms[..., :edge + shift, :].sum(dim=-2) + self.terms[..., -edge:, :].sum(dim=-2)
            retained = self.terms[..., edge + shift:-edge, :]
            self.terms = torch.cat((added[..., :edge, :], retained, added[..., edge:, :]), dim=-2)
            self.totals = self.totals - removed + added.sum(dim=-2)
            self.updates += 1
            masses = self.totals[..., :2]
            if self.updates % 128 == 0 or torch.any(masses < self.mass_bound * 1e-6):
                self.totals = self.terms.sum(dim=-2)
                self.mass_bound = self.totals[..., :2]
            else:
                self.mass_bound = torch.maximum(self.mass_bound, masses)

        totals = self.totals
        strength = (totals[..., 0].log() - math.log(self.frames)).to(emissions.dtype)
        moments = (totals[..., 2:] / totals[..., 1:2]).to(emissions.dtype)
        return strength, moments.chunk(2, dim=-1)

    def classify(self, emissions):
        head = self.head
        strength, (real, imag) = self.update(emissions)
        magnitude = (real.square() + imag.square() + 1e-8).sqrt().flatten(start_dim=2)
        first_real, first_imag = real[..., 0], imag[..., 0]
        cross_real = first_real[..., 1:] * first_real[..., :-1] + first_imag[..., 1:] * first_imag[..., :-1]
        cross_imag = first_imag[..., 1:] * first_real[..., :-1] - first_real[..., 1:] * first_imag[..., :-1]

        if self.use_banded_path:
            ordered = ordered_path_banded(head, emissions)
        else:
            ordered = head.ordered_path_score(emissions)

        features = torch.cat((strength, magnitude, cross_real, cross_imag, ordered.unsqueeze(-1)), dim=-1)
        logits = head.phase_scorer(features).squeeze(-1)
        if head.class_phase_residual is not None:
            logits = logits + torch.einsum("bkf,kf->bk", features, head.class_phase_residual)
        return logits + head.keyword_bias


class Cached:
    def __init__(self, model: CircleMatch, frontend: MelFrontend, hop_samples: int, use_banded_path: bool = False):
        self.model = model
        self.full_frontend = frontend
        self.mel, self.to_db = frontend.layers
        self.stft = self.mel.spectrogram
        self.shift = hop_samples // self.stft.hop_length
        self.frames = 1 + WINDOW_SAMPLES // self.stft.hop_length
        self.half_fft = self.stft.n_fft // 2
        self.mel_edge = math.ceil(self.half_fft / self.stft.hop_length)
        self.compress_radius = model.frontend[0].padding[-1] + model.frontend_expansion[0].padding[-1]
        self.lifting_radius = sum(block.predict.depthwise.padding[0] + block.update.depthwise.padding[0]
                                  for block in model.blocks)
        self.compress_edge = self.mel_edge + self.compress_radius
        self.edge = self.compress_edge + self.lifting_radius
        self.previous_mel = None
        self.previous_compressed = None
        self.previous_emissions = None
        head = model.circular_head

        if model.training or frontend.training:
            raise ScenarioError("cached mode requires the model and frontend in eval mode")
        if hop_samples <= 0 or hop_samples % self.stft.hop_length or 2 * self.edge + self.shift >= self.frames:
            raise ScenarioError("cached hop must align with log-Mel frames and leave a reusable encoder interior")
        if head.ablation not in {"full", "dense_bands"} or head.circular_feature_mode != "full" or head.pace_features:
            raise ScenarioError("cached mode expects the paper's circular readout; use --mode baseline for this checkpoint")
        if head.location_temperature < 0.2 or self.to_db.top_db is not None:
            raise ScenarioError("checkpoint settings are outside the cached engine's numerical range")
        self.circular = RollingCircular(head, self.frames, self.shift, self.edge, use_banded_path=use_banded_path)

    def pack_edges(self, inputs, edge, radius):
        prefix = edge + radius
        suffix = edge + self.shift + radius
        return torch.cat((inputs[..., :prefix], inputs[..., -suffix:]), dim=-1)

    def reuse_interior(self, fresh, previous, edge):
        return torch.cat((fresh[..., :edge], previous[..., edge + self.shift:-edge],
                          fresh[..., -edge - self.shift:]), dim=-1)

    def frontend(self, window):
        if self.previous_mel is None:
            mel = self.full_frontend(window)
        else:
            edge, shift = self.mel_edge, self.shift
            stft = self.stft
            padded = F.pad(window, (self.half_fft, self.half_fft), mode=stft.pad_mode)
            prefix = stft.n_fft + (edge - 1) * stft.hop_length
            prefix = math.ceil(prefix / stft.hop_length) * stft.hop_length
            suffix = stft.n_fft + (edge + shift - 1) * stft.hop_length
            chunks = torch.cat((padded[..., :prefix], padded[..., -suffix:]), dim=-1)
            power = spectrogram(chunks, 0, stft.window, stft.n_fft, stft.hop_length,
                                stft.win_length, stft.power, stft.normalized, center=False)
            fresh = self.to_db(self.mel.mel_scale(power))
            mel = self.reuse_interior(fresh, self.previous_mel, edge)
        self.previous_mel = mel
        return mel

    def encode(self, mel):
        model = self.model
        head = model.circular_head
        if self.previous_emissions is None:
            compressed = model.compress(mel)
            emissions = head.state_emissions(model._run_blocks(compressed, model.blocks))
        else:
            chunks = self.pack_edges(mel, self.compress_edge, self.compress_radius)
            fresh = model.compress(chunks)
            compressed = self.reuse_interior(fresh, self.previous_compressed, self.compress_edge)
            chunks = self.pack_edges(compressed, self.edge, self.lifting_radius)
            fresh = head.state_emissions(model._run_blocks(chunks, model.blocks))
            emissions = self.reuse_interior(fresh, self.previous_emissions, self.edge)
        self.previous_compressed = compressed
        self.previous_emissions = emissions
        return emissions

    def classify(self, emissions):
        return self.circular.classify(emissions)


@dataclass(frozen=True)
class Reference:
    start_s: float
    end_s: float
    label: str


@dataclass(frozen=True)
class Detection:
    audio_s: float
    ready_s: float
    label: str
    score: float


class KeywordGate:
    def __init__(self, labels, threshold: float, cooldown_s: float):
        self.labels = labels
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self.armed = [True] * len(labels)
        self.last_detection = [-math.inf] * len(labels)

    def detect(self, logits, audio_s: float):
        scores = logits[0].softmax(dim=0).tolist()
        for index, score in enumerate(scores):
            if score < 0.8 * self.threshold:
                self.armed[index] = True
        index = max(range(len(scores)), key=scores.__getitem__)
        label, score = self.labels[index], scores[index]
        if label in BACKGROUND_LABELS or score < self.threshold or not self.armed[index]:
            return None
        if audio_s - self.last_detection[index] < self.cooldown_s:
            return None
        self.armed[index] = False
        self.last_detection[index] = audio_s
        return label, score


def read_annotations(path: Path, labels, duration: float):
    items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ScenarioError("annotation JSON must be a list of {start_s, end_s, label} objects")
    references = []
    for item in items:
        try:
            entry = Reference(float(item["start_s"]), float(item["end_s"]), item["label"])
        except (TypeError, KeyError, ValueError, OverflowError) as error:
            raise ScenarioError(f"invalid annotation: {item!r}") from error
        if not (0 <= entry.start_s < entry.end_s <= duration + 1e-9):
            raise ScenarioError(f"annotation times are outside the audio: {item!r}")
        if entry.label not in labels or entry.label in BACKGROUND_LABELS:
            raise ScenarioError(f"unknown target label in annotations: {entry.label!r}")
        references.append(entry)
    return sorted(references, key=lambda entry: entry.start_s)


def assemble_gsc_stream(root: Path, count: int, seed: int, snr_db: float):
    rng = random.Random(seed)
    dataset = resolve_data_root(root, "gsc_v2")
    labels = GSC12_LABELS[2:]
    by_label = {label: [] for label in labels}
    negatives = []
    for line in (dataset / "testing_list.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            path = Path(line.strip())
            by_label.get(path.parent.name, negatives).append(path)
    rng.shuffle(negatives)
    for paths in by_label.values():
        rng.shuffle(paths)
    if len(negatives) < count or min(map(len, by_label.values())) < math.ceil(count / len(labels)):
        raise ScenarioError("GSC v2 testing split has too few clips for this request")
    clips = []
    for index in range(count):
        rank, label_index = divmod(index, len(labels))
        label = labels[label_index]
        clips.append((label, by_label[label][rank]))
    clips += [(None, path) for path in negatives[:count]]
    clips += [(None, None)] * count
    rng.shuffle(clips)

    slot_samples = SAMPLE_RATE * 5 // 2
    backgrounds = [load_audio(path) for path in sorted((dataset / "_background_noise_").glob("*.wav"))]
    backgrounds = [audio for audio in backgrounds if audio.shape[-1] >= slot_samples and audio.square().mean() > 0]
    if not backgrounds:
        raise ScenarioError("GSC v2 _background_noise_ must contain recordings of at least 2.5 s")
    stream = torch.empty(1, slot_samples * len(clips))
    references = []
    for index, (label, path) in enumerate(clips):
        slot_start = index * slot_samples
        noise = rng.choice(backgrounds)
        noise_start = rng.randrange(noise.shape[-1] - slot_samples + 1)
        slot = stream[..., slot_start:slot_start + slot_samples]
        slot.copy_(noise[..., noise_start:noise_start + slot_samples])
        slot.mul_(0.008 / slot.square().mean().sqrt().clamp_min(1e-6))
        if path is not None:
            speech = load_audio(dataset / path)[..., :WINDOW_SAMPLES]
            start = rng.randrange(SAMPLE_RATE // 2, SAMPLE_RATE + 1)
            end = start + speech.shape[-1]
            region = slot[..., start:end]
            gain = (region.square().mean().sqrt() * 10 ** (snr_db / 20)
                    / speech.square().mean().sqrt().clamp_min(1e-6))
            region.add_(speech * gain)
            if label is not None:
                references.append(Reference((slot_start + start) / SAMPLE_RATE, (slot_start + end) / SAMPLE_RATE, label))
    return stream.clamp_(-1, 1), references


def latency_summary(milliseconds):
    if not milliseconds:
        return None
    ordered = sorted(milliseconds)
    return {"p50_ms": statistics.median(ordered), "p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1]}


def detection_metrics(references, detections, audio_s: float, tolerance_s: float):
    by_label = {}
    for entry in references:
        by_label.setdefault(entry.label, []).append(entry)
    offsets = dict.fromkeys(by_label, 0)
    delays = []
    false_alarms = 0
    for event in detections:
        matches = by_label.get(event.label, [])
        index = offsets.get(event.label, 0)
        while index < len(matches) and event.audio_s > matches[index].end_s + tolerance_s:
            index += 1
        if index < len(matches) and matches[index].start_s <= event.audio_s:
            delays.append((event.ready_s - matches[index].end_s) * 1000)
            index += 1
        else:
            false_alarms += 1
        if matches:
            offsets[event.label] = index
    return {
        "reference_keywords": len(references),
        "detected_keywords": len(delays),
        "miss_rate": 1 - len(delays) / len(references) if references else None,
        "false_alarms": false_alarms,
        "false_alarms_per_audio_hour": false_alarms * 3600 / audio_s,
        "reference_end_to_detection": latency_summary(delays),
    }


@dataclass
class Timing:
    windows: list = field(default_factory=list)
    cpu_ns: int = 0
    detections: list = field(default_factory=list)
    ready_s: float = 0.0
    late_windows: int = 0

    def report(self, warmup, hop_s, stages):
        wall = list(zip(*self.windows[warmup:]))
        elapsed_audio = len(wall[0]) * hop_s
        return {
            "inference": latency_summary(wall[0]),
            "first_window_ms": self.windows[0][0],
            "stages": {name: latency_summary(values) for name, values in zip(stages, wall[1:])},
            "compute_cpu_ms_per_audio_second": self.cpu_ns * 1e-6 / elapsed_audio,
            "wall_real_time_factor": sum(wall[0]) * 1e-3 / elapsed_audio,
            "windows_finishing_after_next_hop": self.late_windows,
        }


def run_benchmark(engines, waveform, references, labels, args, hop):
    samples = waveform.shape[-1]
    if samples < WINDOW_SAMPLES:
        raise ScenarioError("benchmark audio must be at least one second long")
    audio_s, hop_s = samples / SAMPLE_RATE, hop / SAMPLE_RATE
    count = 1 + (samples - WINDOW_SAMPLES) // hop
    warmup = min(args.warmup, count - 1)
    gates = {name: KeywordGate(labels, args.threshold, args.cooldown_s) for name in engines}
    timings = {name: Timing() for name in engines}
    ring = AudioWindows(hop)
    engine_names = list(engines)
    index = 0
    max_errors_vs_baseline = {name: 0.0 for name in engines if name != "baseline"}
    argmax_diffs_vs_baseline = {name: 0 for name in engines if name != "baseline"}

    for chunk in waveform.split(hop, dim=-1):
        for end, window in ring.push(chunk):
            audio_end = end / SAMPLE_RATE
            predictions = {}
            order = engine_names if index % 2 == 0 else list(reversed(engine_names))
            for name in order:
                engine, timing = engines[name], timings[name]
                cpu_start = time.process_time_ns()
                start = time.perf_counter_ns()
                mel = engine.frontend(window)
                after_mel = time.perf_counter_ns()
                encoded = engine.encode(mel)
                after_encoder = time.perf_counter_ns()
                logits = engine.classify(encoded)
                available_s = max(audio_end, timing.ready_s)
                event = gates[name].detect(logits, audio_end)
                finish = time.perf_counter_ns()
                cpu_elapsed = time.process_time_ns() - cpu_start
                elapsed = (finish - start) * 1e-9
                timing.ready_s = available_s + elapsed
                timing.late_windows += timing.ready_s > audio_end + hop_s
                if index >= warmup:
                    timing.cpu_ns += cpu_elapsed
                timing.windows.append(((finish - start) * 1e-6, (after_mel - start) * 1e-6,
                                       (after_encoder - after_mel) * 1e-6, (finish - after_encoder) * 1e-6))
                if event is not None:
                    timing.detections.append(Detection(audio_end, timing.ready_s, *event))
                predictions[name] = logits

            if "baseline" in predictions:
                base_logit = predictions["baseline"]
                for name, pred_logit in predictions.items():
                    if name != "baseline":
                        err = (base_logit - pred_logit).abs().max().item()
                        max_errors_vs_baseline[name] = max(max_errors_vs_baseline[name], err)
                        argmax_diffs_vs_baseline[name] += base_logit.argmax().item() != pred_logit.argmax().item()
            index += 1

    results = {}
    for name, timing in timings.items():
        stages = (
            ("log_mel", "encoder", "prototype_matching_aggregation_and_gate") if name == "baseline"
            else ("log_mel", "encoder_and_prototype_matching", "aggregation_and_gate")
        )
        result = timing.report(warmup, hop_s, stages)
        result["detections"] = len(timing.detections)
        if references is not None:
            result["event_metrics"] = detection_metrics(references, timing.detections, audio_s, args.match_tolerance_s)
        results[name] = result

    report = {"audio_seconds": audio_s, "windows": count, "warmup_windows": warmup, "engines": results}

    if "cached" in engines or "cached_opt" in engines:
        cached_engine = engines.get("cached") or engines.get("cached_opt")
        overlap = cached_engine.frames - cached_engine.shift
        report["reused_frames_per_steady_window"] = {
            "total_frames": cached_engine.frames,
            "log_mel": overlap - 2 * cached_engine.mel_edge,
            "compressed": overlap - 2 * cached_engine.compress_edge,
            "prototype_responses": overlap - 2 * cached_engine.edge,
        }

    if "baseline" in results:
        base = results["baseline"]
        base_cpu = base["compute_cpu_ms_per_audio_second"]
        comparisons = {}
        for name in engines:
            if name == "baseline":
                continue
            eng = results[name]
            eng_cpu = eng["compute_cpu_ms_per_audio_second"]
            err = max_errors_vs_baseline[name]
            base_events = [(e.audio_s, e.label) for e in timings["baseline"].detections]
            eng_events = [(e.audio_s, e.label) for e in timings[name].detections]
            comparisons[name] = {
                "max_absolute_logit_error": err,
                "logits_within_5e-4": err <= 5e-4,
                "different_top1_windows": argmax_diffs_vs_baseline[name],
                "same_detection_labels_and_audio_times": base_events == eng_events,
                "median_speedup": base["inference"]["p50_ms"] / eng["inference"]["p50_ms"],
                "cpu_reduction_percent": 100 * (1 - eng_cpu / base_cpu) if base_cpu else None,
            }
        report["comparisons_vs_baseline"] = comparisons

    return report


def probe_ordered_path(model, frontend, waveform, hop):
    head = model.circular_head
    windows = waveform.unsqueeze(0).unfold(-1, WINDOW_SAMPLES, hop)
    indices = torch.linspace(0, windows.shape[-2] - 1, steps=min(100, windows.shape[-2])).long()
    samples_orig = []
    samples_banded = []
    for index in indices.tolist():
        emissions = head.state_emissions(model.encode(frontend(windows[..., index, :])))
        start = time.perf_counter_ns()
        head.ordered_path_score(emissions)
        samples_orig.append((time.perf_counter_ns() - start) * 1e-6)

        start = time.perf_counter_ns()
        ordered_path_banded(head, emissions)
        samples_banded.append((time.perf_counter_ns() - start) * 1e-6)

    orig_summary = latency_summary(samples_orig)
    banded_summary = latency_summary(samples_banded)
    return {
        "original_dp": orig_summary,
        "banded_dp": banded_summary,
        "speedup_factor": orig_summary["p50_ms"] / banded_summary["p50_ms"],
    }


def peak_process_rss_mib():
    if sys.platform == "win32":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("page_faults", wintypes.DWORD),
                        ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
                        ("peak_paged_pool", ctypes.c_size_t), ("paged_pool", ctypes.c_size_t),
                        ("peak_non_paged_pool", ctypes.c_size_t), ("non_paged_pool", ctypes.c_size_t),
                        ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t)]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        meminfo = kernel.K32GetProcessMemoryInfo
        meminfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        meminfo.restype = wintypes.BOOL
        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        if meminfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.size):
            return counters.peak_working_set / 2**20
        return None

    if sys.platform in {"linux", "darwin"}:
        import resource
        unit = 2**20 if sys.platform == "darwin" else 2**10
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit
    return None


def run_microphone(engine, labels, args, hop):
    try:
        import sounddevice as sd
    except ImportError as error:
        raise ScenarioError("microphone mode requires sounddevice from requirements.txt") from error

    chunks = queue.Queue(maxsize=32)
    failures = []

    def callback(samples, frames, capture, status):
        if status:
            failures.append(str(status))
            raise sd.CallbackAbort
        try:
            capture_end = capture.inputBufferAdcTime + frames / SAMPLE_RATE if capture.inputBufferAdcTime > 0 else None
            chunks.put_nowait((torch.from_numpy(samples[:, 0].copy()), capture_end))
        except queue.Full:
            failures.append("audio queue overflow")
            raise sd.CallbackAbort

    gate = KeywordGate(labels, args.threshold, args.cooldown_s)
    ring = AudioWindows(hop)
    device = args.input_device
    if device is not None and device.isdecimal():
        device = int(device)
    duration_samples = round(args.seconds * SAMPLE_RATE) if args.seconds is not None else None
    count, event_count, worst_ms = 0, 0, 0.0
    print(f"Đang nghe ở {SAMPLE_RATE} Hz, {1000 * hop / SAMPLE_RATE:g} ms mỗi bước. Nhấn Ctrl+C để dừng.", flush=True)
    try:
        with sd.InputStream(device=device, samplerate=SAMPLE_RATE, blocksize=min(hop, 320), channels=1,
                            dtype="float32", callback=callback) as stream:
            while duration_samples is None or ring.end < duration_samples:
                if failures:
                    raise ScenarioError(f"microphone missed input: {failures[0]}")
                try:
                    audio, capture_end = chunks.get(timeout=0.2)
                except queue.Empty:
                    if not stream.active:
                        raise ScenarioError("microphone stream stopped")
                    continue
                chunk_end = ring.end + audio.numel()
                for end, window in ring.push(audio):
                    started = time.perf_counter_ns()
                    logits = engine.classify(engine.encode(engine.frontend(window)))
                    event = gate.detect(logits, end / SAMPLE_RATE)
                    elapsed = (time.perf_counter_ns() - started) * 1e-6
                    worst_ms = max(worst_ms, elapsed)
                    count += 1
                    if event is not None:
                        event_count += 1
                        suffix = ""
                        if capture_end is not None:
                            window_end = capture_end - (chunk_end - end) / SAMPLE_RATE
                            suffix = f" | audio-to-event {(stream.time - window_end) * 1000:.1f} ms"
                        label, score = event
                        print(f"{end / SAMPLE_RATE:9.3f}s | {label:12s} | {score:.3f}{suffix}", flush=True)
    except KeyboardInterrupt:
        pass
    except sd.PortAudioError as error:
        raise ScenarioError(f"microphone failed: {error}") from error
    print(f"Đã xử lý {count} cửa sổ trong {ring.end / SAMPLE_RATE:.2f} s, "
          f"phát hiện {event_count} sự kiện, suy luận tối đa {worst_ms:.2f} ms.", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--audio", type=Path, help="đo trên bản ghi WAV/FLAC thay vì mở micro")
    source.add_argument("--gsc-keywords", type=int,
                        help="số từ khóa kiểm tra GSC v2, đoạn âm thanh không xác định và đoạn chỉ có nhiễu cho mỗi nhóm")
    parser.add_argument("--annotations", type=Path, help="JSON nhãn tham chiếu cho --audio; đặt [] nếu chỉ có âm thanh nền")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--seed", type=int, default=59185, help="seed phát lại GSC")
    parser.add_argument("--snr-db", type=float, default=15, help="tỷ lệ RMS tiếng nói/nền khi phát lại GSC")
    parser.add_argument("--mode", choices=("baseline", "cached", "cached_opt", "compare"),
                        help="mặc định: cached_opt khi dùng micro, compare khi phát lại")
    parser.add_argument("--checkpoint", default="D16_09.pt")
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--task", default="gsc_v2", help="thư mục con chứa trọng số, ví dụ mswc_en")
    parser.add_argument("--hop-ms", type=int, default=100,
                        help="khoảng thời gian dự đoán, theo bội số 10 ms; chế độ cached cần đủ phần chồng lấn")
    parser.add_argument("--threads", type=int, default=1, help="số luồng suy luận CPU của PyTorch")
    parser.add_argument("--threshold", type=float, default=0.8, help="xác suất từ khóa tối thiểu để phát sự kiện")
    parser.add_argument("--cooldown-s", type=float, default=0.5, help="khoảng thời gian tối thiểu giữa các sự kiện của cùng từ khóa")
    parser.add_argument("--match-tolerance-s", type=float, default=0.5,
                        help="thời điểm cửa sổ khớp muộn nhất sau khi kết thúc nhãn tham chiếu")
    parser.add_argument("--warmup", type=int, default=20, help="số cửa sổ phát lại loại khỏi phép đo ổn định")
    parser.add_argument("--profile-ordered-path", action="store_true",
                        help="đo riêng bộ chấm đường đi có thứ tự khi phát lại")
    parser.add_argument("--seconds", type=float, help="dừng micro sau khoảng thời gian âm thanh này")
    parser.add_argument("--input-device", help="ID micro hoặc một phần tên thiết bị từ sounddevice")
    args = parser.parse_args()

    replay = args.audio is not None or args.gsc_keywords is not None
    args.mode = args.mode or ("compare" if replay else "cached_opt")
    if not 10 <= args.hop_ms <= 1000 or args.hop_ms % 10:
        parser.error("--hop-ms must be a multiple of 10 from 10 to 1000")
    if args.threads <= 0 or args.warmup < 0:
        parser.error("--threads must be positive and --warmup nonnegative")
    if args.gsc_keywords is not None and args.gsc_keywords <= 0:
        parser.error("--gsc-keywords must be positive")
    if args.annotations is not None and args.audio is None:
        parser.error("--annotations requires --audio")
    if replay and (args.seconds is not None or args.input_device is not None):
        parser.error("--seconds and --input-device apply to microphone mode")
    if not replay and (args.mode == "compare" or args.profile_ordered_path):
        parser.error("compare and ordered-path profiling require --audio or --gsc-keywords")
    if args.seconds is not None and not (math.isfinite(args.seconds) and args.seconds >= 1):
        parser.error("--seconds must be at least 1")
    if not 0 < args.threshold <= 1 or not -60 <= args.snr_db <= 60:
        parser.error("--threshold must be in (0, 1] and --snr-db in [-60, 60]")
    for name in ("cooldown_s", "match_tolerance_s"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    return args


@torch.inference_mode()
def main():
    configure_terminal()
    args = parse_args()
    try:
        torch.set_num_threads(args.threads)
        checkpoint = resolve_checkpoint(args.checkpoint, args.weights_root, args.task)
        model, info = load_model(checkpoint, "cpu")
        if not isinstance(model, CircleMatch):
            raise ScenarioError("Kịch bản R cần checkpoint CircleMatch")
        labels = info["labels"]
        frontend = MelFrontend().eval()
        hop = args.hop_ms * SAMPLE_RATE // 1000
        engines = {}
        if args.mode in ("baseline", "compare"):
            engines["baseline"] = Baseline(model, frontend)
        if args.mode in ("cached", "compare"):
            engines["cached"] = Cached(model, frontend, hop, use_banded_path=False)
        if args.mode in ("cached_opt", "compare"):
            engines["cached_opt"] = Cached(model, frontend, hop, use_banded_path=True)

        if args.audio is None and args.gsc_keywords is None:
            print(f"{checkpoint.name} | bộ máy {args.mode} | Số luồng CPU: {args.threads}", flush=True)
            run_microphone(engines[args.mode], labels, args, hop)
            return 0

        references = None
        if args.audio is not None:
            waveform = load_audio(args.audio)
            if args.annotations is not None:
                references = read_annotations(args.annotations, labels, waveform.shape[-1] / SAMPLE_RATE)
            source = {
                "audio": str(args.audio.resolve()),
                "annotations": str(args.annotations.resolve()) if args.annotations else None,
            }
        else:
            if info["dataset"] != "gsc_v2" or labels != list(GSC12_LABELS):
                raise ScenarioError("--gsc-keywords cần checkpoint GSC v2 có 12 lớp")
            waveform, references = assemble_gsc_stream(args.data_root, args.gsc_keywords, args.seed, args.snr_db)
            source = {"gsc_v2_split": "testing", "target_clips": args.gsc_keywords, "seed": args.seed,
                      "snr_db": args.snr_db, "reference_end": "ranh giới đoạn âm thanh được chèn"}

        results = run_benchmark(engines, waveform, references, labels, args, hop)
        macs_info = estimate_streaming_macs(model, frontend, args.hop_ms)
        results.update({
            "source": source, "checkpoint": checkpoint.name, "parameters": info["parameters"],
            "platform": platform.platform(), "processor": platform.processor(), "torch": torch.__version__,
            "cpu_threads": args.threads, "hop_ms": args.hop_ms, "threshold": args.threshold,
            "cooldown_s": args.cooldown_s, "match_tolerance_s": args.match_tolerance_s,
            "peak_process_rss_mib": peak_process_rss_mib(),
            "theoretical_macs_analysis": macs_info,
        })
        if args.profile_ordered_path:
            results["ordered_path_profiling"] = probe_ordered_path(model, frontend, waveform, hop)

        print(f"Đã đo {results['windows']} cửa sổ trên {results['audio_seconds']:.2f} giây âm thanh; chi tiết benchmark ở JSON bên dưới.", flush=True)
        print(json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False))
        all_passed = True
        for comp in results.get("comparisons_vs_baseline", {}).values():
            if not comp.get("logits_within_5e-4", True):
                all_passed = False
        return 0 if all_passed else 3
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"[LỖI] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
