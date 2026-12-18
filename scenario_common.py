"""Các hàm dùng chung cho những kịch bản chỉ in kết quả ra terminal.

Các hàm không ghi tệp kết quả. Chúng nạp đúng các tập dữ liệu và trọng số công khai của kho mã, đánh giá ở FP32, rồi trả về từ điển Python để từng kịch bản tự in bảng phù hợp."""

from __future__ import annotations

import gc
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import torch
import torch.nn.functional as F

from circlematch.datasets import build_loader
from circlematch.models import CircleMatch
from circlematch.preprocessing import MelFrontend
from circlematch.weights import load_model


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_DIR.parent / "DATA"
DEFAULT_WEIGHTS_ROOT = PROJECT_DIR / "weights"
TASKS = ("gsc_v1", "gsc_v2", "mswc_en", "mswc_es")
WIDTHS = ("D4", "D8", "D16", "D32")
GSC_V2_FULL_D16 = [f"D16_{index:02d}.pt" for index in range(9, 14)]

PAPER_TABLE_1 = {
    "gsc_v1": {
        "D4": {"accuracy": 85.74, "std": 1.00, "parameters": 982},
        "D8": {"accuracy": 91.11, "std": 0.33, "parameters": 1702},
        "D16": {"accuracy": 94.09, "std": 0.15, "parameters": 3238},
        "D32": {"accuracy": 95.44, "std": 0.30, "parameters": 6694},
    },
    "gsc_v2": {
        "D4": {"accuracy": 86.94, "std": 1.28, "parameters": 982},
        "D8": {"accuracy": 92.11, "std": 0.61, "parameters": 1702},
        "D16": {"accuracy": 94.99, "std": 0.28, "parameters": 3238},
        "D32": {"accuracy": 96.23, "std": 0.08, "parameters": 6694},
    },
    "mswc_en": {
        "D4": {"accuracy": 80.01, "std": 0.98, "parameters": 1381},
        "D8": {"accuracy": 87.55, "std": 1.03, "parameters": 2481},
        "D16": {"accuracy": 90.29, "std": 0.52, "parameters": 4777},
        "D32": {"accuracy": 92.87, "std": 0.27, "parameters": 9753},
    },
    "mswc_es": {
        "D4": {"accuracy": 75.67, "std": 2.77, "parameters": 1150},
        "D8": {"accuracy": 86.90, "std": 0.45, "parameters": 2030},
        "D16": {"accuracy": 91.70, "std": 0.49, "parameters": 3886},
        "D32": {"accuracy": 93.66, "std": 0.36, "parameters": 7982},
    },
}

PAPER_TABLE_2 = {
    "Full Circle-D16": {"accuracy": 94.99, "std": 0.28, "parameters": 3238},
    "w/o circular statistics": {"accuracy": 93.72, "std": 0.79, "parameters": 3238},
    "w/o cross moments": {"accuracy": 94.56, "std": 0.49, "parameters": 3238},
    "w/o ordered-path score": {"accuracy": 94.38, "std": 0.35, "parameters": 3238},
    "Dense band projection": {"accuracy": 95.63, "std": 0.37, "parameters": 6310},
    "Trung bình pooling + linear": {"accuracy": 92.06, "std": 0.47, "parameters": 2412},
}

TABLE1_CHECKPOINTS = {
    task: {width: [f"{width}_{index:02d}.pt" for index in range(1, 6)] for width in WIDTHS}
    for task in TASKS
}
TABLE1_CHECKPOINTS["gsc_v2"]["D16"] = GSC_V2_FULL_D16
TABLE2_CHECKPOINTS = {
    "Full Circle-D16": GSC_V2_FULL_D16,
    "w/o circular statistics": ["D16_03.pt", "D16_04.pt"],
    "w/o cross moments": ["D16_05.pt", "D16_06.pt"],
    "w/o ordered-path score": ["D16_07.pt", "D16_08.pt"],
    "Dense band projection": ["D16_01.pt", "D16_02.pt"],
    "Trung bình pooling + linear": [
        "checkpoints/gsc_v2/D16_mean_linear_01_best.pt",
        "checkpoints/gsc_v2/D16_mean_linear_02_best.pt",
        "checkpoints/gsc_v2/D16_mean_linear_03_best.pt",
        "checkpoints/gsc_v2/D16_mean_linear_04_best.pt",
        "checkpoints/gsc_v2/D16_mean_linear_05_best.pt",
    ],
}

FIGURE2_BASELINES = ("SparkNet", "BC-ResNet", "TinySpeech", "DS-ResNet10", "res8-narrow")
FIGURE3_BASELINES = (
    "YAMNet", "BD", "MN", "BR", "QN", "BR-DN", "BR-MN", "RN50", "ENv2", "TRILL", "AST",
    "TRILL/TRILLsson", "BRILLsson", "Binary E5",
)


class ScenarioError(RuntimeError):
    """Actionable experiment configuration or artifact error."""


def configure_terminal() -> None:
    """Keep Unicode metric labels printable in Windows PowerShell consoles."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def absolute_path(path: Path) -> Path:
    return path if path.is_absolute() else (PROJECT_DIR / path).resolve()


def choose_device(value: str) -> str:
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ScenarioError("CUDA was requested but is unavailable")
    if device.type not in {"cpu", "cuda"}:
        raise ScenarioError("only CPU and CUDA devices are supported")
    return str(device)


def resolve_data_root(data_root: Path, task: str, mswc_root: Path | None = None) -> Path:
    root = absolute_path(data_root)
    if task == "gsc_v1":
        return root if root.name == "speech_commands_v0.01" else root / "speech_commands_v0.01"
    if task == "gsc_v2":
        return root if root.name == "speech_commands_v0.02" else root / "speech_commands_v0.02"
    if mswc_root is not None:
        return absolute_path(mswc_root)
    candidates = [
        root / "mswc" / "mswc_microset",
        root / "mswc_microset" / "mswc_microset",
        root / "mswc_microset",
        root,
    ]
    for candidate in candidates:
        if (candidate / "en" / "en_test.csv").is_file():
            return candidate
    return candidates[0]


def resolve_checkpoint(value: str | Path, weights_root: Path, task: str = "gsc_v2") -> Path:
    value = Path(value)
    if value.is_absolute():
        return value
    candidates = [
        PROJECT_DIR / value,
        absolute_path(weights_root) / value,
        absolute_path(weights_root) / task / value.name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return candidates[-1].resolve()


def sample_mean_std(values: Iterable[float]) -> tuple[float | None, float | None]:
    values = [float(value) for value in values]
    if not values:
        return None, None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def metrics_from_confusion(confusion: torch.Tensor, loss_sum: float = 0.0) -> dict[str, Any]:
    samples = int(confusion.sum().item())
    if samples <= 0:
        raise ScenarioError("cannot evaluate an empty split")
    matrix = confusion.double()
    true_positive = matrix.diag()
    recall = true_positive / matrix.sum(1).clamp_min(1)
    f1 = 2 * true_positive / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    false_alarm_rate = None
    if confusion.shape[0] >= 2:
        background = confusion[0].sum().item() + confusion[1].sum().item()
        false_alarms = confusion[0, 2:].sum().item() + confusion[1, 2:].sum().item()
        if background:
            false_alarm_rate = 100.0 * false_alarms / background
    return {
        "loss": float(loss_sum / samples),
        "accuracy": float(100.0 * true_positive.sum().item() / samples),
        "macro_f1": float(100.0 * f1.mean().item()),
        "macro_recall": float(100.0 * recall.mean().item()),
        "false_alarm_rate": None if false_alarm_rate is None else float(false_alarm_rate),
        "samples": samples,
    }


class FeatureStore:
    def __init__(self, features: torch.Tensor, targets: torch.Tensor, labels: list[str],
                 provenance: dict[str, Any], paths: list[str]):
        self.features = features.float().contiguous()
        self.targets = targets.long().contiguous()
        self.labels = labels
        self.provenance = provenance
        self.paths = paths

    def __len__(self) -> int:
        return int(self.targets.numel())


class WaveformStore:
    def __init__(self, waveforms: torch.Tensor, targets: torch.Tensor, labels: list[str],
                 provenance: dict[str, Any], paths: list[str]):
        self.waveforms = waveforms.float().contiguous()
        self.targets = targets.long().contiguous()
        self.labels = labels
        self.provenance = provenance
        self.paths = paths

    def __len__(self) -> int:
        return int(self.targets.numel())


def _take_limit(batch: torch.Tensor, remaining: int | None) -> torch.Tensor:
    return batch if remaining is None else batch[: min(remaining, len(batch))]


def load_feature_store(task: str, root: Path, device: str, batch_size: int, workers: int,
                       data_seed: int, max_samples: int = 0) -> FeatureStore:
    loader = build_loader(task, "testing", batch_size=batch_size, workers=workers,
                          data_seed=data_seed, root=root)
    labels = list(loader.dataset.labels)
    provenance = loader.dataset.provenance()
    frontend = MelFrontend().to(device).eval()
    features, targets, paths = [], [], []
    remaining = max_samples if max_samples > 0 else None
    with torch.inference_mode():
        for waveforms, batch_targets in loader:
            take = len(batch_targets) if remaining is None else min(remaining, len(batch_targets))
            waveforms, batch_targets = waveforms[:take], batch_targets[:take]
            features.append(frontend(waveforms.to(device)).cpu())
            targets.append(batch_targets.cpu())
            start = len(paths)
            paths.extend(str(record["relative_path"]) for record in loader.dataset.records[start:start + take])
            if remaining is not None:
                remaining -= take
                if remaining <= 0:
                    break
    del loader, frontend
    gc.collect()
    if not targets:
        raise ScenarioError(f"empty {task} testing split at {root}")
    return FeatureStore(torch.cat(features), torch.cat(targets), labels, provenance, paths)


def load_waveform_store(task: str, root: Path, batch_size: int, workers: int,
                        data_seed: int, max_samples: int = 0) -> WaveformStore:
    loader = build_loader(task, "testing", batch_size=batch_size, workers=workers,
                          data_seed=data_seed, root=root)
    labels = list(loader.dataset.labels)
    provenance = loader.dataset.provenance()
    waveforms, targets, paths = [], [], []
    remaining = max_samples if max_samples > 0 else None
    for batch_waveforms, batch_targets in loader:
        take = len(batch_targets) if remaining is None else min(remaining, len(batch_targets))
        waveforms.append(batch_waveforms[:take].float().cpu())
        targets.append(batch_targets[:take].long().cpu())
        start = len(paths)
        paths.extend(str(record["relative_path"]) for record in loader.dataset.records[start:start + take])
        if remaining is not None:
            remaining -= take
            if remaining <= 0:
                break
    del loader
    gc.collect()
    if not targets:
        raise ScenarioError(f"empty {task} testing split at {root}")
    return WaveformStore(torch.cat(waveforms), torch.cat(targets), labels, provenance, paths)


def evaluate_features(model: torch.nn.Module, store: FeatureStore, device: str,
                      batch_size: int, features: torch.Tensor | None = None) -> dict[str, Any]:
    model.eval()
    features = store.features if features is None else features
    classes = int(model.model_args["num_classes"])
    confusion = torch.zeros(classes, classes, dtype=torch.long)
    loss_sum = 0.0
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(store), batch_size):
            batch_features = features[start:start + batch_size].to(device)
            targets = store.targets[start:start + batch_size].to(device)
            logits = model(batch_features).float()
            if not torch.isfinite(logits).all():
                raise FloatingPointError("non-finite logits")
            loss_sum += F.cross_entropy(logits, targets, reduction="sum").item()
            indices = targets.cpu() * classes + logits.argmax(dim=1).cpu()
            confusion += torch.bincount(indices, minlength=classes * classes).reshape(classes, classes)
    result = metrics_from_confusion(confusion, loss_sum)
    result["elapsed_seconds"] = time.perf_counter() - started
    result["ms_per_audio"] = 1000.0 * result["elapsed_seconds"] / len(store)
    return result


def evaluate_waveforms(model: torch.nn.Module, store: WaveformStore, device: str,
                       batch_size: int, waveforms: torch.Tensor,
                       frontend: torch.nn.Module | None = None,
                       return_predictions: bool = False) -> dict[str, Any]:
    model.eval()
    frontend = frontend or MelFrontend().to(device).eval()
    classes = int(model.model_args["num_classes"])
    confusion = torch.zeros(classes, classes, dtype=torch.long)
    loss_sum = 0.0
    predictions = []
    confidences = []
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(store), batch_size):
            audio = waveforms[start:start + batch_size].to(device)
            targets = store.targets[start:start + batch_size].to(device)
            logits = model(frontend(audio)).float()
            loss_sum += F.cross_entropy(logits, targets, reduction="sum").item()
            indices = targets.cpu() * classes + logits.argmax(dim=1).cpu()
            confusion += torch.bincount(indices, minlength=classes * classes).reshape(classes, classes)
            predictions.append(logits.argmax(dim=1).cpu())
            confidences.append(logits.softmax(dim=1).amax(dim=1).cpu())
    result = metrics_from_confusion(confusion, loss_sum)
    result["elapsed_seconds"] = time.perf_counter() - started
    result["ms_per_audio"] = 1000.0 * result["elapsed_seconds"] / len(store)
    result["mean_confidence"] = float(torch.cat(confidences).mean().item())
    if return_predictions:
        result["predictions"] = torch.cat(predictions)
    return result


def load_checked_model(path: Path, task: str, labels: list[str], device: str):
    model, info = load_model(path, device)
    expected = "gsc12" if task == "gsc_v2" else task
    if info["dataset"] not in {task, expected}:
        raise ScenarioError(f"{path} contains {info['dataset']!r}, expected {task!r}")
    if list(info["labels"]) != list(labels):
        raise ScenarioError(f"class order in {path} differs from the dataset")
    return model.float().eval(), info


def shift_waveforms(waveforms: torch.Tensor, max_shift_ms: float, seed: int) -> torch.Tensor:
    if max_shift_ms < 0:
        raise ValueError("max_shift_ms phải không âm")
    max_shift = int(round(max_shift_ms * 16.0))
    if max_shift == 0:
        return waveforms.clone()
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    shifts = torch.randint(-max_shift, max_shift + 1, (len(waveforms),), generator=generator)
    shifted = torch.empty_like(waveforms)
    for index, amount in enumerate(shifts.tolist()):
        value = torch.roll(waveforms[index], amount, dims=-1)
        if amount > 0:
            value[..., :amount] = 0.0
        elif amount < 0:
            value[..., amount:] = 0.0
        shifted[index] = value
    return shifted


def shift_waveforms_exact(waveforms: torch.Tensor, shift_samples: int) -> torch.Tensor:
    """Shift every waveform by an exact sample count and zero-fill the edge.

    The public preprocessing code expresses its time shift in samples.  This
    helper is used by the single-audio experiment where the paper specifies a
    dịch xác định chính xác 20 khung hình.  A positive value moves the
    signal to the right; a negative value moves it to the left.
    """
    length = int(waveforms.shape[-1])
    if abs(int(shift_samples)) >= length:
        return torch.zeros_like(waveforms)
    amount = int(shift_samples)
    output = torch.zeros_like(waveforms)
    if amount > 0:
        output[..., amount:] = waveforms[..., :length - amount]
    elif amount < 0:
        amount = abs(amount)
        output[..., :length - amount] = waveforms[..., amount:]
    else:
        output.copy_(waveforms)
    return output


def stretch_waveforms(waveforms: torch.Tensor, factor: float) -> torch.Tensor:
    if factor <= 0:
        raise ValueError("stretch factor must be positive")
    samples = waveforms.shape[-1]
    # ``factor`` is the requested duration multiplier: 0.8 means 80% of
    # the original duration, while 1.2 means 120%.  Keep the one-second
    # evaluation window by centring the transformed signal and padding or
    # cropping the remainder.
    resized = F.interpolate(waveforms, size=max(1, int(round(samples * factor))),
                            mode="linear", align_corners=False)
    if resized.shape[-1] >= samples:
        left = (resized.shape[-1] - samples) // 2
        return resized[..., left:left + samples]
    padding = samples - resized.shape[-1]
    left = padding // 2
    return F.pad(resized, (left, padding - left))


def add_white_noise(waveforms: torch.Tensor, snr_db: float, seed: int = 59185) -> torch.Tensor:
    """Add deterministic white Gaussian noise at a requested SNR in dB."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn(waveforms.shape, generator=generator, dtype=waveforms.dtype)
    signal_power = waveforms.float().square().mean(dim=-1, keepdim=True).clamp_min(1e-12)
    noise_power = signal_power / (10.0 ** (float(snr_db) / 10.0))
    noise_rms = noise.float().square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    scale = (noise_power.sqrt() / noise_rms).to(waveforms.dtype)
    return waveforms + noise * scale


def circular_descriptor(details: dict[str, torch.Tensor], class_index: int | None = None) -> torch.Tensor:
    """Flatten circular moments into one descriptor per audio.

    ``class_index`` can select the five prototypes for one keyword, which is
    useful for the Figure 4 style single-audio analysis.  Without it, all
    class/prototype moments are concatenated.
    """
    real = details["moment_real"]
    imag = details["moment_imag"]
    if class_index is not None:
        real = real[:, class_index]
        imag = imag[:, class_index]
    return torch.cat(
        (real.flatten(1), imag.flatten(1)),
        dim=1,
    )


def relative_l2(before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
    """Return one relative L2 change value per sample."""
    denominator = before.norm(dim=-1).clamp_min(1e-8)
    return (after - before).norm(dim=-1) / denominator


def train_variant(task: str, root: Path, labels: list[str], config: dict[str, int],
                  device: str, batch_size: int, workers: int, data_seed: int,
                  seeds: list[int], epochs: int, lr: float = 0.003,
                  weight_decay: float = 1e-4, max_train_samples: int = 0,
                  test_store: FeatureStore | None = None) -> dict[str, Any]:
    if epochs <= 0:
        raise ScenarioError("--ablation-epochs must be positive")
    rows = []
    for seed in seeds:
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        loader = build_loader(task, "training", batch_size=batch_size, workers=workers,
                              data_seed=data_seed, root=root)
        validation_loader = build_loader(task, "validation", batch_size=batch_size, workers=workers,
                                         data_seed=data_seed, root=root)
        model = CircleMatch(
            num_classes=len(labels), width=16, depth=2, band_groups=config["bands"],
            circular_states=config["prototypes"], circular_harmonics=config["harmonics"],
            ablation="full",
        ).to(device).float()
        frontend = MelFrontend().to(device).eval()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=lr,
            epochs=epochs,
            steps_per_epoch=max(1, len(loader)),
            pct_start=0.1,
            anneal_strategy="cos",
            div_factor=25.0,
            final_div_factor=1000.0,
        )
        best_accuracy = -1.0
        best_state = None
        for epoch in range(epochs):
            model.train()
            seen = 0
            for waveforms, targets in loader:
                if max_train_samples > 0 and seen >= max_train_samples:
                    break
                if max_train_samples > 0:
                    take = min(len(targets), max_train_samples - seen)
                    waveforms, targets = waveforms[:take], targets[:take]
                seen += len(targets)
                optimizer.zero_grad(set_to_none=True)
                logits = model(frontend(waveforms.to(device)))
                loss = F.cross_entropy(logits, targets.to(device), label_smoothing=0.05)
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite ablation training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                scheduler.step()
            validation_features, validation_targets = [], []
            with torch.inference_mode():
                for validation_waveforms, validation_batch_targets in validation_loader:
                    validation_features.append(frontend(validation_waveforms.to(device)).cpu())
                    validation_targets.append(validation_batch_targets.cpu())
            validation_store = FeatureStore(
                torch.cat(validation_features), torch.cat(validation_targets),
                labels, {}, [],
            )
            validation_metrics = evaluate_features(model, validation_store, device, batch_size)
            if validation_metrics["accuracy"] > best_accuracy:
                best_accuracy = validation_metrics["accuracy"]
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            if epoch == 0 or epoch + 1 == epochs:
                print(f"    hạt giống {seed} | vòng lặp {epoch + 1}/{epochs} | số mẫu huấn luyện={seen} | độ chính xác tập xác thực={validation_metrics['accuracy']:.2f}%", flush=True)
        if best_state is not None:
            model.load_state_dict(best_state, strict=True)
        if test_store is None:
            test_store = load_feature_store(task, root, device, batch_size, workers, data_seed)
        metrics = evaluate_features(model, test_store, device, batch_size)
        rows.append({
            "seed": seed,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "macro_recall": metrics["macro_recall"],
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
        })
        del loader, validation_loader, model, frontend, optimizer, scheduler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    result = {"config": dict(config), "seeds": len(rows), "runs": rows}
    for metric in ("accuracy", "macro_f1", "macro_recall"):
        mean, std = sample_mean_std(row[metric] for row in rows)
        result[f"mean_{metric}"] = mean
        result[f"std_{metric}"] = std
    result["parameters"] = rows[0]["parameters"] if rows else None
    return result


def print_paper_only_baselines(names: Iterable[str], figure: str) -> None:
    print(f"\n{figure} các mốc mô hình tham chiếu:")
    for name in names:
        print(f"  {name:20s} | chỉ có số liệu trong hình bài báo, kho mã này không có checkpoint hay bản cài đặt")

