"""Optional external baselines for the MSWC comparison.

The AST checkpoint is pretrained on AudioSet, so its original 527-class
classifier is not comparable to MSWC.  This module freezes the AST backbone,
extracts embeddings, and trains a fresh linear head on the selected MSWC
training split.  The split and preprocessing come from this repository.
"""

from __future__ import annotations

import gc
import random
import statistics
from pathlib import Path

import torch
import torch.nn as nn
from transformers import ASTFeatureExtractor, ASTModel, HubertModel, Wav2Vec2FeatureExtractor

from circlematch.datasets import build_loader
from scenario_common import resolve_data_root


class LinearHead(nn.Module):
    def __init__(self, input_dim: int, classes: int) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features)


def _take_batch(waveforms: torch.Tensor, targets: torch.Tensor,
                remaining: int | None) -> tuple[torch.Tensor, torch.Tensor]:
    if remaining is None:
        return waveforms, targets
    take = min(int(remaining), len(targets))
    return waveforms[:take], targets[:take]


@torch.inference_mode()
def extract_ast(model: ASTModel, extractor: ASTFeatureExtractor,
                waveforms: torch.Tensor, device: str) -> torch.Tensor:
    # ASTFeatureExtractor expects 16-kHz mono waveforms and returns
    # [batch, time, mel]. The repository loader already resamples/pads to 1 s.
    raw = waveforms.squeeze(1).cpu().numpy()
    inputs = extractor(raw, sampling_rate=16000, return_tensors="pt")
    values = inputs["input_values"].to(device)
    output = model(input_values=values).last_hidden_state
    # Drop the special token and average patch embeddings.
    return output[:, 1:, :].mean(dim=1).float().cpu()


@torch.inference_mode()
def extract_distilhubert(model: HubertModel, extractor: Wav2Vec2FeatureExtractor,
                         waveforms: torch.Tensor, device: str) -> torch.Tensor:
    """Extract a fixed vector by mean pooling DistilHuBERT frame states."""
    raw = waveforms.squeeze(1).cpu().numpy()
    inputs = extractor(raw, sampling_rate=16000, return_tensors="pt",
                       padding=True)
    values = inputs["input_values"].to(device)
    output = model(input_values=values).last_hidden_state
    return output.mean(dim=1).float().cpu()


def _collect_embeddings(model, extractor, loader, device: str, max_samples: int = 0,
                        extract_fn=extract_ast):
    features, targets = [], []
    remaining = max_samples if max_samples > 0 else None
    for waveforms, batch_targets in loader:
        waveforms, batch_targets = _take_batch(waveforms, batch_targets, remaining)
        if not len(batch_targets):
            break
        features.append(extract_fn(model, extractor, waveforms, device))
        targets.append(batch_targets.long().cpu())
        if remaining is not None:
            remaining -= len(batch_targets)
            if remaining <= 0:
                break
    if not targets:
        raise RuntimeError("empty split while extracting AST embeddings")
    return torch.cat(features), torch.cat(targets)


def run_ast_linear_probe(data_root: Path, device: str = "cpu", threads: int = 4,
                        batch_size: int = 32, workers: int = 0, epochs: int = 5,
                        seed: int = 59185, max_train_samples: int = 0,
                        max_test_samples: int = 0) -> dict[str, float | int | str]:
    if epochs <= 0 or batch_size <= 0 or workers < 0:
        raise ValueError("epochs/batch-size must be positive and workers cannot be negative")
    torch.set_num_threads(threads)
    random.seed(seed)
    torch.manual_seed(seed)
    root = resolve_data_root(data_root, "mswc_en")
    model_dir = Path(__file__).resolve().parent / "baselines" / "ast_audioset"
    extractor = ASTFeatureExtractor.from_pretrained(model_dir, local_files_only=True)
    backbone = ASTModel.from_pretrained(model_dir, local_files_only=True).to(device).eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)

    train_loader = build_loader("mswc_en", "training", batch_size=batch_size,
                               workers=workers, data_seed=seed, root=root)
    test_loader = build_loader("mswc_en", "testing", batch_size=batch_size,
                              workers=workers, data_seed=seed, root=root)
    train_features, train_targets = _collect_embeddings(
        backbone, extractor, train_loader, device, max_train_samples)
    test_features, test_targets = _collect_embeddings(
        backbone, extractor, test_loader, device, max_test_samples)
    head = LinearHead(train_features.shape[1], len(train_loader.dataset.labels)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)
    for epoch in range(epochs):
        head.train()
        order = torch.randperm(len(train_targets), generator=torch.Generator().manual_seed(seed + epoch))
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            logits = head(train_features[index].to(device))
            loss = nn.functional.cross_entropy(logits, train_targets[index].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    head.eval()
    with torch.inference_mode():
        predictions = []
        for start in range(0, len(test_targets), batch_size):
            predictions.append(head(test_features[start:start + batch_size].to(device)).argmax(1).cpu())
    predictions = torch.cat(predictions)
    accuracy = float((predictions == test_targets).float().mean().item() * 100.0)
    backbone_parameters = int(sum(parameter.numel() for parameter in backbone.parameters()))
    head_parameters = int(sum(parameter.numel() for parameter in head.parameters()))
    result = {
        "baseline": "AST-AudioSet-linear-probe",
        "dataset": "mswc_en",
        "train_samples": int(len(train_targets)),
        "test_samples": int(len(test_targets)),
        "epochs": int(epochs),
        "parameters": backbone_parameters + head_parameters,
        "backbone_parameters": backbone_parameters,
        "head_parameters": head_parameters,
        "total_parameters": backbone_parameters + head_parameters,
        "accuracy": accuracy,
        "status": "partial" if max_train_samples or max_test_samples else "ok",
    }
    del train_loader, test_loader, backbone, head, train_features, test_features
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def run_distilhubert_linear_probe(data_root: Path, device: str = "cpu", threads: int = 4,
                                  batch_size: int = 32, workers: int = 0, epochs: int = 5,
                                  seed: int = 59185, max_train_samples: int = 0,
                                  max_test_samples: int = 0) -> dict[str, float | int | str]:
    """Evaluate the public ntu-spml/distilhubert backbone with a new MSWC head."""
    if epochs <= 0 or batch_size <= 0 or workers < 0:
        raise ValueError("epochs/batch-size must be positive and workers cannot be negative")
    torch.set_num_threads(threads)
    random.seed(seed)
    torch.manual_seed(seed)
    root = resolve_data_root(data_root, "mswc_en")
    model_dir = Path(__file__).resolve().parent / "baselines" / "distilhubert"
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_dir, local_files_only=True)
    backbone = HubertModel.from_pretrained(model_dir, local_files_only=True).to(device).eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)

    train_loader = build_loader("mswc_en", "training", batch_size=batch_size,
                               workers=workers, data_seed=seed, root=root)
    test_loader = build_loader("mswc_en", "testing", batch_size=batch_size,
                              workers=workers, data_seed=seed, root=root)
    train_features, train_targets = _collect_embeddings(
        backbone, extractor, train_loader, device, max_train_samples,
        extract_fn=extract_distilhubert)
    test_features, test_targets = _collect_embeddings(
        backbone, extractor, test_loader, device, max_test_samples,
        extract_fn=extract_distilhubert)
    head = LinearHead(train_features.shape[1], len(train_loader.dataset.labels)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)
    for epoch in range(epochs):
        head.train()
        order = torch.randperm(len(train_targets), generator=torch.Generator().manual_seed(seed + epoch))
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            logits = head(train_features[index].to(device))
            loss = nn.functional.cross_entropy(logits, train_targets[index].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    head.eval()
    with torch.inference_mode():
        predictions = torch.cat([
            head(test_features[start:start + batch_size].to(device)).argmax(1).cpu()
            for start in range(0, len(test_targets), batch_size)
        ])
    accuracy = float((predictions == test_targets).float().mean().item() * 100.0)
    backbone_parameters = int(sum(parameter.numel() for parameter in backbone.parameters()))
    head_parameters = int(sum(parameter.numel() for parameter in head.parameters()))
    result = {
        "baseline": "DistilHuBERT-linear-probe",
        "dataset": "mswc_en",
        "train_samples": int(len(train_targets)),
        "test_samples": int(len(test_targets)),
        "epochs": int(epochs),
        "backbone_parameters": backbone_parameters,
        "head_parameters": head_parameters,
        "total_parameters": backbone_parameters + head_parameters,
        "accuracy": accuracy,
        "status": "partial" if max_train_samples or max_test_samples else "ok",
    }
    del train_loader, test_loader, backbone, head, train_features, test_features
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result
