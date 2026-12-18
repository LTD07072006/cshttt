"""Train missing models/seeds from Paper Table 2 on Google Colab or local GPU.

This script covers:
1. 'mean_linear': The missing 'Mean pooling + linear' baseline from Table 2
   (2,412 parameters, exactly matches encoder width 16 + 12-class linear head).
2. 'ablations': The missing seeds (seeds 3, 4, 5) for the 4 public ablation groups
   (dense_bands, no_circular, no_cross, no_path).
3. 'all': Trains both the baseline and the missing ablation seeds.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from circlematch.datasets import DATASET_FOLDERS, build_loader
from circlematch.evaluation import evaluate
from circlematch.models.model import CircleMatch
from circlematch.models.encoder import group_bands
from circlematch.preprocessing import MelFrontend


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_DIR.parent / "DATA"


class TeeStream:
    """Write console output to the notebook and a line-buffered log file."""

    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, value: str) -> int:
        for stream in self.streams:
            stream.write(value)
            stream.flush()
        return len(value)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()

    def isatty(self) -> bool:
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)

    @property
    def encoding(self) -> str:
        return getattr(self.streams[0], "encoding", "utf-8")


class MeanPoolingLinearBaseline(nn.Module):
    """Mean pooling + linear classifier baseline (Table 2 in paper).

    Parameters: 2,208 (Circle-D16 encoder) + 204 (16 -> 12 linear classifier) = 2,412.
    """

    def __init__(self, num_classes: int = 12, width: int = 16, depth: int = 2) -> None:
        super().__init__()
        base = CircleMatch(num_classes=num_classes, width=width, depth=depth)
        self.frontend = base.frontend
        self.frontend_expansion = base.frontend_expansion
        self.band_groups = base.band_groups
        self.band_projection = base.band_projection
        self.latent_projection = base.latent_projection
        self.blocks = base.blocks
        self.interblock_shuffle = base.interblock_shuffle
        self.classifier = nn.Linear(width, num_classes)

        self.model_args = {
            "model_type": "mean_pooling_linear",
            "num_classes": num_classes,
            "width": width,
            "depth": depth,
            "parameters": 2412,
        }

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        state = self.frontend(features)
        state = self.frontend_expansion(state)
        state = group_bands(state, self.band_groups)
        state = self.band_projection(state)
        state = self.latent_projection(state)
        for block in self.blocks:
            state = block(state)
        # Global mean pooling over temporal frames [B, width, T] -> [B, width]
        pooled = state.mean(dim=-1)
        return self.classifier(pooled)


def save_atomic(path: Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    temp.replace(path)


def train_single_epoch(model, frontend, loader, optimizer, scheduler, scaler, args):
    model.train()
    loss_sum = correct = samples = 0

    for waveforms, targets in loader:
        waveforms = waveforms.to(args.device, non_blocking=True)
        targets = targets.to(args.device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        features = frontend(waveforms)

        with torch.autocast(
            device_type=torch.device(args.device).type,
            enabled=scaler.is_enabled(),
        ):
            logits = model(features)
            loss = F.cross_entropy(
                logits,
                targets,
                label_smoothing=args.label_smoothing,
            )

        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        prev_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()

        if scaler.get_scale() >= prev_scale:
            scheduler.step()

        batch_count = targets.numel()
        samples += batch_count
        loss_sum += loss.item() * batch_count
        correct += (logits.argmax(1) == targets).sum().item()

    return {
        "loss": loss_sum / samples,
        "accuracy": 100.0 * correct / samples,
        "samples": samples,
    }


def run_training_experiment(model, name: str, seed: int, output_dir: Path, args, loaders):
    labels = list(loaders["training"].dataset.labels)
    frontend = MelFrontend().to(args.device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=len(loaders["training"]),
        pct_start=0.1,
        anneal_strategy="cos",
        div_factor=25.0,
        final_div_factor=1000.0,
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=args.amp and torch.device(args.device).type == "cuda",
    )

    best_val_acc = -1.0
    best_epoch = 0
    best_path = output_dir / f"{name}_best.pt"
    last_path = output_dir / f"{name}_last.pt"

    print(f"\n---> Training: {name} | Seed: {seed} | Params: {sum(p.numel() for p in model.parameters())}")
    print(f"     Saving to: {best_path}")

    start_time = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        ep_start = time.perf_counter()
        train_res = train_single_epoch(
            model, frontend, loaders["training"], optimizer, scheduler, scaler, args
        )
        val_res = evaluate(model, frontend, loaders["validation"], args.device)
        ep_time = time.perf_counter() - ep_start

        snapshot = {
            "model": model.state_dict(),
            "model_args": model.model_args,
            "labels": labels,
            "seed": seed,
            "epoch": epoch,
            "val_accuracy": val_res["accuracy"],
            "val_f1": val_res["macro_f1"],
        }

        if val_res["accuracy"] > best_val_acc:
            best_val_acc = val_res["accuracy"]
            best_epoch = epoch
            save_atomic(best_path, {**snapshot, "tag": "best_val"})

        save_atomic(last_path, {**snapshot, "tag": "last_epoch"})

        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            print(
                f"  Epoch {epoch:3d}/{args.epochs:3d} | "
                f"Train: {train_res['accuracy']:6.2f}% | "
                f"Val: {val_res['accuracy']:6.2f}% (Best: {best_val_acc:6.2f}% @ ep {best_epoch}) | "
                f"{ep_time:4.1f}s",
                flush=True,
            )

    total_time = time.perf_counter() - start_time
    print(f"Finished {name} in {total_time/60:.1f} mins. Best val: {best_val_acc:.2f}% (epoch {best_epoch})")

    # Evaluate on Test split if test loader is available
    if "testing" in loaders:
        print(f"Evaluating {name} on official TEST set using best checkpoint...")
        best_ckpt = torch.load(best_path, map_location=args.device)
        model.load_state_dict(best_ckpt["model"])
        test_res = evaluate(model, frontend, loaders["testing"], args.device)
        print(f"*** TEST RESULT ({name}) ***: Accuracy: {test_res['accuracy']:.2f}% | Macro-F1: {test_res['macro_f1']:.2f}%")
        return {"best_val": best_val_acc, "test_acc": test_res["accuracy"], "test_f1": test_res["macro_f1"]}

    return {"best_val": best_val_acc}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        choices=("mean_linear", "ablations", "all"),
        default="mean_linear",
        help="What to train: 'mean_linear' (baseline), 'ablations' (missing seeds), or 'all'",
    )
    parser.add_argument("--dataset", choices=tuple(DATASET_FOLDERS), default="gsc_v2")
    parser.add_argument("--root", type=Path, default=None, help="Root folder of dataset")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_DIR / "checkpoints_missing",
        help="Output directory for checkpoints",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[59185, 59186, 59187, 59188, 59189],
        help="Seeds to run (default: 5 seeds 59185..59189)",
    )
    parser.add_argument("--skip-testing", action="store_true", help="Skip evaluating test set after training")
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Also write stdout/stderr to this file while keeping output in the notebook",
    )
    args = parser.parse_args()

    if args.log_file is None:
        _run(args)
        return

    log_path = args.log_file.expanduser().resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # Append so a reconnect/restart does not erase the part of the run already saved.
    with log_path.open("a", encoding="utf-8", buffering=1) as handle:
        stream = TeeStream(sys.stdout, handle)
        error_stream = TeeStream(sys.stderr, handle)
        with redirect_stdout(stream), redirect_stderr(error_stream):
            _run(args)


def _run(args):

    output_dir = args.output.resolve() / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("CircleMatch — Google Colab Missing Models / Seeds Training Script")
    print("=" * 80)
    print(f"Target:       {args.target}")
    print(f"Dataset:      {args.dataset}")
    print(f"Device:       {args.device} (AMP: {args.amp})")
    print(f"Epochs:       {args.epochs} | Batch Size: {args.batch_size} | LR: {args.lr}")
    print(f"Output:       {output_dir}")
    print(f"Seeds:        {args.seeds}")
    print("=" * 80)

    # Build Loaders
    subsets = ["training", "validation"]
    if not args.skip_testing:
        subsets.append("testing")

    loaders = {
        sub: build_loader(
            args.dataset,
            sub,
            batch_size=args.batch_size,
            workers=args.num_workers,
            data_seed=59185,
            root=args.root,
        )
        for sub in subsets
    }

    summary = {}

    # 1. Train Mean pooling + linear baseline
    if args.target in ("mean_linear", "all"):
        print("\n========================================================")
        print("STAGE 1: Training Mean pooling + linear baseline (Table 2)")
        print("Paper Target: 92.06 +/- 0.47% | 2,412 parameters")
        print("========================================================")
        summary["mean_linear"] = []

        for idx, seed in enumerate(args.seeds, 1):
            random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            model = MeanPoolingLinearBaseline(num_classes=12, width=16, depth=2).to(args.device)
            res = run_training_experiment(
                model=model,
                name=f"D16_mean_linear_{idx:02d}",
                seed=seed,
                output_dir=output_dir,
                args=args,
                loaders=loaders,
            )
            summary["mean_linear"].append(res)

    # 2. Train Missing Ablation Seeds (seeds 3, 4, 5)
    if args.target in ("ablations", "all"):
        print("\n========================================================")
        print("STAGE 2: Training Missing Ablation Seeds (Table 2)")
        print("Ablations: dense_bands, no_circular, no_cross, no_path")
        print("========================================================")

        ablation_tasks = [
            ("dense_bands", "D16_dense_bands"),
            ("no_circular", "D16_no_circular"),
            ("no_cross", "D16_no_cross"),
            ("no_path", "D16_no_path"),
        ]

        # Use seeds starting from index 3 (seeds 3, 4, 5) or specified seeds
        ablation_seeds = args.seeds if len(args.seeds) <= 3 else args.seeds[2:5]

        for ablation_type, prefix in ablation_tasks:
            summary[ablation_type] = []
            for seed_offset, seed in enumerate(ablation_seeds, 3):
                random.seed(seed)
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)

                model = CircleMatch(
                    num_classes=12,
                    width=16,
                    depth=2,
                    ablation=ablation_type,
                ).to(args.device)

                res = run_training_experiment(
                    model=model,
                    name=f"{prefix}_{seed_offset:02d}",
                    seed=seed,
                    output_dir=output_dir,
                    args=args,
                    loaders=loaders,
                )
                summary[ablation_type].append(res)

    print("\n" + "=" * 80)
    print("ALL TRAINING RUNS COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    for group, runs in summary.items():
        if runs and "test_acc" in runs[0]:
            accs = [r["test_acc"] for r in runs]
            mean_acc = sum(accs) / len(accs)
            print(f"  {group:18s}: {mean_acc:.2f}% across {len(accs)} run(s) -> {accs}")


if __name__ == "__main__":
    main()
