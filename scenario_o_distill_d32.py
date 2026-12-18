"""Chưng cất ba checkpoint CircleMatch D32 thành một D32 trên GSC v2."""

import argparse
import json
import math
import random
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from circlematch.datasets import build_dataset, build_loader
from circlematch.preprocessing import MelFrontend
from scenario_common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_WEIGHTS_ROOT,
    configure_terminal,
    load_checked_model,
    metrics_from_confusion,
    resolve_checkpoint,
    resolve_data_root,
)
from scenario_report import PAPER_GSC_V2, show_report


TASK = "gsc_v2"
TEACHERS = ("D32_01.pt", "D32_02.pt", "D32_03.pt")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--train-samples", type=int, default=12000)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--data-seed", type=int, default=59185)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--distill-weight", type=float, default=0.75)
    parser.add_argument("--output", type=Path, default=Path("results/scenario_o_distill_d32.json"))
    parser.add_argument("--checkpoint-out", type=Path, default=Path("checkpoints/experiments/D32_distilled.pt"))
    args = parser.parse_args()
    if min(args.train_samples, args.epochs, args.batch_size, args.threads) < 1:
        parser.error("sample count, epochs, batch size and threads must be positive")
    if args.lr <= 0 or args.temperature <= 0 or not 0 < args.distill_weight <= 1:
        parser.error("learning rate and temperature must be positive and distill weight must be in (0, 1]")
    return args


@torch.no_grad()
def collect_features(loader, frontend, teachers=(), temperature=1.0):
    feature_batches, label_batches, soft_batches = [], [], []
    for batch_index, (waveforms, targets) in enumerate(loader, 1):
        features = frontend(waveforms)
        feature_batches.append(features)
        label_batches.append(targets)
        if teachers:
            soft_batches.append(ensemble_probabilities(teachers, features, temperature))
            if batch_index % 20 == 0 or batch_index == len(loader):
                print(f"  Nhãn mềm: {batch_index}/{len(loader)} lô", flush=True)
    soft = torch.cat(soft_batches) if soft_batches else None
    return torch.cat(feature_batches), torch.cat(label_batches), soft


def ensemble_probabilities(models, features, temperature):
    return torch.stack([(model(features) / temperature).softmax(dim=1) for model in models]).mean(dim=0)


@torch.no_grad()
def predict(models, features, batch_size):
    if len(models) == 1:
        return torch.cat([models[0](batch).argmax(dim=1) for batch in features.split(batch_size)])
    return torch.cat([ensemble_probabilities(models, batch, 1.0).argmax(dim=1)
                      for batch in features.split(batch_size)])


def train_student(original, train, validation, args, distill_weight):
    features, targets, soft_targets = train
    val_features, val_targets, _ = validation
    student = deepcopy(original)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr / 6)
    order = torch.Generator().manual_seed(args.seed)
    torch.manual_seed(args.seed)
    best_correct = -1
    history = []
    for epoch in range(1, args.epochs + 1):
        student.train()
        for indices in torch.randperm(len(targets), generator=order).split(args.batch_size):
            logits = student(features[indices])
            loss = F.cross_entropy(logits, targets[indices])
            if distill_weight:
                soft_loss = F.kl_div(
                    (logits / args.temperature).log_softmax(dim=1), soft_targets[indices],
                    reduction="batchmean",
                ) * args.temperature ** 2
                loss = (1 - distill_weight) * loss + distill_weight * soft_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            optimizer.step()
        scheduler.step()
        student.eval()
        correct = int(predict((student,), val_features, args.batch_size).eq(val_targets).sum())
        accuracy = 100 * correct / len(val_targets)
        history.append({"epoch": epoch, "accuracy": accuracy, "correct": correct})
        print(f"  Vòng lặp {epoch}/{args.epochs} | tập xác thực {accuracy:.3f}%", flush=True)
        if correct > best_correct:
            best_correct = correct
            best_epoch = epoch
            best_state = deepcopy(student.state_dict())
    student.load_state_dict(best_state)
    return student, {"best_epoch": best_epoch, "history": history}


def metrics(predictions, targets, classes):
    confusion = torch.bincount(targets * classes + predictions, minlength=classes ** 2).reshape(classes, classes)
    result = metrics_from_confusion(confusion)
    del result["loss"]
    return result


def paired_result(before, after, targets):
    old, new = before.eq(targets), after.eq(targets)
    fixed, broken = int((~old & new).sum()), int((old & ~new).sum())
    discordant = fixed + broken
    probability = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(fixed, broken) + 1))
                      / (1 << discordant))
    return {"fixed": fixed, "broken": broken, "net": fixed - broken,
            "delta_pp": 100 * (fixed - broken) / len(targets), "mcnemar_exact_p": probability}


def main():
    configure_terminal()
    args = parse_args()
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    root = resolve_data_root(args.data_root, TASK)
    training = build_dataset(TASK, "training", root=root, data_seed=args.data_seed)
    labels = list(training.labels)
    checkpoint_paths = [resolve_checkpoint(name, args.weights_root, TASK) for name in TEACHERS]
    if args.output.resolve() == args.checkpoint_out.resolve():
        raise ValueError("report and checkpoint need distinct output paths")
    for path in (args.output, args.checkpoint_out):
        if path.exists():
            raise FileExistsError(f"Choose a new output path: {path}")
    teachers = [load_checked_model(path, TASK, labels, "cpu")[0] for path in checkpoint_paths]
    original = teachers[0]
    rng = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(training), generator=rng)[:args.train_samples].tolist()
    frontend = MelFrontend().eval()
    train_loader = DataLoader(Subset(training, indices), batch_size=args.batch_size)
    print(f"Tạo nhãn mềm từ 3 checkpoint trên {len(indices):,} mẫu huấn luyện.", flush=True)
    train = collect_features(train_loader, frontend, teachers, args.temperature)

    val_loader = build_loader(TASK, "validation", root=root, batch_size=args.batch_size, data_seed=args.data_seed)
    validation = collect_features(val_loader, frontend)
    original_val = 100 * predict((original,), validation[0], args.batch_size).eq(validation[1]).float().mean().item()
    print(f"Độ chính xác gốc trên tập xác thực: {original_val:.3f}%", flush=True)
    print("Tinh chỉnh mô hình gốc bằng nhãn thật.", flush=True)
    control, control_history = train_student(original, train, validation, args, 0.0)
    print("Tinh chỉnh bằng nhãn thật và xác suất từ ba giáo viên.", flush=True)
    distilled, distilled_history = train_student(original, train, validation, args, args.distill_weight)
    del train, validation

    print("Đánh giá các cấu hình đã chọn trên tập kiểm tra.", flush=True)
    test_loader = build_loader(TASK, "testing", root=root, batch_size=args.batch_size, data_seed=args.data_seed)
    test_features, test_targets, _ = collect_features(test_loader, frontend)
    groups = {"original": (original,), "control": (control,), "distilled": (distilled,), "ensemble": teachers}
    predictions = {key: predict(models, test_features, args.batch_size) for key, models in groups.items()}
    report = {
        "dataset": TASK,
        "paper_table_1_d32": {"accuracy_mean": PAPER_GSC_V2["D32"][0], "accuracy_sd": PAPER_GSC_V2["D32"][1],
                               "parameters": PAPER_GSC_V2["D32"][2]},
        "teacher_checkpoints": [str(path) for path in checkpoint_paths],
        "parameters": {key: sum(p.numel() for model in models for p in model.parameters()) for key, models in groups.items()},
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "training": {"source": training.provenance(), "samples_used": len(indices), "views_per_sample": 1},
        "validation": {"source": val_loader.dataset.provenance(), "original_accuracy": original_val,
                       "control": control_history, "distilled": distilled_history},
        "test_source": test_loader.dataset.provenance(),
        "test": {key: metrics(value, test_targets, len(labels)) for key, value in predictions.items()},
        "paired": {
            "distilled_vs_original": paired_result(predictions["original"], predictions["distilled"], test_targets),
            "distilled_vs_control": paired_result(predictions["control"], predictions["distilled"], test_targets),
        },
    }
    args.checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.checkpoint_out.with_suffix(".pt.tmp")
    torch.save({"model": distilled.state_dict(), "model_args": distilled.model_args, "labels": labels,
                "dataset": TASK, "training_method": "scenario_o_distill_d32",
                "config": {"data_seed": args.data_seed}}, temporary)
    temporary.replace(args.checkpoint_out)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    show_report("O", report)
    print(f"\nKết quả: {args.output.resolve()}\nCheckpoint: {args.checkpoint_out.resolve()}")


if __name__ == "__main__":
    main()
