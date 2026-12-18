"""Huấn luyện margin loss trên đặc trưng CircleMatch có trọng số frame từ kịch bản P."""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from circlematch.datasets import build_dataset
from circlematch.preprocessing import MelFrontend, WaveformPreprocessor
from scenario_common import (
    DEFAULT_DATA_ROOT, DEFAULT_WEIGHTS_ROOT, add_white_noise, configure_terminal,
    load_checked_model, metrics_from_confusion, resolve_checkpoint, resolve_data_root,
)
from scenario_p_frame_reliability import (
    SNRS, TASK, descriptor_logits, frame_reliability, load_split, noise_conditions,
    weighted_descriptor,
)
from scenario_report import show_report


MARGIN_WEIGHTS = (0.25, 0.5, 1.0)
PRIMARY_SNR = 10


def args_from_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--p-report", type=Path, default=Path("results/scenario_p_frame_reliability.json"))
    parser.add_argument("--train-samples", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--output", type=Path, default=Path("results/scenario_q_margin_reliability.json"))
    parser.add_argument("--checkpoint-out", type=Path, default=Path("checkpoints/experiments/D16_frame_margin.pt"))
    args = parser.parse_args()
    if min(args.train_samples, args.epochs, args.batch_size, args.threads, args.lr, args.margin) <= 0:
        parser.error("training sizes, learning rate and margin must be positive")
    if args.output.resolve() == args.checkpoint_out.resolve():
        parser.error("report and checkpoint need distinct output paths")
    for path in (args.output, args.checkpoint_out):
        if path.exists():
            parser.error(f"choose a new output path: {path}")
    return args


def frame_features(model, frontend, waveforms, policy):
    mel = frontend(waveforms)
    original, details = model.forward_with_details(mel)
    log_weight = policy["strength"] * frame_reliability(mel)[policy["cue"]].log()
    descriptor = weighted_descriptor(model.circular_head, details, log_weight, policy["weight_ordered_path"])
    return original, descriptor


@torch.no_grad()
def collect_training(model, frontend, loader, policy, noise_seed):
    descriptors, targets = [], []
    for index, (audio, labels) in enumerate(loader):
        noisy = add_white_noise(audio, PRIMARY_SNR, noise_seed + index)
        for view in (audio, noisy):
            _, features = frame_features(model, frontend, view, policy)
            descriptors.append(features)
            targets.append(labels)
        if (index + 1) % 10 == 0 or index + 1 == len(loader):
            print(f"  Chuẩn bị đặc trưng huấn luyện {index + 1}/{len(loader)} lô", flush=True)
    return torch.cat(descriptors), torch.cat(targets)


@torch.no_grad()
def collect_split(model, frontend, audio, policy, batch_size):
    parts = [frame_features(model, frontend, batch, policy) for batch in audio.split(batch_size)]
    original, descriptors = zip(*parts)
    return torch.cat(original), torch.cat(descriptors)


def score(predictions, targets, classes):
    confusion = torch.bincount(classes * targets + predictions, minlength=classes ** 2).reshape(classes, classes)
    metrics = metrics_from_confusion(confusion)
    del metrics["loss"]
    metrics["confusion_matrix"] = confusion.tolist()
    return metrics


def predict(head, features):
    return descriptor_logits(head, features).argmax(dim=1)


def margin_loss(logits, labels, margin):
    correct = logits.gather(1, labels[:, None]).squeeze(1)
    competitors = logits.masked_fill(F.one_hot(labels, logits.shape[1]).bool(), -torch.inf)
    return F.relu(margin + competitors.amax(dim=1) - correct).mean()


def validation_rank(row):
    return (row["clean_accuracy"] + row["noisy_accuracy"], -row["noisy_far"], -row["epoch"])


def fit_head(original_head, training, validation, args, weight):
    head = deepcopy(original_head)
    params = [*head.phase_scorer.parameters(), head.keyword_bias]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr / 8)
    features, labels = training
    order = torch.Generator().manual_seed(args.seed)
    best, state, history = None, None, []
    for epoch in range(1, args.epochs + 1):
        for indices in torch.randperm(len(labels), generator=order).split(args.batch_size):
            logits = descriptor_logits(head, features[indices])
            targets = labels[indices]
            loss = F.cross_entropy(logits, targets)
            if weight:
                loss = loss + weight * margin_loss(logits, targets, args.margin)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
        with torch.no_grad():
            clean, noisy = [score(predict(head, descriptors), targets, head.num_classes)
                            for descriptors, targets in validation]
        row = {"epoch": epoch, "clean_accuracy": clean["accuracy"],
               "noisy_accuracy": noisy["accuracy"], "noisy_far": noisy["false_alarm_rate"]}
        history.append(row)
        if best is None or validation_rank(row) > validation_rank(best):
            best, state = row, deepcopy(head.state_dict())
    head.load_state_dict(state)
    print(f"  α={weight:g} | vòng lặp {best['epoch']} | sạch {best['clean_accuracy']:.3f}% "
          f"| 10 dB {best['noisy_accuracy']:.3f}% | Tỷ lệ báo nhầm {best['noisy_far']:.3f}%", flush=True)
    return head, {"margin_weight": weight, "best": best, "history": history}


def paired(reference, updated, targets):
    old_correct, new_correct = reference.eq(targets), updated.eq(targets)
    fixed = int((~old_correct & new_correct).sum())
    broken = int((old_correct & ~new_correct).sum())
    return {"fixed": fixed, "broken": broken, "net": fixed - broken}


@torch.no_grad()
def evaluate_test(model, frontend, audio, targets, policy, control_head, margin_head, batch_size):
    logits, descriptors = collect_split(model, frontend, audio, policy, batch_size)
    predictions = {"baseline": logits.argmax(dim=1), "weighted": predict(model.circular_head, descriptors),
                   "control": predict(control_head, descriptors), "margin": predict(margin_head, descriptors)}
    return {**{key: score(value, targets, model.circular_head.num_classes) for key, value in predictions.items()},
            "margin_vs_p": paired(predictions["weighted"], predictions["margin"], targets),
            "margin_vs_control": paired(predictions["control"], predictions["margin"], targets)}


def main():
    configure_terminal()
    args = args_from_cli()
    torch.set_num_threads(args.threads)
    p_report = json.loads(args.p_report.read_text(encoding="utf-8"))
    args.data_seed = p_report["data_seed"]
    policy = p_report["validation"]["selected"]
    root = resolve_data_root(args.data_root, TASK)
    checkpoint = resolve_checkpoint("D16_09.pt", args.weights_root, TASK)
    checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if checksum != p_report["checkpoint_sha256"]:
        raise ValueError("checkpoint differs from the one used in scenario P")
    dataset = build_dataset(TASK, "training", root=root, data_seed=args.data_seed)
    dataset.transform = WaveformPreprocessor(training=False)
    labels = list(dataset.labels)
    model, info = load_checked_model(checkpoint, TASK, labels, "cpu")
    frontend = MelFrontend().eval()
    rng = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(dataset), generator=rng)[:args.train_samples].tolist()
    loader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size)
    print(f"Nạp {len(indices):,} mẫu huấn luyện, mỗi mẫu có bản sạch và bản nhiễu 10 dB.", flush=True)
    train = collect_training(model, frontend, loader, policy, args.seed + 70000)

    print("Đang nạp tập xác thực.", flush=True)
    waveforms, targets, val_labels, val_data = load_split(root, "validation", args)
    if val_labels != labels or val_data["records_sha256"] != p_report["validation"]["data"]["records_sha256"]:
        raise ValueError("validation split differs from scenario P")
    validation = [(collect_split(model, frontend, audio, policy, args.batch_size)[1], targets)
                  for _, audio in noise_conditions(waveforms, p_report["validation_noise_seed"], (PRIMARY_SNR,))]
    del waveforms
    print("Huấn luyện cùng readout, cùng dữ liệu. α=0 là mô hình gốc dùng cross-entropy.", flush=True)
    control_head, control = fit_head(model.circular_head, train, validation, args, 0.0)
    trials = [fit_head(model.circular_head, train, validation, args, weight) for weight in MARGIN_WEIGHTS]
    margin_head, selected = max(trials, key=lambda trial: validation_rank(trial[1]["best"]))
    del train, validation

    print(f"Chọn α={selected['margin_weight']:g}. Đang nạp tập kiểm tra.", flush=True)
    waveforms, targets, test_labels, test_data = load_split(root, "testing", args)
    if test_labels != labels or test_data["order_sha256"] != p_report["test_data"]["order_sha256"]:
        raise ValueError("test samples or order differ from scenario P")
    test = {}
    for condition, audio in noise_conditions(waveforms, p_report["test_noise_seed"], SNRS):
        print(f"Đánh giá {condition}: bốn cấu hình trên cùng {len(targets):,} dạng sóng.", flush=True)
        test[condition] = evaluate_test(model, frontend, audio, targets, policy, control_head, margin_head, args.batch_size)
        for key in ("baseline", "weighted"):
            expected = p_report["test"][condition][key]["accuracy"]
            if abs(test[condition][key]["accuracy"] - expected) > 1e-8:
                raise RuntimeError(f"{condition}: {key} did not reproduce scenario P")

    final_model = deepcopy(model)
    final_model.circular_head.load_state_dict(margin_head.state_dict())
    args.checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.checkpoint_out.with_suffix(".pt.tmp")
    torch.save({"model": final_model.state_dict(), "model_args": final_model.model_args, "labels": labels,
                "dataset": TASK, "frame_reliability_policy": policy, "config": {"data_seed": args.data_seed}}, temporary)
    temporary.replace(args.checkpoint_out)
    report = {
        "dataset": TASK, "checkpoint": str(checkpoint), "checkpoint_sha256": checksum,
        "parameters": info["parameters"], "trainable_parameters": model.circular_head.phase_scorer.weight.numel()
        + model.circular_head.phase_scorer.bias.numel() + model.circular_head.keyword_bias.numel(),
        "p_report": str(args.p_report.resolve()), "frame_reliability_policy": policy,
        "checkpoint_out": str(args.checkpoint_out.resolve()), "data_seed": args.data_seed,
        "train_samples": len(indices), "train_views": ["clean", "white_10db"], "training_seed": args.seed,
        "margin": args.margin, "lr": args.lr, "epochs": args.epochs, "batch_size": args.batch_size,
        "validation": {"data": val_data, "selection": "mean clean and 10 dB accuracy, then lower noisy FAR",
                       "control": control, "selected_margin": selected, "margin_trials": [row for _, row in trials]},
        "test_noise_seed": p_report["test_noise_seed"], "test_data": test_data, "test": test,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    show_report("Q", report)
    print(f"\nKết quả: {args.output.resolve()}\nCheckpoint: {args.checkpoint_out.resolve()}")


if __name__ == "__main__":
    main()
