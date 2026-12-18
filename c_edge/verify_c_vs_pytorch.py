"""End-to-end Verification: PyTorch QuantizedCausalCircleMatch (Branch C) vs. Pure C99 Engine.

Evaluates on ALL 4,890 official GSC v2 test utterances (Clean + White Noise 10 dB):
- Exact accuracy, Macro-F1, Macro-Recall, FAR comparison
- Sample-by-sample prediction agreement & max/mean logit diff
- Pure C99 streaming equivalence (10 frames/step) & future leakage = 0
- Pure C99 vs. PyTorch CPU latency (mean, P50, P95)

Does NOT modify any existing checkpoint or result file in CircleMatch.
"""

from __future__ import annotations

import json
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"d:\cshttt\CircleMatch")
sys.path.insert(0, str(ROOT))

from circlematch.datasets import build_dataset
from circlematch.preprocessing import MelFrontend
from scenario_common import (
    DEFAULT_DATA_ROOT,
    add_white_noise,
    metrics_from_confusion,
    resolve_data_root,
)
from scenario_u_causal_recursive import CausalCircleMatch
from scenario_v_causal_int8_unified import QuantizedCausalCircleMatch

C_DIR = ROOT / "c_edge"
RUNNER = C_DIR / "circlematch_runner.exe"
SRC_CKPT = ROOT / "results" / "kaggle_causal_u" / "outputs" / "CausalCircleMatch_D16_gpu_speed_white_pink.pt"
Q_CKPT = ROOT / "checkpoints" / "int8_export" / "gsc_v2" / "CausalCircleMatch_D16_branchC_INT8_LUT8.pt"
OUT_JSON = C_DIR / "c99_verification_report.json"


def confusion_metrics(preds: np.ndarray, labels: np.ndarray, num_classes: int = 12) -> dict:
    conf = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for t, p in zip(labels.tolist(), preds.tolist()):
        conf[t, p] += 1
    return metrics_from_confusion(conf)


def run_c_runner(feats_np: np.ndarray) -> tuple[np.ndarray, dict]:
    """feats_np: [N, 32, 101] float32 contiguous."""
    in_bin = C_DIR / "_tmp_mel.bin"
    out_bin = C_DIR / "_tmp_logits.bin"
    n = int(feats_np.shape[0])
    with open(in_bin, "wb") as f:
        f.write(struct.pack("<i", n))
        f.write(np.ascontiguousarray(feats_np, dtype=np.float32).tobytes())

    res = subprocess.run([str(RUNNER), str(in_bin), str(out_bin)], capture_output=True, text=True, check=True)
    stdout = res.stdout.strip()
    stats = {}
    for line in stdout.splitlines():
        for m in re.finditer(r"([a-zA-Z0-9_]+)=([0-9eE.+\-]+)", line):
            k, v = m.group(1), m.group(2)
            stats[k] = int(v) if v.isdigit() else float(v)

    with open(out_bin, "rb") as f:
        n_out = struct.unpack("<i", f.read(4))[0]
        assert n_out == n, f"Expected {n} logits, got {n_out}"
        logits_c = np.frombuffer(f.read(), dtype=np.float32).reshape(n, 12).copy()

    in_bin.unlink(missing_ok=True)
    out_bin.unlink(missing_ok=True)
    return logits_c, stats


def main() -> None:
    torch.set_num_threads(1)  # Single-thread CPU for fair comparison with single-thread C99

    src = torch.load(SRC_CKPT, map_location="cpu", weights_only=False)
    qckpt = torch.load(Q_CKPT, map_location="cpu", weights_only=False)
    causal_fp32 = CausalCircleMatch(**src["model_args"])
    qmodel = QuantizedCausalCircleMatch(causal_fp32, frames=101, lut_bits=8)
    qmodel.load_state_dict(qckpt["quantized_state_dict"], strict=True)
    qmodel.eval()
    qmodel.set_quant_mode(True, calibrating=False)

    data_root = resolve_data_root(DEFAULT_DATA_ROOT, "gsc_v2")
    ds = build_dataset("gsc_v2", "testing", root=data_root, data_seed=59185)
    waveforms = torch.stack([ds[i][0] for i in range(len(ds))])
    labels = torch.tensor([ds[i][1] for i in range(len(ds))], dtype=torch.long)
    labels_np = labels.numpy()
    frontend = MelFrontend()

    print(f"Loaded GSC v2 test set: {len(ds)} utterances")

    # Benchmark PyTorch single-sample CPU latency (200 samples)
    with torch.inference_mode():
        sample_feats = frontend(waveforms[:220])
        for i in range(20):
            _ = qmodel(sample_feats[i:i + 1])
        pt_lats = []
        for i in range(20, 220):
            t0 = time.perf_counter()
            _ = qmodel(sample_feats[i:i + 1])
            pt_lats.append((time.perf_counter() - t0) * 1000.0)
    pt_lats.sort()
    pt_latency = {
        "mean_ms": round(sum(pt_lats) / len(pt_lats), 4),
        "p50_ms": round(pt_lats[len(pt_lats) // 2], 4),
        "p95_ms": round(pt_lats[int(len(pt_lats) * 0.95)], 4),
    }

    report: dict = {
        "model": "CausalCircleMatch-D16 Branch C (W8A8 INT8 + Real Sin/Cos LUT-8bit)",
        "test_samples": len(ds),
        "pytorch_cpu_1thread_latency": pt_latency,
        "flash_py_estimate": qckpt["flash"],
        "conditions": {},
    }

    import gc

    for cname in ("clean", "white_10db"):
        wfs = waveforms if cname == "clean" else add_white_noise(waveforms, snr_db=10.0, seed=59186)
        print(f"\n=== Evaluating condition: {cname} ({len(wfs)} samples) ===")
        feats_list = []
        pt_logits_list = []
        with torch.inference_mode():
            for i in range(0, len(wfs), 64):
                f_batch = frontend(wfs[i:i + 64])  # [B, 1, 32, 101]
                l_batch = qmodel(f_batch)
                feats_list.append(f_batch.squeeze(1).numpy())
                pt_logits_list.append(l_batch.numpy())
        if cname != "clean":
            del wfs
            gc.collect()

        feats_np = np.concatenate(feats_list, axis=0)      # [4890, 32, 101]
        logits_pt = np.concatenate(pt_logits_list, axis=0) # [4890, 12]

        logits_c, c_stats = run_c_runner(feats_np)

        preds_pt = logits_pt.argmax(axis=1)
        preds_c = logits_c.argmax(axis=1)
        agree = int((preds_pt == preds_c).sum())
        abs_diff = np.abs(logits_pt - logits_c)

        m_pt = confusion_metrics(preds_pt, labels_np)
        m_c = confusion_metrics(preds_c, labels_np)

        cond_res = {
            "pytorch": {
                "accuracy_pct": round(m_pt["accuracy"], 2),
                "macro_f1_pct": round(m_pt["macro_f1"], 2),
                "macro_recall_pct": round(m_pt["macro_recall"], 2),
                "far_pct": round(m_pt["false_alarm_rate"], 2),
            },
            "c99": {
                "accuracy_pct": round(m_c["accuracy"], 2),
                "macro_f1_pct": round(m_c["macro_f1"], 2),
                "macro_recall_pct": round(m_c["macro_recall"], 2),
                "far_pct": round(m_c["false_alarm_rate"], 2),
            },
            "agreement_count": agree,
            "agreement_pct": round(100.0 * agree / len(labels_np), 4),
            "max_logit_abs_diff": float(abs_diff.max()),
            "mean_logit_abs_diff": float(abs_diff.mean()),
            "c99_runtime_stats": c_stats,
        }
        report["conditions"][cname] = cond_res
        print(f"  PyTorch: Acc={cond_res['pytorch']['accuracy_pct']:.2f}%  FAR={cond_res['pytorch']['far_pct']:.2f}%  F1={cond_res['pytorch']['macro_f1_pct']:.2f}%")
        print(f"  Pure C99: Acc={cond_res['c99']['accuracy_pct']:.2f}%  FAR={cond_res['c99']['far_pct']:.2f}%  F1={cond_res['c99']['macro_f1_pct']:.2f}%")
        print(f"  Agreement: {agree}/{len(labels_np)} ({cond_res['agreement_pct']:.4f}%) | max_diff={cond_res['max_logit_abs_diff']:.2e} | mean_diff={cond_res['mean_logit_abs_diff']:.2e}")
        print(f"  C99 stats: {c_stats}")

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved verification report to {OUT_JSON}")


if __name__ == "__main__":
    main()
