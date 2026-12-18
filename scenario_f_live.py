"""Kịch bản F: nhận diện từ khóa qua micro.

Checkpoint được huấn luyện với đầu vào dài một giây. Bản ghi dài hơn được chia thành các cửa sổ một giây chồng lấn và lấy trung bình xác suất. Dùng --audio để phát lại tệp WAV qua cùng quy trình khi không có micro."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import sounddevice as sd
import soundfile as sf
import torch

from circlematch.preprocessing import MelFrontend, WaveformPreprocessor, load_audio
from circlematch.weights import load_model
from scenario_common import DEFAULT_WEIGHTS_ROOT, ScenarioError, choose_device, configure_terminal, resolve_checkpoint

MODEL_SAMPLE_RATE = 16_000
MODEL_WINDOW_SECONDS = 1.0
MODEL_WINDOW_SAMPLES = int(MODEL_SAMPLE_RATE * MODEL_WINDOW_SECONDS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="D32_01.pt")
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--audio", type=Path, help="phát lại tệp WAV/FLAC thay vì ghi âm")
    parser.add_argument("--record-seconds", type=float, default=1.0)
    parser.add_argument(
        "--stride-seconds",
        type=float,
        default=0.5,
        help="bước trượt giữa các cửa sổ một giây khi bản ghi dài hơn một giây",
    )
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("results") / "live_recording.wav")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def record_microphone(seconds: float, sample_rate: int) -> torch.Tensor:
    if seconds <= 0 or sample_rate <= 0:
        raise ScenarioError("record-seconds and sample-rate must be positive")
    frames = int(round(seconds * sample_rate))
    try:
        print(f"Đang thu âm trong {seconds:.2f}s ở {sample_rate} Hz... hãy nói một từ khóa.", flush=True)
        audio = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="float32")
        sd.wait()
    except Exception as error:
        raise ScenarioError(f"microphone recording failed: {error}") from error
    return torch.from_numpy(audio.T.copy())


def make_windows(waveform: torch.Tensor, window_samples: int, stride_samples: int) -> torch.Tensor:
    """Create padded, overlapping fixed-size windows covering the recording."""
    if waveform.ndim != 2 or waveform.shape[0] != 1:
        raise ScenarioError("waveform must have shape [1, samples]")
    if window_samples <= 0 or stride_samples <= 0:
        raise ScenarioError("window and stride lengths must be positive")
    length = waveform.shape[-1]
    if length <= window_samples:
        return torch.nn.functional.pad(waveform, (0, window_samples - length)).unsqueeze(0)
    starts = list(range(0, length - window_samples + 1, stride_samples))
    last_start = length - window_samples
    if starts[-1] != last_start:
        starts.append(last_start)
    return torch.stack([waveform[..., start:start + window_samples] for start in starts], dim=0)


@torch.inference_mode()
def predict(model, frontend, labels: list[str], waveform: torch.Tensor,
            device: str, top_k: int) -> list[tuple[str, float]]:
    prepared = WaveformPreprocessor(training=False)(waveform).unsqueeze(0).to(device)
    scores = model(frontend(prepared)).float().softmax(dim=-1)[0]
    values, indices = scores.topk(min(top_k, len(labels)))
    return [(labels[int(index)], float(value)) for value, index in zip(values, indices)]


@torch.inference_mode()
def predict_windows(model, frontend, labels: list[str], windows: torch.Tensor,
                    device: str) -> torch.Tensor:
    """Return one probability vector per one-second window."""
    scores = model(frontend(windows.to(device))).float().softmax(dim=-1)
    return scores


def main() -> int:
    configure_terminal()
    args = parse_args()
    try:
        if args.threads <= 0 or args.top_k <= 0 or args.record_seconds <= 0:
            raise ScenarioError("record-seconds, threads and top-k must be positive")
        if args.stride_seconds <= 0:
            raise ScenarioError("stride-seconds must be positive")
        if args.sample_rate != MODEL_SAMPLE_RATE:
            raise ScenarioError(
                f"sample-rate must be {MODEL_SAMPLE_RATE} Hz because the checkpoint expects 16 kHz input"
            )
        args.device = choose_device(args.device)
        torch.set_num_threads(args.threads)
        checkpoint = resolve_checkpoint(args.checkpoint, args.weights_root, "gsc_v2")
        model, info = load_model(checkpoint, args.device)
        model.eval()
        frontend = MelFrontend().to(args.device).eval()
        if args.audio is None:
            waveform = record_microphone(args.record_seconds, args.sample_rate)
            output = args.output if args.output.is_absolute() else Path(__file__).resolve().parent / args.output
            output.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(output), waveform.squeeze(0).numpy(), args.sample_rate)
            source = f"microphone -> {output.resolve()}"
        else:
            if not args.audio.is_file():
                raise FileNotFoundError(args.audio)
            waveform = load_audio(args.audio)
            source = str(args.audio.resolve())
        window_samples = MODEL_WINDOW_SAMPLES
        stride_samples = int(round(MODEL_SAMPLE_RATE * args.stride_seconds))
        windows = make_windows(waveform, window_samples, stride_samples)
        started = time.perf_counter()
        window_scores = predict_windows(model, frontend, info["labels"], windows, args.device)
        scores = window_scores.mean(dim=0)
        values, indices = scores.topk(min(args.top_k, len(info["labels"])))
        predictions = [(info["labels"][int(index)], float(value)) for value, index in zip(values, indices)]
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        print("=" * 84)
        print("KỊCH BẢN F — NHẬN DIỆN TỪ KHÓA TRỰC TIẾP")
        print("=" * 84)
        print(f"Nguồn: {source}")
        print(f"Checkpoint: {checkpoint.name} | số tham số={info['parameters']:,} | thiết bị={args.device}")
        print(f"Đầu vào: {waveform.shape[-1] / MODEL_SAMPLE_RATE:.3f}s | cửa sổ={windows.shape[0]} x {MODEL_WINDOW_SECONDS:.3f}s | bước trượt={args.stride_seconds:.3f}s | suy luận={elapsed_ms:.2f} ms")
        if windows.shape[0] > 1:
            print("Dự đoán trên từng cửa sổ:")
            for window_index, window_score in enumerate(window_scores, 1):
                label_index = int(window_score.argmax())
                print(f"  cửa sổ {window_index:02d}: {info['labels'][label_index]}")
        print("Các dự đoán có điểm cao nhất:")
        for rank, (label, score) in enumerate(predictions, 1):
            print(f"  {rank}. {label:16s} {score * 100.0:6.2f}%")
        print(f"Từ khóa được nhận diện: {predictions[0][0]}")
        return 0
    except (ScenarioError, FileNotFoundError, OSError, RuntimeError, ValueError, FloatingPointError) as error:
        print(f"[LỖI] {type(error).__name__}: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
