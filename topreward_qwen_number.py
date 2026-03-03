"""
Numeric-logit variant of TOPReward.

Instead of probing log p("True"), this module asks the VLM a counting
question and computes the expected value E[n] = sum_n n * p(n) over the
answer tokens {"0", "1", "2", …, N}, yielding a continuous progress
signal grounded in the predicted count.

Prompt:
  "<video> The above video shows a robot manipulation trajectory.
   How many blocks have been moved from the left post to the right post?
   The answer is: "

Then we extract softmax over the digit tokens {0..N} and compute
the probability-weighted average.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

VIDEO_PLACEHOLDER = "<|vision_start|><|video_pad|><|vision_end|>"

PROMPT_TEMPLATE = (
    "{video_placeholder} The above video shows a robot manipulation trajectory. "
    "{question} The answer is: "
)

DEFAULT_QUESTION = (
    "How many blocks have been moved from the left post to the right post?"
)


# ===================================================================
# Shared helpers (same as topreward_qwen.py)
# ===================================================================

def _model_device(model: Any) -> torch.device:
    return next(model.parameters()).device


def _to_device(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(x, device) for x in obj)
    return obj


_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def _load_frames_from_directory(directory: Path) -> list[Image.Image]:
    paths = sorted(
        p for p in directory.iterdir()
        if p.suffix.lower() in _IMAGE_EXTENSIONS
    )
    if not paths:
        raise RuntimeError(f"No image files found in {directory}")
    return [Image.open(p).convert("RGB") for p in paths]


def _load_frames_from_video_file(filepath: Path) -> list[Image.Image]:
    path_str = str(filepath.resolve())
    try:
        from decord import VideoReader, cpu as decord_cpu
        vr = VideoReader(path_str, ctx=decord_cpu(0))
        n = len(vr)
        if n == 0:
            raise ValueError("decord reported 0 frames")
        frames_np = vr.get_batch(list(range(n))).asnumpy()
        return [Image.fromarray(f) for f in frames_np]
    except ImportError:
        pass
    except Exception as e:
        logger.debug("decord failed for %s: %s; trying OpenCV", filepath, e)

    try:
        import cv2
    except ImportError:
        raise RuntimeError(
            f"Could not decode video {filepath}. "
            "pip install opencv-python-headless"
        ) from None

    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {filepath}")
    frames = []
    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from video: {filepath}")
    return frames


def load_video_frames(video_path: str) -> list[Image.Image]:
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video path not found: {video_path}")
    if path.is_dir():
        return _load_frames_from_directory(path)
    return _load_frames_from_video_file(path)


def sample_prefix_lengths(total_frames: int, K: int) -> list[int]:
    lengths = np.linspace(1, total_frames, K, dtype=int).tolist()
    return sorted(set(lengths))


def _subsample_frames(frames: list[Image.Image], max_frames: int) -> list[Image.Image]:
    n = len(frames)
    if n <= max_frames:
        return frames
    indices = np.linspace(0, n - 1, max_frames, dtype=int)
    return [frames[i] for i in indices]


# ===================================================================
# Model loading
# ===================================================================

def load_model(
    model_name: str = "Qwen/Qwen3-VL-8B-Instruct",
    device: str = "auto",
    N: int = 6,
) -> tuple[Any, Any, Any, list[int]]:
    """Load model and resolve digit token ids for 0..N.

    Returns (model, processor, tokenizer, digit_token_ids).
    """
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if device == "auto":
        device_map = "auto"
        logger.info("Loading model %s (float32) on all visible GPUs …", model_name)
    elif device == "cpu":
        device_map = None
        logger.info("Loading model %s (float32) on CPU …", model_name)
    else:
        device_map = {"": device}
        logger.info("Loading model %s (float32) on %s …", model_name, device)

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.float32, device_map=device_map,
    )
    if device_map is None:
        model = model.to("cpu")
    model.eval()

    processor = AutoProcessor.from_pretrained(model_name)
    tokenizer = processor.tokenizer

    digit_token_ids: list[int] = []
    for i in range(N + 1):
        ids = tokenizer.encode(str(i), add_special_tokens=False)
        if len(ids) != 1:
            raise RuntimeError(
                f'"{i}" tokenizes to {len(ids)} tokens ({ids}); need single token'
            )
        digit_token_ids.append(ids[0])
        logger.info('"%d" → token id %d', i, ids[0])

    if device == "auto" and torch.cuda.is_available():
        n_devices = len({p.device for p in model.parameters()})
        logger.info("Model spread across %d GPU(s)", n_devices)

    return model, processor, tokenizer, digit_token_ids


# ===================================================================
# Core: expected-count computation
# ===================================================================

@torch.no_grad()
def compute_expected_count(
    model: Any,
    processor: Any,
    tokenizer: Any,
    digit_token_ids: list[int],
    frames: list[Image.Image],
    question: str = DEFAULT_QUESTION,
    max_frames: int = 32,
) -> dict:
    """Run one forward pass and return the probability-weighted expected count.

    Returns dict with keys:
        expected_count: E[n] = sum(n * p(n) for n in 0..N)
        digit_probs: {0: p0, 1: p1, …, N: pN}
        digit_logprobs: {0: lp0, …}
    """
    sampled = _subsample_frames(frames, max_frames)

    prompt = PROMPT_TEMPLATE.format(
        video_placeholder=VIDEO_PLACEHOLDER,
        question=question,
    )

    inputs = processor(
        text=[prompt],
        videos=[sampled],
        return_tensors="pt",
        do_sample_frames=False,
    )
    inputs.pop("token_type_ids", None)

    input_ids = inputs["input_ids"]
    last_tokens = input_ids[0, -5:].tolist()
    logger.debug("Last 5 input tokens: ids=%s decoded=%s",
                 last_tokens, [tokenizer.decode([t]) for t in last_tokens])

    dev = _model_device(model)
    inputs = _to_device(inputs, dev)

    outputs = model(**inputs)
    logits = outputs.logits[:, -1, :].float()  # (1, vocab)

    ids_tensor = torch.tensor(digit_token_ids, device=logits.device)
    digit_logits = logits[0, ids_tensor]  # (N+1,)

    digit_log_probs = torch.log_softmax(digit_logits, dim=-1)
    digit_probs = torch.softmax(digit_logits, dim=-1)

    N = len(digit_token_ids) - 1
    values = torch.arange(N + 1, dtype=torch.float32, device=digit_probs.device)
    expected = (values * digit_probs).sum().item()

    prob_dict = {i: digit_probs[i].item() for i in range(N + 1)}
    logprob_dict = {i: digit_log_probs[i].item() for i in range(N + 1)}

    del outputs, logits, digit_logits, digit_log_probs, digit_probs, inputs
    torch.cuda.empty_cache()

    return {
        "expected_count": expected,
        "digit_probs": prob_dict,
        "digit_logprobs": logprob_dict,
    }


# ===================================================================
# Progress curve
# ===================================================================

@torch.no_grad()
def compute_progress_curve(
    model: Any,
    processor: Any,
    tokenizer: Any,
    digit_token_ids: list[int],
    video_path: str,
    question: str = DEFAULT_QUESTION,
    K: int = 8,
    max_frames: int = 32,
) -> dict:
    """Compute a progress curve using E[count] over K video prefixes.

    Returns::

        {
            "prefix_frames": [...],
            "expected_counts": [...],
            "normalized_progress": [...],
            "digit_probs_per_prefix": [...],
        }
    """
    all_frames = load_video_frames(video_path)
    T = len(all_frames)
    N = len(digit_token_ids) - 1
    logger.info("Loaded %d frames from %s (N=%d)", T, video_path, N)

    prefix_lengths = sample_prefix_lengths(T, K)
    logger.info("Prefix lengths: %s (max_frames=%d)", prefix_lengths, max_frames)

    expected_counts: list[float] = []
    all_digit_probs: list[dict] = []

    for t in prefix_lengths:
        prefix_frames = all_frames[:t]
        result = compute_expected_count(
            model, processor, tokenizer, digit_token_ids,
            prefix_frames, question=question, max_frames=max_frames,
        )
        expected_counts.append(result["expected_count"])
        all_digit_probs.append(result["digit_probs"])

        prob_str = "  ".join(f"p({i})={result['digit_probs'][i]:.3f}"
                             for i in range(N + 1))
        logger.info("  prefix %3d / %d  E[n]=%.3f  [%s]",
                     t, T, result["expected_count"], prob_str)

    normalized = [e / N for e in expected_counts]

    return {
        "prefix_frames": prefix_lengths,
        "expected_counts": expected_counts,
        "normalized_progress": normalized,
        "digit_probs_per_prefix": all_digit_probs,
    }


# ===================================================================
# Plotting
# ===================================================================

def _build_progress_figure(result: dict, N: int):
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    xs = result["prefix_frames"]

    ax1.plot(xs, result["expected_counts"], "o-", color="steelblue")
    ax1.set_xlabel("Prefix length (frames)")
    ax1.set_ylabel("E[count]")
    ax1.set_title("Expected Count")
    ax1.set_ylim(-0.2, N + 0.2)
    ax1.grid(True, alpha=0.3)

    ax2.plot(xs, result["normalized_progress"], "o-", color="coral")
    ax2.set_xlabel("Prefix length (frames)")
    ax2.set_ylabel("E[count] / N")
    ax2.set_title("Normalized Progress (count / N)")
    ax2.set_ylim(-0.05, 1.05)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def save_progress_plot(result: dict, output_path: str, N: int = 6) -> None:
    import matplotlib
    matplotlib.use("Agg")

    fig = _build_progress_figure(result, N)
    fig.savefig(output_path, dpi=150)
    import matplotlib.pyplot as plt
    plt.close(fig)
    logger.info("Saved progress plot → %s", output_path)


def show_progress_plot(result: dict, N: int = 6) -> None:
    import matplotlib.pyplot as plt

    fig = _build_progress_figure(result, N)
    plt.show()


# ===================================================================
# CLI
# ===================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="TOPReward (numeric): progress via expected count from digit logits",
    )
    parser.add_argument(
        "--video", required=True,
        help="Path to mp4 or directory of frame images",
    )
    parser.add_argument(
        "--question", default=DEFAULT_QUESTION,
        help="Counting question to ask the VLM",
    )
    parser.add_argument(
        "--N", type=int, default=6,
        help="Maximum count (tokens 0..N are probed, default: 6)",
    )
    parser.add_argument(
        "--K", type=int, default=8,
        help="Number of uniformly-spaced prefixes (default: 8)",
    )
    parser.add_argument(
        "--max-frames", type=int, default=32,
        help="Max frames per prefix sent to model (default: 32)",
    )
    parser.add_argument(
        "--model", default="Qwen/Qwen3-VL-8B-Instruct",
        help="HuggingFace model name",
    )
    parser.add_argument(
        "--device", default="auto",
        help='Device: "auto" (default), "cuda:0", "cpu", etc.',
    )
    parser.add_argument(
        "--plot", default=None,
        help="Save progress-curve plot to this path",
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Display progress-curve plot interactively",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
    )

    model, processor, tokenizer, digit_token_ids = load_model(
        args.model, device=args.device, N=args.N,
    )

    result = compute_progress_curve(
        model, processor, tokenizer, digit_token_ids,
        video_path=args.video,
        question=args.question,
        K=args.K,
        max_frames=args.max_frames,
    )

    N = args.N
    print(f"\n=== TOPReward (Numeric) — E[count] over 0..{N} ===")
    for t, e, s, dp in zip(
        result["prefix_frames"],
        result["expected_counts"],
        result["normalized_progress"],
        result["digit_probs_per_prefix"],
    ):
        probs = "  ".join(f"p({i})={dp[i]:.3f}" for i in range(N + 1))
        print(f"  prefix {t:4d}  |  E[n] = {e:.3f}  |  progress = {s:.3f}  |  {probs}")

    if args.plot:
        save_progress_plot(result, args.plot, N=N)
        print(f"\nPlot saved → {args.plot}")

    if args.show:
        show_progress_plot(result, N=N)


if __name__ == "__main__":
    main()
