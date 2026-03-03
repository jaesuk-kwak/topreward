"""
TOPReward: Token Probabilities as Hidden Zero-Shot Rewards for Robotics
(arXiv:2602.19313)

Implements zero-shot progress estimation using Qwen3-VL-8B by probing
the log-probability of the "True" token across uniformly-spaced video
prefixes — no text generation, no chat templates, pure logit extraction.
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

# ---------------------------------------------------------------------------
# Prompt template (Section 3.1) — NO chat wrapper, NO system message.
# The video placeholder is expanded by the Qwen3-VL processor into the
# correct number of visual tokens based on the video's spatial-temporal grid.
# ---------------------------------------------------------------------------
VIDEO_PLACEHOLDER = "<|vision_start|><|video_pad|><|vision_end|>"

PROMPT_TEMPLATE = (
    "{video_placeholder} The above video shows a robot manipulation "
    "trajectory that completes the following task: {instruction}. "
    "Decide whether the above statement is True or not. The answer is: "
)


# ===================================================================
# Model loading
# ===================================================================

def _model_device(model: Any) -> torch.device:
    """Device for placing inputs; works with device_map='auto' (multi-GPU)."""
    return next(model.parameters()).device


def _to_device(obj: Any, device: torch.device) -> Any:
    """Move tensors in a structure (dict/list/tensor) to device."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(x, device) for x in obj)
    return obj


def load_model(
    model_name: str = "Qwen/Qwen3-VL-8B-Instruct",
    device: str = "auto",
) -> tuple[Any, Any, Any]:
    """Load Qwen3-VL model, processor, and tokenizer.

    Args:
        model_name: HuggingFace model id.
        device: "auto" = spread model across all visible GPUs (device_map="auto").
                "cuda", "cuda:0", etc. = single device.
                "cpu" = CPU only.

    Returns (model, processor, tokenizer).
    """
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if device == "auto":
        device_map = "auto"
        logger.info("Loading model %s (float32) on all visible GPUs (device_map=auto) …", model_name)
    elif device == "cpu":
        device_map = None
        logger.info("Loading model %s (float32) on CPU …", model_name)
    else:
        device_map = {"": device}
        logger.info("Loading model %s (float32) on %s …", model_name, device)

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        device_map=device_map,
    )
    if device_map is None:
        model = model.to("cpu")
    model.eval()

    processor = AutoProcessor.from_pretrained(model_name)
    tokenizer = processor.tokenizer

    true_ids = tokenizer.encode("True", add_special_tokens=False)
    true_sp_ids = tokenizer.encode(" True", add_special_tokens=False)
    if len(true_ids) != 1:
        raise RuntimeError(
            f'"True" tokenizes to {len(true_ids)} tokens ({true_ids}); '
            "expected exactly 1. The logit-probing approach requires a "
            "single-token answer."
        )
    logger.info('"True" → token id %d (single token ✓)', true_ids[0])
    logger.info('" True" (with space) → token ids %s', true_sp_ids)

    prompt_tail = "The answer is: True"
    tail_ids = tokenizer.encode(prompt_tail, add_special_tokens=False)
    logger.info("Tokenization of %r → %s → %s",
                prompt_tail, tail_ids,
                [tokenizer.decode([t]) for t in tail_ids])
    if device == "auto" and torch.cuda.is_available():
        n_devices = len({p.device for p in model.parameters()})
        logger.info("Model spread across %d GPU(s)", n_devices)

    return model, processor, tokenizer


# ===================================================================
# Video loading helpers
# ===================================================================

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def _load_frames_from_directory(directory: Path) -> list[Image.Image]:
    """Load image files from *directory*, sorted by filename."""
    paths = sorted(
        p for p in directory.iterdir()
        if p.suffix.lower() in _IMAGE_EXTENSIONS
    )
    if not paths:
        raise RuntimeError(
            f"No image files ({', '.join(_IMAGE_EXTENSIONS)}) found in {directory}"
        )
    return [Image.open(p).convert("RGB") for p in paths]


def _load_frames_from_video_file(filepath: Path) -> list[Image.Image]:
    """Decode all frames from a video file (mp4, avi, mov, etc.)."""
    path_str = str(filepath.resolve())

    # Try decord first (fast, good for many mp4s)
    try:
        from decord import VideoReader, cpu as decord_cpu

        vr = VideoReader(path_str, ctx=decord_cpu(0))
        n = len(vr)
        if n == 0:
            raise ValueError("decord reported 0 frames")
        indices = list(range(n))
        frames_np = vr.get_batch(indices).asnumpy()  # (T, H, W, 3)
        return [Image.fromarray(f) for f in frames_np]
    except ImportError:
        pass
    except Exception as e:
        logger.debug("decord failed for %s: %s; trying OpenCV", filepath, e)

    # Fallback: OpenCV (works with most mp4s when decord fails)
    try:
        import cv2
    except ImportError:
        raise RuntimeError(
            f"Could not decode video {filepath}. Install opencv-python-headless for fallback: pip install opencv-python-headless"
        ) from None

    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {filepath}")
    frames = []
    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(rgb))
    cap.release()

    if not frames:
        raise RuntimeError(f"No frames read from video: {filepath}")
    return frames


def load_video_frames(video_path: str) -> list[Image.Image]:
    """Load frames from *video_path* as a list of PIL RGB images.

    *video_path* can be:
      - A video file (mp4, avi, …) decoded with decord / OpenCV.
      - A directory of image files (jpg, png, …) sorted by filename.
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video path not found: {video_path}")

    if path.is_dir():
        return _load_frames_from_directory(path)
    return _load_frames_from_video_file(path)


def sample_prefix_lengths(total_frames: int, K: int) -> list[int]:
    """Return *K* uniformly-spaced prefix lengths in [1, total_frames]."""
    lengths = np.linspace(1, total_frames, K, dtype=int).tolist()
    return sorted(set(lengths))


def _subsample_frames(frames: list[Image.Image], max_frames: int) -> list[Image.Image]:
    """Uniformly subsample *frames* down to at most *max_frames*."""
    n = len(frames)
    if n <= max_frames:
        return frames
    indices = np.linspace(0, n - 1, max_frames, dtype=int)
    return [frames[i] for i in indices]


# ===================================================================
# Core reward computation
# ===================================================================

@torch.no_grad()
def compute_logprob_true(
    model: Any,
    processor: Any,
    tokenizer: Any,
    frames: list[Image.Image],
    instruction: str,
    max_frames: int = 32,
    device: str = "cuda",
) -> float:
    """Compute log p_θ("True" | context(video_prefix, prompt)).

    One forward pass, no generation.  Returns a scalar float (log-prob).

    *max_frames* caps the number of frames sent to the vision encoder
    (longer prefixes are uniformly subsampled).
    """
    sampled = _subsample_frames(frames, max_frames)

    prompt = PROMPT_TEMPLATE.format(
        video_placeholder=VIDEO_PLACEHOLDER,
        instruction=instruction,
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
    last_decoded = [tokenizer.decode([t]) for t in last_tokens]
    logger.debug("Last 5 input tokens: ids=%s decoded=%s", last_tokens, last_decoded)

    dev = _model_device(model)
    inputs = _to_device(inputs, dev)

    outputs = model(**inputs)
    logits = outputs.logits[:, -1, :]

    log_probs = torch.log_softmax(logits.float(), dim=-1)

    true_id = tokenizer.encode("True", add_special_tokens=False)[0]
    result = log_probs[0, true_id].item()

    del outputs, logits, log_probs, inputs
    torch.cuda.empty_cache()

    return result


# ===================================================================
# Progress curve
# ===================================================================

@torch.no_grad()
def compute_progress_curve(
    model: Any,
    processor: Any,
    tokenizer: Any,
    video_path: str,
    instruction: str,
    K: int = 8,
    max_frames: int = 32,
) -> dict:
    """Compute the TOPReward progress curve over *K* video prefixes.

    *max_frames* caps the number of frames per prefix sent to the model
    (longer prefixes are uniformly subsampled to this count).

    Returns::

        {
            "prefix_frames": [t_1, t_2, …, t_K],
            "raw_rewards":   [r_1, r_2, …, r_K],
            "normalized_progress": [s_1, s_2, …, s_K],
        }
    """
    all_frames = load_video_frames(video_path)
    T = len(all_frames)
    logger.info("Loaded %d frames from %s", T, video_path)

    prefix_lengths = sample_prefix_lengths(T, K)
    logger.info("Prefix lengths: %s (max_frames=%d per prefix)", prefix_lengths, max_frames)

    device = _model_device(model)
    raw_rewards: list[float] = []

    for t in prefix_lengths:
        prefix_frames = all_frames[:t]
        r_t = compute_logprob_true(
            model, processor, tokenizer,
            prefix_frames, instruction,
            max_frames=max_frames,
            device=str(device),
        )
        raw_rewards.append(r_t)
        logger.info("  prefix %3d / %d  (%d→%d frames)  log p(True) = %.6f",
                     t, T, t, min(t, max_frames), r_t)

    r_min = min(raw_rewards)
    r_max = max(raw_rewards)
    eps = 1e-8
    normalized = [(r - r_min) / (r_max - r_min + eps) for r in raw_rewards]

    return {
        "prefix_frames": prefix_lengths,
        "raw_rewards": raw_rewards,
        "normalized_progress": normalized,
    }


# ===================================================================
# Plotting (optional)
# ===================================================================

def _build_progress_figure(result: dict):
    """Create the dual-panel progress figure. Returns (fig, axes)."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    xs = result["prefix_frames"]

    ax1.plot(xs, result["raw_rewards"], "o-", color="steelblue")
    ax1.set_xlabel("Prefix length (frames)")
    ax1.set_ylabel("log p(True)")
    ax1.set_title("Raw Rewards")
    ax1.grid(True, alpha=0.3)

    ax2.plot(xs, result["normalized_progress"], "o-", color="coral")
    ax2.set_xlabel("Prefix length (frames)")
    ax2.set_ylabel("Normalized progress")
    ax2.set_title("TOPReward Progress Curve")
    ax2.set_ylim(-0.05, 1.05)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def save_progress_plot(result: dict, output_path: str) -> None:
    """Save a matplotlib figure of the progress curve to *output_path*."""
    import matplotlib
    matplotlib.use("Agg")

    fig = _build_progress_figure(result)
    fig.savefig(output_path, dpi=150)
    import matplotlib.pyplot as plt
    plt.close(fig)
    logger.info("Saved progress plot → %s", output_path)


def show_progress_plot(result: dict) -> None:
    """Display the progress curve interactively (blocks until closed)."""
    import matplotlib.pyplot as plt

    fig = _build_progress_figure(result)
    plt.show()


# ===================================================================
# Batch processing
# ===================================================================

@torch.no_grad()
def compute_progress_curves_batch(
    model: Any,
    processor: Any,
    tokenizer: Any,
    video_instruction_pairs: list[tuple[str, str]],
    K: int = 8,
    max_frames: int = 32,
) -> list[dict]:
    """Run ``compute_progress_curve`` for every (video, instruction) pair."""
    results: list[dict] = []
    for i, (video_path, instruction) in enumerate(video_instruction_pairs):
        logger.info(
            "[%d/%d] %s — %s",
            i + 1, len(video_instruction_pairs), video_path, instruction,
        )
        result = compute_progress_curve(
            model, processor, tokenizer, video_path, instruction,
            K=K, max_frames=max_frames,
        )
        results.append(result)
    return results


# ===================================================================
# CLI
# ===================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="TOPReward: zero-shot progress estimation via token logits",
    )
    parser.add_argument(
        "--video", required=True,
        help="Path to an mp4 video file OR a directory of frame images (jpg/png)",
    )
    parser.add_argument(
        "--instruction", required=True,
        help="Natural-language task instruction",
    )
    parser.add_argument(
        "--K", type=int, default=8,
        help="Number of uniformly-spaced prefixes (default: 8)",
    )
    parser.add_argument(
        "--max-frames", type=int, default=32,
        help="Max frames per prefix sent to model (default: 32). "
             "Longer prefixes are uniformly subsampled to this count.",
    )
    parser.add_argument(
        "--model", default="Qwen/Qwen3-VL-8B-Instruct",
        help="HuggingFace model name (default: Qwen/Qwen3-VL-8B-Instruct)",
    )
    parser.add_argument(
        "--device", default="auto",
        help='Device: "auto" = all visible GPUs (default), "cuda:0", "cpu", etc.',
    )
    parser.add_argument(
        "--plot", default=None,
        help="If set, save a progress-curve plot to this path",
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Display the progress-curve plot interactively",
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

    model, processor, tokenizer = load_model(args.model, device=args.device)

    result = compute_progress_curve(
        model, processor, tokenizer,
        video_path=args.video,
        instruction=args.instruction,
        K=args.K,
        max_frames=args.max_frames,
    )

    print("\n=== TOPReward Progress Curve ===")
    for t, r, s in zip(
        result["prefix_frames"],
        result["raw_rewards"],
        result["normalized_progress"],
    ):
        print(f"  prefix {t:4d}  |  log p(True) = {r:+.6f}  |  progress = {s:.4f}")

    if args.plot:
        save_progress_plot(result, args.plot)
        print(f"\nPlot saved → {args.plot}")

    if args.show:
        show_progress_plot(result)


if __name__ == "__main__":
    main()
