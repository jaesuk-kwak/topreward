# TOPReward — Qwen3-VL Implementation

Zero-shot robotic task progress estimation via token log-probabilities,
based on **TOPReward: Token Probabilities as Hidden Zero-Shot Rewards for Robotics** ([arXiv:2602.19313](https://arxiv.org/abs/2602.19313)).

Uses **Qwen3-VL-8B** as the VLM backbone. No fine-tuning, no reward learning — pure logit probing.

## How it works

1. Sample **K** uniformly-spaced video prefixes from a trajectory.
2. For each prefix, ask the VLM whether the trajectory completes the task.
3. Extract `log p("True")` from the next-token logits (no text generation).
4. Min-max normalize across the episode to get a progress curve in [0, 1].

## Environment setup

**On Debian/Ubuntu**, if `python3 -m venv` fails with “ensurepip is not available”, install the venv package first:

```bash
sudo apt install python3.10-venv
```

Then create and activate a virtual environment, and install dependencies:

```bash
cd /path/to/topreward
python3 -m venv .venv
source .venv/bin/activate   # Linux/macOS
# Windows:  .venv\Scripts\activate

pip install -r requirements.txt
```

**Without a venv**: you can install into the user site with `pip install --user -r requirements.txt`, but a dedicated venv is recommended.

**If you use lerobot** in the same environment: `transformers>=4.51` pulls in `huggingface-hub>=1.x`, which conflicts with lerobot’s `huggingface-hub<0.36`. Use a **separate virtualenv** for TOPReward, or install TOPReward’s dependencies in an env that doesn’t have lerobot.

**GPU**: Qwen3-VL-8B in float32 needs ~32 GB VRAM (e.g. A100-40GB).

## Quick start

### CLI

`--video` can be an **mp4 file** or a **directory of frame images** (jpg/png, sorted by filename). Use `--show` to display the progress curve in a window, or `--plot FILE` to save it.

```bash
# Directory of frames + show plot
python topreward_qwen.py \
    --video /path/to/frames_dir/ \
    --instruction "pick up the red block" \
    --K 8 \
    --show

# Video file + save plot
python topreward_qwen.py \
    --video trajectory.mp4 \
    --instruction "pick up the red block" \
    --K 8 \
    --plot progress.png \
    --verbose
```

### Python API

```python
from topreward_qwen import (
    load_model,
    compute_progress_curve,
    save_progress_plot,
)

model, processor, tokenizer = load_model("Qwen/Qwen3-VL-8B-Instruct")

result = compute_progress_curve(
    model, processor, tokenizer,
    video_path="trajectory.mp4",
    instruction="pick up the red block",
    K=8,
)

print(result["normalized_progress"])
# [0.0, 0.12, 0.31, 0.48, 0.65, 0.79, 0.91, 1.0]

save_progress_plot(result, "progress.png")
```

### Batch processing

```python
from topreward_qwen import load_model, compute_progress_curves_batch

model, processor, tokenizer = load_model()

pairs = [
    ("video1.mp4", "pick up the red block"),
    ("video2.mp4", "open the drawer"),
]

results = compute_progress_curves_batch(
    model, processor, tokenizer, pairs, K=8
)
```

## Output format

`compute_progress_curve` returns:

```python
{
    "prefix_frames": [1, 15, 29, 43, 57, 71, 85, 100],
    "raw_rewards": [-8.21, -6.73, -5.12, ...],
    "normalized_progress": [0.0, 0.18, 0.41, ...],
}
```

| Key                    | Description                                       |
|------------------------|---------------------------------------------------|
| `prefix_frames`        | Frame counts for each evaluated prefix            |
| `raw_rewards`          | `log p("True")` for each prefix (negative floats) |
| `normalized_progress`  | Min-max normalized to [0, 1] per episode          |

## Key design decisions (following the paper)

- **No chat template** — raw prompt fed directly (Section 3.1 ablation shows chat templates degrade performance).
- **No `model.generate()`** — single forward pass per prefix; logits extracted at the last token position.
- **float32** — full precision for numerically stable log-softmax.
- **Single-token answer** — "True" must tokenize to exactly one token (verified at load time).

## Reference

```bibtex
@article{chen2026topreward,
  title={TOPReward: Token Probabilities as Hidden Zero-Shot Rewards for Robotics},
  author={Chen, Shirui and Harrison, Cole and Lee, Ying-Chun and Yang, Angela Jin and Ren, Zhongzheng and Ratliff, Lillian J. and Duan, Jiafei and Fox, Dieter and Krishna, Ranjay},
  journal={arXiv preprint arXiv:2602.19313},
  year={2026}
}
```
