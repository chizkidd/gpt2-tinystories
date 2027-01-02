"""Helpers: seeding, metrics, CSV logging, LR schedule, plotting, device/dtype, paths."""
import csv
import math
import os
import random

import numpy as np
import torch


def set_seed(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def perplexity(loss, cap=20.0):
    return float(math.exp(min(float(loss), cap)))


# Every column a training row can carry. Rows without an evaluation leave the last two blank.
# A row may also carry extra keys (for example wikitext_loss): they become new columns at the end.
CSV_FIELDS = ("step", "train_loss", "lr", "tokens", "tok_s", "val_loss", "val_perplexity")


def append_csv(path, row):
    """Append a row dict to the metrics CSV. The header is CSV_FIELDS, then any extra columns already in
    the file, then any new keys in ``row``. When that differs from the file's header (an older, shorter
    header, or a new metric), the file is rewritten under the new header, keeping every value in its column."""
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    old_header, old_rows = [], []
    if os.path.exists(path):
        with open(path, newline="") as f:
            r = csv.reader(f)
            old_header = next(r, [])
            old_rows = [dict(zip(old_header, vals)) for vals in r]
    fields = list(CSV_FIELDS)
    fields += [k for k in old_header if k not in fields]
    fields += [k for k in row if k not in fields]
    if old_header != fields:
        with open(path + ".tmp", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(old_rows)
        os.replace(path + ".tmp", path)
    with open(path, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=fields, restval="").writerow(row)


def get_lr(step, warmup, max_steps, max_lr, min_lr):
    """Linear warmup followed by cosine decay to min_lr."""
    if step < warmup:
        return max_lr * (step + 1) / max(1, warmup)
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup) / max(1, max_steps - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (max_lr - min_lr)


def plot_metrics(csv_path, out_png):
    """Plot loss + perplexity curves. Silently skips if matplotlib is unavailable."""
    if not csv_path or not os.path.exists(csv_path):
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("Warning: matplotlib not available; skipping plot.")
        return

    steps, train_loss, val_loss, val_ppl = [], [], [], []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            steps.append(int(r["step"]))
            train_loss.append(_to_float(r.get("train_loss")))
            val_loss.append(_to_float(r.get("val_loss")))
            val_ppl.append(_to_float(r.get("val_perplexity")))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    _plot_series(ax1, steps, train_loss, "train_loss")
    _plot_series(ax1, steps, val_loss, "val_loss")
    ax1.set_xlabel("step"); ax1.set_ylabel("loss"); ax1.set_title("Loss"); ax1.legend()
    _plot_series(ax2, steps, val_ppl, "val_perplexity")
    ax2.set_xlabel("step"); ax2.set_ylabel("perplexity"); ax2.set_title("Perplexity"); ax2.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"Saved plot to {out_png}")


def _plot_series(ax, xs, ys, label):
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], label=label, marker=".")


def _to_float(v):
    try:
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def auto_device(requested="auto"):
    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def bf16_native():
    """True only for GPUs with native bf16 (Ampere and newer). Recent PyTorch reports True on a T4
    through emulation, which is slow and uses more memory, so ask without emulation."""
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # older PyTorch: fall back to the compute capability
        return torch.cuda.get_device_capability()[0] >= 8


def auto_dtype(device, requested="auto"):
    if requested and requested != "auto":
        return requested
    if torch.device(device).type == "cuda" and bf16_native():
        return "bfloat16"
    if torch.device(device).type == "cuda":
        return "float16"
    return "float32"


def git_sha():
    """Commit of the running code: git if available, else the GIT_SHA baked into the Modal image."""
    import subprocess

    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:  # no git binary (the Modal image): fall through to the env var
        sha = ""
    return sha or os.environ.get("GIT_SHA") or None


def run_tag(args):
    """Name of what this invocation does, so run records of different phases never collide."""
    if getattr(args, "bench", 0):
        return "bench"
    if getattr(args, "generate", False):
        return "generate"
    return str(getattr(args, "mode", None) or "train")


def utc_stamp():
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S")


def host_kind():
    """Where this process runs, from the platform's own environment variables."""
    if os.environ.get("MODAL_TASK_ID"):
        return "modal"
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return "colab"
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    return "local"


def device_info():
    """Hardware this process sees: host kind, OS, CPU count and, with CUDA, each GPU's name and memory."""
    import platform

    info = {"host": host_kind(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
            "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0, "gpus": []}
    for i in range(info["gpu_count"]):
        p = torch.cuda.get_device_properties(i)
        info["gpus"].append({"name": p.name, "memory_gib": round(p.total_memory / 2 ** 30, 1),
                             "capability": f"{p.major}.{p.minor}"})
    info["gpu"] = info["gpus"][0]["name"] if info["gpus"] else None
    return info


def write_run_metadata(args, out_dir, tag="run"):
    """Write config.<tag>.<utc>.json + environment.<tag>.<utc>.json (never overwrites an earlier run): git SHA, CLI args,
    dataset, seed, library versions and the hardware (device_info), so every artifact directory is self-describing.
    Returns the two paths."""
    import json
    import platform

    os.makedirs(out_dir, exist_ok=True)
    stamp = utc_stamp()
    cfg = {"git_sha": git_sha(), "utc": stamp, "args": {k: v for k, v in vars(args).items()}}
    cfg_path = os.path.join(out_dir, f"config.{tag}.{stamp}.json")
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2, default=str)
    env = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__}
    for pkg in ("tiktoken", "transformers", "datasets"):
        try:
            env[pkg] = __import__(pkg).__version__
        except Exception:
            pass
    env.update(device_info())
    env_path = os.path.join(out_dir, f"environment.{tag}.{stamp}.json")
    with open(env_path, "w") as f:
        json.dump(env, f, indent=2, default=str)
    return cfg_path, env_path


def summarize_metrics(csv_path, price_per_hour=None):
    """Headline numbers of a run from its metrics CSV: final and best losses, tokens, throughput, and the GPU hours
    (and cost, given a price) implied by tokens / median tok/s. The median ignores warm-up and resume spikes."""
    import statistics

    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    num = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else None
    train = [r for r in rows if num(r, "train_loss") is not None]
    val = [r for r in rows if num(r, "val_loss") is not None]
    tok_s = [num(r, "tok_s") for r in rows if num(r, "tok_s")]
    last = rows[-1]
    out = {"csv": os.path.basename(csv_path), "last_step": int(float(last["step"])),
           "tokens": int(float(last["tokens"])) if last.get("tokens") else None}
    if train:
        tail = [num(r, "train_loss") for r in train[-10:]]
        out["final_train_loss_mean_last10"] = round(sum(tail) / len(tail), 4)
    if val:
        best = min(val, key=lambda r: num(r, "val_loss"))
        out.update(final_val_loss=num(val[-1], "val_loss"), final_val_step=int(float(val[-1]["step"])),
                   best_val_loss=num(best, "val_loss"), best_val_step=int(float(best["step"])))
        if num(val[-1], "val_perplexity") is not None:
            out["final_val_perplexity"] = num(val[-1], "val_perplexity")
    if tok_s:
        med = statistics.median(tok_s)
        out["median_tok_s"] = round(med, 1)
        if out["tokens"]:
            out["est_gpu_hours"] = round(out["tokens"] / med / 3600, 3)
            if price_per_hour:
                out["price_per_hour"] = price_per_hour
                out["est_cost_usd"] = round(out["est_gpu_hours"] * price_per_hour, 2)
    return out


def auto_data_root(requested=None):
    """Honor an explicit root, else auto-detect Colab/Kaggle, else ./data."""
    if requested:
        return requested
    if os.path.isdir("/content"):
        return "/content/data"
    if os.path.isdir("/kaggle"):
        return "/kaggle/working/data"
    return os.path.join(os.getcwd(), "data")
