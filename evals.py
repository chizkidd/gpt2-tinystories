"""Before/after evaluation for GPT-2 124M (Hugging Face base or trained checkpoint).

Three metrics on identical batches and prompts:
  1. LM val loss / perplexity on the target dataset (e.g. python_code, or shakespeare for smoke tests)
  2. Wikitext-103 validation loss (general English forgetting check)
  3. Next-line exact match on held-out Python files (strict and whitespace-normalized)

Examples:
    python evals.py --dataset shakespeare
    python evals.py --dataset python_code --wikitext_txt wikitext_val.txt
    python evals.py --checkpoint runs/py/ckpt.pt --dataset python_code --wikitext_txt wikitext_val.txt
"""
import argparse
import json
import os
import random

import numpy as np
import torch

import utils
from model import GPT, GPTConfig, HFGPT2
from process import EOT_STR, TokenData, Tokenizer, prepare_dataset, write_docs_txt
from sampler import generate_batch
from train import autocast_ctx, evaluate


# --------------------------------------------------------------------------- #
# Step 1: model loading
# --------------------------------------------------------------------------- #
def load_model(args, device):
    """Load either a local checkpoint (GPT) or a Hugging Face GPT-2 base model (HFGPT2)."""
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model = GPT(GPTConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["model"])
        args.train_info = {"step": ckpt.get("step"),
                           **{k: ckpt.get("args", {}).get(k) for k in
                              ("dataset", "init_from", "lr", "min_lr", "warmup", "max_steps",
                               "batch_size", "grad_accum", "dtype", "seed")}}
        parent = os.path.basename(os.path.dirname(os.path.abspath(args.checkpoint)))
        name = parent or os.path.splitext(os.path.basename(args.checkpoint))[0]
    else:
        model = HFGPT2(args.hf_name)
        name = "gpt2-base"

    model = model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {name} ({n_params / 1e6:.1f}M params) on {device}")
    return model, name


# --------------------------------------------------------------------------- #
# Step 2: data loading
# --------------------------------------------------------------------------- #
def load_data(dataset, data_root, val_fraction, device):
    """Prepare/cache dataset bins with the GPT-2 tokenizer and return (tok, TokenData)."""
    tok = Tokenizer("gpt2")
    root = utils.auto_data_root(data_root)
    train_bin, val_bin, dt = prepare_dataset(dataset, root, tok, val_fraction=val_fraction)
    return tok, TokenData(train_bin, val_bin, dt, 1024, device)


# --------------------------------------------------------------------------- #
# Step 3: language-modeling loss
# --------------------------------------------------------------------------- #
def lm_loss(model, data, batch_size, eval_iters, ctx):
    """Evaluate LM loss using train.evaluate (fixed seed 12345 for identical batches)."""
    ev = evaluate(model, data, batch_size, eval_iters, ctx)
    model.eval()
    res = {}
    if "val" in ev:
        res["val_loss"] = ev["val"]
        res["val_perplexity"] = utils.perplexity(ev["val"])
    if "train" in ev:
        res["train_loss"] = ev["train"]
    return res


# --------------------------------------------------------------------------- #
# Step 4: wikitext loss (forgetting)
# --------------------------------------------------------------------------- #
def prepare_wikitext(out_path="wikitext_val.txt"):
    """One-off prep: join wikitext-103-raw-v1 validation lines into articles and save with EOT delimiters."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    articles, current = [], []
    for line in ds["text"]:
        if line.startswith(" = ") and not line.startswith(" = = "):
            if current:
                article = "".join(current)
                if article.strip():
                    articles.append(article)
                current = []
        current.append(line)
    if current:
        article = "".join(current)
        if article.strip():
            articles.append(article)

    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    written, skipped = write_docs_txt(articles, out_path)
    print(f"Prepared {out_path}: {written} articles written ({skipped} skipped)")
    return out_path


def wikitext_loss(model, wikitext_txt, data_root, batch_size, eval_iters, device, ctx):
    """Evaluate validation loss on a wikitext text file (auto-prepared if missing)."""
    if not os.path.exists(wikitext_txt):
        print(f"{wikitext_txt} not found; preparing from wikitext-103-raw-v1...")
        prepare_wikitext(wikitext_txt)
    _, wt_data = load_data(wikitext_txt, data_root, val_fraction=0.5, device=device)
    res = lm_loss(model, wt_data, batch_size, eval_iters, ctx)
    return {
        "val_loss": res["val_loss"],
        "val_perplexity": res["val_perplexity"],
    }


# --------------------------------------------------------------------------- #
# Step 5: next-line exact match
# --------------------------------------------------------------------------- #
def _decode_val_docs(val_arr, tok):
    """Split a flat token array on tok.eot and decode each document."""
    arr = np.asarray(val_arr)
    eot_idx = np.flatnonzero(arr == tok.eot)
    docs = []
    start = 0
    for end in eot_idx:
        if end > start:
            docs.append(tok.decode(arr[start:end].tolist()))
        start = int(end) + 1
    if start < len(arr):
        docs.append(tok.decode(arr[start:].tolist()))
    return docs


def _trim_prompt(lines_before_k, tok, max_tokens=900):
    """Keep prompt <= max_tokens by dropping early lines from the front (no trailing newline,
    so GPT-2's pre-tokenizer can merge the newline with the next line's indentation)."""
    prompt = "\n".join(lines_before_k)
    if len(tok.encode(prompt)) <= max_tokens:
        return prompt
    lo, hi = 0, len(lines_before_k) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        cand = "\n".join(lines_before_k[mid:])
        if len(tok.encode(cand)) <= max_tokens:
            hi = mid
        else:
            lo = mid + 1
    prompt = "\n".join(lines_before_k[lo:])
    ids = tok.encode(prompt)
    if len(ids) > max_tokens:
        prompt = tok.decode(ids[-max_tokens:])
    return prompt


def _next_line(cont):
    """Extract the first complete line after a leading newline; None if the model kept writing."""
    if not cont.startswith("\n"):
        return None
    return cont[1:].split("\n", 1)[0]


def sample_nextline_prompts(val_arr, tok, n=500, seed=0, max_prompt_tokens=900):
    """Sample N reproducible (prompt, target) pairs from val files with >= 25 lines."""
    docs = _decode_val_docs(val_arr, tok)
    eligible = [lines for d in docs if len((lines := d.split("\n"))) >= 25]
    if not eligible:
        return []

    rng = random.Random(seed)
    order = list(range(len(eligible)))
    rng.shuffle(order)

    samples = []
    seen = set()
    # First pass: at most one prompt per document.
    for doc_idx in order:
        if len(samples) >= n:
            break
        lines = eligible[doc_idx]
        for _ in range(10):
            k = rng.randint(10, len(lines) - 1)
            target = lines[k]
            if target.strip() and (doc_idx, k) not in seen:
                seen.add((doc_idx, k))
                samples.append((_trim_prompt(lines[:k], tok, max_prompt_tokens), target))
                break

    # Fallback if fewer than n eligible documents exist: sample additional cuts from eligible docs.
    attempts = 0
    max_attempts = max(n * 20, 1000)
    while len(samples) < n and attempts < max_attempts:
        attempts += 1
        doc_idx = rng.randrange(len(eligible))
        lines = eligible[doc_idx]
        k = rng.randint(10, len(lines) - 1)
        target = lines[k]
        if target.strip() and (doc_idx, k) not in seen:
            seen.add((doc_idx, k))
            samples.append((_trim_prompt(lines[:k], tok, max_prompt_tokens), target))

    return samples


def nextline_eval(model, tok, val_arr, device, ctx, n=500, batch_size=16, max_new_tokens=48):
    """Run next-line exact-match evaluation on held-out Python files."""
    samples = sample_nextline_prompts(val_arr, tok, n=n, seed=0)
    if not samples:
        print("Warning: no eligible Python val files (>= 25 lines) for next-line eval.")
        return {"n": 0, "strict_pct": 0.0, "normalized_pct": 0.0}

    prompts = [p for p, _ in samples]
    targets = [t for _, t in samples]
    preds = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        with ctx:
            conts = generate_batch(
                model, tok, chunk,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                top_k=None,
                stop=None,
                device=device,
                seed=0,
            )
            preds.extend(_next_line(c) for c in conts)

    strict_hits = sum(p is not None and p.rstrip() == t.rstrip() for p, t in zip(preds, targets))
    norm_hits = sum(p is not None and p.strip() == t.strip() for p, t in zip(preds, targets))
    total = len(targets)
    strict_pct = 100.0 * strict_hits / total
    norm_pct = 100.0 * norm_hits / total

    print(f"\nNext-line examples (showing {min(3, total)} of {total}):")
    for idx in range(min(3, total)):
        tail = "\n".join(prompts[idx].split("\n")[-3:])
        print(f"--- Example {idx + 1} ---")
        print(f"prompt tail:\n{tail}")
        print(f"target: {targets[idx]!r}")
        print(f"pred:   {preds[idx]!r}")

    return {
        "n": total,
        "strict_hits": strict_hits,
        "strict_pct": round(strict_pct, 2),
        "normalized_hits": norm_hits,
        "normalized_pct": round(norm_pct, 2),
    }


# --------------------------------------------------------------------------- #
# Step 6: CLI and main()
# --------------------------------------------------------------------------- #
def build_parser():
    p = argparse.ArgumentParser(description="Evaluate base GPT-2 or a trained checkpoint.")
    p.add_argument("--checkpoint", default="", help="path to checkpoint.pt (empty = Hugging Face base)")
    p.add_argument("--hf_name", default="gpt2", help="Hugging Face model name when --checkpoint is empty")
    p.add_argument("--dataset", default="shakespeare", help="dataset name (shakespeare | python_code | ...) or .txt path")
    p.add_argument("--data_root", default=None, help="cache dir (auto: Colab/Kaggle/./data)")
    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--wikitext_txt", default="", help="optional path to wikitext_val.txt (auto-prepared if missing)")
    p.add_argument("--nextline_n", type=int, default=500, help="number of next-line prompts (0 skips)")
    p.add_argument("--out", default="", help="output JSON path (default: results/eval_<name>.json)")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"])
    return p


def _print_summary(name, dataset, metrics):
    rows = []
    lm = metrics["lm"]
    if "val_loss" in lm:
        rows.append((f"{dataset} val loss", f"{lm['val_loss']:.4f}"))
        rows.append((f"{dataset} val ppl", f"{lm['val_perplexity']:.2f}"))
    if "train_loss" in lm:
        rows.append((f"{dataset} train loss", f"{lm['train_loss']:.4f}"))
    if "wikitext" in metrics:
        wt = metrics["wikitext"]
        rows.append(("wikitext val loss", f"{wt['val_loss']:.4f}"))
        rows.append(("wikitext val ppl", f"{wt['val_perplexity']:.2f}"))
    if "nextline" in metrics:
        nl = metrics["nextline"]
        rows.append((f"next-line strict (n={nl['n']})", f"{nl['strict_pct']:.2f}%"))
        rows.append((f"next-line norm (n={nl['n']})", f"{nl['normalized_pct']:.2f}%"))

    w = max(len(k) for k, _ in rows) if rows else 10
    print(f"\n=== Eval summary: {name} ===")
    for k, v in rows:
        print(f"  {k:<{w}}  {v}")


def main(argv=None):
    args = build_parser().parse_args(argv)
    device = utils.auto_device(args.device)
    dtype = utils.auto_dtype(device, args.dtype)
    ctx = autocast_ctx(device, dtype)

    model, name = load_model(args, device)
    tok, data = load_data(args.dataset, args.data_root, args.val_fraction, device)

    metrics = {}
    metrics["lm"] = lm_loss(model, data, args.batch_size, args.eval_iters, ctx)

    if args.wikitext_txt:
        metrics["wikitext"] = wikitext_loss(
            model, args.wikitext_txt, args.data_root, args.batch_size, args.eval_iters, device, ctx
        )

    if args.nextline_n > 0 and args.dataset == "python_code":
        metrics["nextline"] = nextline_eval(
            model, tok, data.bins["val"], device, ctx, n=args.nextline_n
        )

    _print_summary(name, args.dataset, metrics)

    out_path = args.out or os.path.join("results", f"eval_{name}.json")
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    payload = {
        "name": name,
        "git_sha": utils.git_sha(),
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "dtype": dtype,
        "train_info": getattr(args, "train_info", None),
        "args": vars(args),
        "metrics": metrics,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"\nWrote {out_path}")
    return payload


if __name__ == "__main__":
    main()
