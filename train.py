"""GPT-2 (124M) from scratch - unified entry point.

Correctness verification:
    python train.py --test
Quick functional run (any machine):
    python train.py --dataset shakespeare --max_steps 200 --n_layer 4 --n_head 4 --n_embd 128 --block_size 128
Throughput / cost projection (on the target GPU):
    python train.py --bench 20
Production (cloud GPU), 64 sequences x 1024 tokens per step:
    python train.py --dataset tinystories --batch_size 8 --grad_accum 8 --max_steps 20000 \
        --sample_every 1000 --eval_every 500 --checkpoint /training/ckpt.pt --time_budget_hours 14
"""
import argparse
import math
import os
import shutil
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch

import utils
from model import GPT, GPTConfig, load_hf_gpt2
from process import EOT_STR, Tokenizer, TokenData, make_synthetic, prepare_dataset, tokenize_file_to_bin
from sampler import generate


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser():
    p = argparse.ArgumentParser(description="GPT-2 124M from scratch (paper-agnostic trainer).")
    # data / tokenizer
    p.add_argument("--dataset", default="tinystories",
                   help="tinystories | shakespeare | synthetic | path to a .txt file")
    p.add_argument("--data_root", default=None, help="cache dir (auto: Colab/Kaggle/./data)")
    p.add_argument("--val_fraction", type=float, default=0.1,
                   help="share of the tokens, taken from the END of the file, held out for validation")
    p.add_argument("--init_from", default="",
                   help='start from Hugging Face GPT-2 weights ("gpt2" or a local folder); ignored when a checkpoint exists')
    p.add_argument("--tokenizer", default="gpt2", choices=["gpt2", "bytes"])
    p.add_argument("--vocab_size", type=int, default=None, help="override (mainly for synthetic)")
    # model
    p.add_argument("--n_layer", type=int, default=12)
    p.add_argument("--n_head", type=int, default=12)
    p.add_argument("--n_embd", type=int, default=768)
    p.add_argument("--block_size", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--bias", action=argparse.BooleanOptionalAction, default=True,
                   help="linear/LayerNorm biases (--no-bias to disable)")
    # optimization
    p.add_argument("--batch_size", type=int, default=8, help="micro-batch (sequences)")
    p.add_argument("--grad_accum", type=int, default=8, help="sequences/step = batch_size * grad_accum")
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min_lr", type=float, default=6e-5)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    # logging / eval / sampling / checkpoint
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--eval_every", type=int, default=0)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--sample_every", type=int, default=0)
    p.add_argument("--sample_dir", default="samples")
    p.add_argument("--sample_prompt", default="Once upon a time")
    p.add_argument("--sample_tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=200)
    p.add_argument("--top_p", type=float, default=None)
    p.add_argument("--checkpoint", default="checkpoint.pt")
    p.add_argument("--save_every", type=int, default=1000)
    p.add_argument("--log_csv", default="metrics.csv")
    p.add_argument("--mirror_dir", default="",
                   help="copy the checkpoint and CSV here after every save (e.g. a Google Drive folder) and "
                        "restore them from here when the local copies are missing, e.g. after a Colab disconnect")
    # runtime
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"])
    p.add_argument("--compile", action="store_true", default=False)
    p.add_argument("--deterministic", action="store_true", default=False)
    p.add_argument("--generate", action="store_true",
                   help="Load --checkpoint and write stories at each of --temperatures, then exit.")
    p.add_argument("--temperatures", default="0.3,0.7,1.0")
    p.add_argument("--num_stories", type=int, default=3)
    p.add_argument("--time_budget_hours", type=float, default=0.0,
                   help="Stop cleanly (checkpoint saved) after this much wall-clock time; 0 = no limit.")
    p.add_argument("--bench", type=int, default=0, help="Time N optimizer steps, print projected cost, exit.")
    p.add_argument("--price_per_hour", type=float, default=0.82,
                   help="$/h for --bench projections. 0.82 is the all-in rate of the TinyStories run on a Modal L4 "
                        "(README: about $10 for 12.2 h incl. CPU, memory, tests); the L4 GPU alone lists at $0.74/h")
    p.add_argument("--test", action="store_true", default=False)
    return p


# --------------------------------------------------------------------------- #
# Component construction
# --------------------------------------------------------------------------- #
def build_components(args):
    device = utils.auto_device(args.device)
    dtype = utils.auto_dtype(device, args.dtype)
    utils.set_seed(args.seed, deterministic=args.deterministic or args.test)
    if torch.device(device).type == "cuda" and not (args.deterministic or args.test):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.dataset == "synthetic":
        tokenizer = None
        vocab = args.vocab_size or 64
        data = make_synthetic(vocab, args.block_size, device, seed=args.seed)
    else:
        tokenizer = Tokenizer(args.tokenizer)
        vocab = args.vocab_size or tokenizer.vocab_size
        root = utils.auto_data_root(args.data_root)
        train_bin, val_bin, dt = prepare_dataset(args.dataset, root, tokenizer, val_fraction=args.val_fraction)
        data = TokenData(train_bin, val_bin, dt, args.block_size, device, seed=args.seed)

    cfg = GPTConfig(vocab_size=vocab, block_size=args.block_size, n_layer=args.n_layer,
                    n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout, bias=args.bias)
    model = GPT(cfg).to(device)
    if args.init_from and not (args.checkpoint and os.path.exists(args.checkpoint)):
        load_hf_gpt2(model, args.init_from)  # before any resume, so a checkpoint always wins
        print(f"Initialized from Hugging Face weights: {args.init_from}")
    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model)
    optimizer = model.configure_optimizers(args.weight_decay, args.lr,
                                            (args.beta1, args.beta2), device)
    return {"tokenizer": tokenizer, "data": data, "model": model,
            "optimizer": optimizer, "device": device, "dtype": dtype, "vocab_size": vocab}


def _raw(model):
    return getattr(model, "_orig_mod", model)


def autocast_ctx(device, dtype):
    if torch.device(device).type == "cuda" and dtype in ("bfloat16", "float16"):
        return torch.autocast(device_type="cuda", dtype=getattr(torch, dtype))
    return nullcontext()


@torch.no_grad()
def evaluate(model, data, batch_size, eval_iters, ctx):
    """Mean loss over ``eval_iters`` fixed batches per split. The model's training mode is restored
    afterwards (like sample_tokens), so evaluating an eval-mode model never switches dropout on."""
    was_training = model.training
    model.eval()
    try:
        return _evaluate(model, data, batch_size, eval_iters, ctx)
    finally:
        model.train(was_training)


def _evaluate(model, data, batch_size, eval_iters, ctx):
    out = {}
    data.eval_gen.manual_seed(12345)  # same eval batches every time, independent of the training stream
    for split in ("train", "val"):
        if data.bins.get(split) is None or len(data.bins[split]) <= data.block_size + 1:
            print(f"Warning: split '{split}' unavailable for eval; skipping its metric.")
            continue
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            x, y = data.get_batch(split, batch_size, gen=data.eval_gen)
            with ctx:
                _, loss = model(x, y)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    return out


# --------------------------------------------------------------------------- #
# Checkpointing
# --------------------------------------------------------------------------- #
def save_checkpoint(path, model, optimizer, step, data, args, best_val, scaler=None):
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save({
        "model": _raw(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "best_val": best_val,
        "config": vars(_raw(model).cfg) if hasattr(_raw(model), "cfg") else None,
        "data_gen_state": data.gen.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "args": vars(args),
    }, tmp)
    os.replace(tmp, path)  # atomic: a preempted container never leaves a corrupt checkpoint


def maybe_resume(path, model, optimizer, data, scaler=None, args=None):
    if not path or not os.path.exists(path):
        return 0, float("inf")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    _raw(model).load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if "data_gen_state" in ckpt:
        data.gen.set_state(ckpt["data_gen_state"])
    if "torch_rng_state" in ckpt:
        torch.set_rng_state(ckpt["torch_rng_state"])
    if ckpt.get("cuda_rng_state") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    print(f"Resumed from {path} at step {ckpt['step']}")
    if args is not None:  # a new run that reuses an old --checkpoint path silently continues the old one
        old = ckpt.get("args") or {}
        diff = {k: (old[k], getattr(args, k)) for k in ("lr", "min_lr", "warmup", "dataset", "init_from")
                if k in old and old[k] != getattr(args, k, old[k])}
        if diff:
            print(f"WARNING: this checkpoint was written with different settings (saved, now): {diff}. "
                  f"If this is a new run, use a new --checkpoint and --log_csv.")
    return ckpt["step"], ckpt.get("best_val", float("inf"))


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _mirror_path(args, path):
    return os.path.join(args.mirror_dir, os.path.basename(path))


def mirror_save(args):
    """Copy the checkpoint and CSV to --mirror_dir (via a temp file, so a cut-off copy never replaces a good one),
    plus the run's config/environment/bench records."""
    if not args.mirror_dir:
        return
    os.makedirs(args.mirror_dir, exist_ok=True)
    for path in (args.checkpoint, args.log_csv):
        if path and os.path.exists(path):
            dest = _mirror_path(args, path)
            shutil.copyfile(path, dest + ".tmp")
            os.replace(dest + ".tmp", dest)
    if args.checkpoint:  # run records (config/environment/bench JSON) next to the checkpoint: small, copied once
        import glob
        run_dir = os.path.dirname(os.path.abspath(args.checkpoint))
        for pat in ("config.*.json", "environment.*.json", "bench.*.json"):
            for path in glob.glob(os.path.join(run_dir, pat)):
                dest = os.path.join(args.mirror_dir, os.path.basename(path))
                if not os.path.exists(dest):
                    shutil.copyfile(path, dest)


def mirror_restore(args):
    """Before resuming: bring back the checkpoint and CSV from --mirror_dir when the local ones are gone."""
    if not args.mirror_dir:
        return
    for path in (args.checkpoint, args.log_csv):
        if path and not os.path.exists(path) and os.path.exists(_mirror_path(args, path)):
            os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
            shutil.copyfile(_mirror_path(args, path), path)
            print(f"Restored {path} from {args.mirror_dir}")


def resolve_max_steps(args, data):
    if args.max_steps is not None:
        return args.max_steps
    if args.epochs is not None:
        tokens_per_step = args.batch_size * args.block_size * args.grad_accum
        steps_per_epoch = max(1, len(data.bins["train"]) // tokens_per_step)
        return args.epochs * steps_per_epoch
    return 20000


def train(args):
    mirror_restore(args)  # first: build_components skips --init_from when a checkpoint exists
    comp = build_components(args)
    model, optimizer, data = comp["model"], comp["optimizer"], comp["data"]
    device, dtype = comp["device"], comp["dtype"]
    ctx = autocast_ctx(device, dtype)
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == "float16" and torch.device(device).type == "cuda"))

    if len(data.bins["train"]) <= data.block_size + 1:
        raise ValueError(f"train split too short: {len(data.bins['train'])} tokens <= block_size+1 "
                         f"({data.block_size + 1}); provide a larger dataset or a smaller --block_size")
    start_step, best_val = maybe_resume(args.checkpoint, model, optimizer, data, scaler, args)
    max_steps = resolve_max_steps(args, data)
    drawn = max_steps * args.batch_size * args.block_size * args.grad_accum
    have = len(data.bins["train"])
    passes = drawn / max(have, 1)
    print(f"Training draws {drawn / 1e6:.0f}M tokens from a {have / 1e6:.0f}M-token train file ({passes:.2f} passes). "
          f"Batches are random windows with replacement, so about {100 * (1 - math.exp(-passes)):.0f}% of the file is seen at least once.")
    print(f"Model params: {_raw(model).get_num_params()/1e6:.1f}M | device={device} "
          f"dtype={dtype} | steps {start_step}->{max_steps}")

    metrics = []
    model.train()
    t_start, t_log, run_loss, run_n = time.time(), time.time(), 0.0, 0
    tokens_per_step = args.batch_size * args.block_size * args.grad_accum
    for step in range(start_step, max_steps):
        lr = utils.get_lr(step, args.warmup, max_steps, args.lr, args.min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(args.grad_accum):
            x, y = data.get_batch("train", args.batch_size)
            with ctx:
                _, loss = model(x, y)
                loss = loss / args.grad_accum
            scaler.scale(loss).backward()
            loss_accum += loss.item()
        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        run_loss += loss_accum
        run_n += 1

        do_eval = args.eval_every > 0 and (step + 1) % args.eval_every == 0
        do_sample = args.sample_every > 0 and (step + 1) % args.sample_every == 0
        ev = {}
        if do_eval:
            ev = evaluate(model, data, args.batch_size, args.eval_iters, ctx)
            print(f"  eval step {step+1}: " + " ".join(f"{k}={v}" for k, v in ev.items()))
        if do_sample and comp["tokenizer"] is not None:
            text = generate(_raw(model), comp["tokenizer"], args.sample_prompt,
                            args.sample_tokens, args.temperature, args.top_k, args.top_p,
                            device, seed=args.seed + step)
            os.makedirs(args.sample_dir, exist_ok=True)
            with open(os.path.join(args.sample_dir, f"sample_{step+1}.txt"), "w") as f:
                f.write(text)
            print(f"  sample step {step+1}: {text[:80]!r}...")

        # Log at the logging cadence even when validation is disabled; eval steps add val metrics.
        if step % args.log_every == 0 or do_eval:
            now = time.time()
            tok_s = tokens_per_step * run_n / max(now - t_log, 1e-9)
            row = {"step": step + 1, "train_loss": round(run_loss / max(run_n, 1), 6), "lr": lr,
                   "tokens": (step + 1) * tokens_per_step, "tok_s": round(tok_s, 1)}
            if "val" in ev:
                row["val_loss"] = round(ev["val"], 6)
                row["val_perplexity"] = round(utils.perplexity(ev["val"]), 4)
                if ev["val"] < best_val:
                    best_val = ev["val"]
            if step % args.log_every == 0:
                print(f"step {step}: train_loss {row['train_loss']} lr {lr:.2e} {tok_s / 1e3:.1f}k tok/s")
            utils.append_csv(args.log_csv, row)
            metrics.append(row)
            run_loss, run_n = 0.0, 0
            t_log = now
        if do_eval or do_sample:
            t_log = time.time()  # eval/sample wall time must not pollute tok/s

        out_of_time = args.time_budget_hours and (time.time() - t_start) / 3600 >= args.time_budget_hours
        if (args.save_every > 0 and (step + 1) % args.save_every == 0) or out_of_time:
            save_checkpoint(args.checkpoint, model, optimizer, step + 1, data, args, best_val, scaler)
            mirror_save(args)
            t_log = time.time()  # neither must checkpoint wall time
        if out_of_time:
            print(f"Time budget of {args.time_budget_hours} h reached at step {step + 1}. "
                  f"Re-run the same command to resume.")
            if args.log_csv:
                utils.plot_metrics(args.log_csv, os.path.splitext(args.log_csv)[0] + ".png")
            return {"model": _raw(model), "ema": None, "optimizer": optimizer, "process": data,
                    "sampler": generate, "device": device, "args": args, "metrics": metrics}

    save_checkpoint(args.checkpoint, model, optimizer, max_steps, data, args, best_val, scaler)
    mirror_save(args)
    if args.log_csv:
        utils.plot_metrics(args.log_csv, os.path.splitext(args.log_csv)[0] + ".png")

    return {"model": _raw(model), "ema": None, "optimizer": optimizer,
            "process": data, "sampler": generate, "device": device,
            "args": args, "metrics": metrics}


def generate_stories(args):
    """Sample from a trained checkpoint at several temperatures -> <sample_dir>/temperatures.txt."""
    device = utils.auto_device(args.device)
    dtype = utils.auto_dtype(device, args.dtype)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    tok = Tokenizer(ckpt["args"].get("tokenizer", args.tokenizer))
    if ckpt["config"]["vocab_size"] != tok.vocab_size:
        raise ValueError(f"--generate needs a matching tokenizer: checkpoint vocab is "
                         f"{ckpt['config']['vocab_size']} but the {tok.kind!r} tokenizer has {tok.vocab_size} "
                         f"(synthetic-vocab checkpoints cannot be decoded to text)")
    os.makedirs(args.sample_dir, exist_ok=True)
    path = os.path.join(args.sample_dir, "temperatures.txt")
    ctx = autocast_ctx(device, dtype)
    with open(path, "w") as f:
        for temp in [float(t) for t in args.temperatures.split(",")]:
            for i in range(args.num_stories):
                with ctx:
                    text = generate(model, tok, args.sample_prompt, args.sample_tokens, temp, args.top_k, args.top_p,
                                    device, seed=args.seed + i)
                f.write(f"===== temperature {temp} | story {i + 1} =====\n{text}\n\n")
    print(f"Wrote {path}")
    return path


def _bench_once(args):
    comp = build_components(args)
    model, opt, data = comp["model"], comp["optimizer"], comp["data"]
    device, dtype = comp["device"], comp["dtype"]
    ctx = autocast_ctx(device, dtype)
    print(f"Model params: {_raw(model).get_num_params() / 1e6:.1f}M | device={device} dtype={dtype} | "
          f"micro-batch {args.batch_size} x accum {args.grad_accum}")
    model.train()
    warm = 3
    for i in range(args.bench + warm):
        if i == warm:
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x, y = data.get_batch("train", args.batch_size)
            with ctx:
                _, loss = model(x, y)
            (loss / args.grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        loss.item()
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    return (time.time() - t0) / args.bench, device, dtype


def bench(args, out_dir=None):
    """Time a few optimizer steps on synthetic tokens and project the cost of the run.

    On a CUDA out-of-memory error the micro-batch is halved (and accumulation doubled, so
    sequences per step stay the same) until it fits; the settings that fit are reported.
    With ``out_dir`` the numbers are also written to ``out_dir/bench.<utc>.json`` (with device_info) and the path returned.
    """
    args.dataset = "synthetic"
    args.vocab_size = args.vocab_size or 50257
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB)")
    while True:
        try:
            sec, device, dtype = _bench_once(args)
            break
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if args.batch_size == 1:
                raise
            args.batch_size, args.grad_accum = args.batch_size // 2, args.grad_accum * 2
            print(f"CUDA out of memory; retrying with --batch_size {args.batch_size} --grad_accum {args.grad_accum}")
    peak = None
    if torch.device(device).type == "cuda":
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
        print(f"peak GPU memory {peak:.1f} GiB "
              f"(use --batch_size {args.batch_size} --grad_accum {args.grad_accum})")
    tokens_per_step = args.batch_size * args.block_size * args.grad_accum
    tps = tokens_per_step / sec
    steps = args.max_steps or 20000
    hours = sec * steps / 3600
    print(f"{sec:.3f} s/step  ({tps / 1e3:.1f}k tok/s)")
    print(f"Projected: {hours:.2f} h for {steps} steps ({steps * tokens_per_step / 1e9:.2f}B tokens) "
          f"= ${hours * args.price_per_hour:.2f} at ${args.price_per_hour}/h")
    if not out_dir:
        return None
    import json
    rec = {"utc": utils.utc_stamp(), "git_sha": utils.git_sha(), "device": str(device), "dtype": str(dtype),
           "steps_timed": args.bench, "batch_size": args.batch_size, "grad_accum": args.grad_accum,
           "block_size": args.block_size, "tokens_per_step": tokens_per_step,
           "sec_per_step": round(sec, 4), "tok_s": round(tps, 1),
           "peak_mem_gib": round(peak, 2) if peak is not None else None,
           "projected": {"steps": steps, "tokens": steps * tokens_per_step, "hours": round(hours, 3),
                         "price_per_hour": args.price_per_hour, "cost_usd": round(hours * args.price_per_hour, 2)},
           "device_info": utils.device_info()}
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"bench.{rec['utc']}.json")
    with open(path, "w") as f:
        json.dump(rec, f, indent=2)
    print(f"bench record: {path}")
    return path


# --------------------------------------------------------------------------- #
# Built-in correctness verification (--test)
# --------------------------------------------------------------------------- #
def _test_args(**over):
    args = build_parser().parse_args([])
    args.dataset = "synthetic"
    args.tokenizer = "bytes"
    args.vocab_size = 64
    args.n_layer, args.n_head, args.n_embd = 2, 2, 64
    args.block_size = 16
    args.batch_size = 4
    args.dropout = 0.0
    args.device = "cpu"
    args.dtype = "float32"
    args.deterministic = True
    args.checkpoint = ""
    args.log_csv = ""
    for k, v in over.items():
        setattr(args, k, v)
    return args


def _step_once(model, optimizer, data, batch_size, lr=1e-3):
    for g in optimizer.param_groups:
        g["lr"] = lr
    x, y = data.get_batch("train", batch_size)
    optimizer.zero_grad(set_to_none=True)
    _, loss = model(x, y)
    loss.backward()
    optimizer.step()
    return loss.item()


def _run_steps(args, n, lr=1e-3):
    comp = build_components(args)
    losses = [_step_once(comp["model"], comp["optimizer"], comp["data"], args.batch_size, lr)
              for _ in range(n)]
    return comp, losses


def run_tests():
    checks, skipped = [], []

    class _Skip(Exception):
        """Raised by a check whose optional dependency is missing; reported, never counted as a pass."""

    def check(name, fn):
        try:
            fn()
            checks.append(name)
        except _Skip as e:
            skipped.append(f"{name} ({e})")
        except Exception as e:
            print(f"Check failed: {name}: {e}")
            sys.exit(1)

    # 1. Init loss sanity: fresh model loss ~ ln(vocab).
    def init_loss():
        args = _test_args()
        comp = build_components(args)
        x, y = comp["data"].get_batch("train", args.batch_size)
        _, loss = comp["model"](x, y)
        expected = math.log(args.vocab_size)
        assert abs(loss.item() - expected) < 0.7, f"init loss {loss.item():.3f} vs ln(V)={expected:.3f}"
    check("init_loss_sanity", init_loss)

    # 2. Forward pass shape + finite loss.
    def forward_pass():
        args = _test_args()
        comp = build_components(args)
        x, y = comp["data"].get_batch("train", args.batch_size)
        logits, loss = comp["model"](x, y)
        assert logits.shape == (args.batch_size, args.block_size, args.vocab_size)
        assert torch.isfinite(loss).all()
        gen_logits, _ = comp["model"](x)
        assert gen_logits.shape[1] == 1  # inference returns only last position
    check("forward_pass", forward_pass)

    # 3. Loss decreases when overfitting a fixed tiny batch.
    def loss_decreases():
        args = _test_args()
        comp = build_components(args)
        model, opt, data = comp["model"], comp["optimizer"], comp["data"]
        x, y = data.get_batch("train", args.batch_size)
        first = last = None
        for i in range(60):
            opt.zero_grad(set_to_none=True)
            _, loss = model(x, y)
            loss.backward()
            opt.step()
            if i == 0:
                first = loss.item()
            last = loss.item()
        assert last < first - 0.5, f"loss did not decrease: {first:.3f} -> {last:.3f}"
    check("loss_decreases", loss_decreases)

    # 4. Deterministic reproducibility: same seed -> identical losses.
    def reproducibility():
        _, a = _run_steps(_test_args(), 8)
        _, b = _run_steps(_test_args(), 8)
        for i, (x, y) in enumerate(zip(a, b)):
            assert abs(x - y) < 1e-6, f"step {i}: {x} != {y}"
    check("deterministic_reproducibility", reproducibility)

    # 5. Checkpoint restart matches an uninterrupted run (incl. RNG / data-generator / scaler state).
    def checkpoint_restart():
        import tempfile
        ckpt = os.path.join(tempfile.mkdtemp(), "ck.pt")
        K, M = 5, 5
        # Reference: uninterrupted K+M steps.
        comp = build_components(_test_args())
        ref = [_step_once(comp["model"], comp["optimizer"], comp["data"], 4) for _ in range(K + M)]
        # Interrupted: K steps, save, reload into fresh objects, M more steps.
        c1 = build_components(_test_args())
        for _ in range(K):
            _step_once(c1["model"], c1["optimizer"], c1["data"], 4)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        save_checkpoint(ckpt, c1["model"], c1["optimizer"], K, c1["data"], _test_args(), float("inf"), scaler)
        saved = torch.load(ckpt, weights_only=False)
        assert "torch_rng_state" in saved and "data_gen_state" in saved and saved["scaler"] is not None
        c2 = build_components(_test_args())
        scaler2 = torch.amp.GradScaler("cuda", enabled=False)
        maybe_resume(ckpt, c2["model"], c2["optimizer"], c2["data"], scaler2)
        resumed = [_step_once(c2["model"], c2["optimizer"], c2["data"], 4) for _ in range(M)]
        for i, (r, s) in enumerate(zip(ref[K:], resumed)):
            assert abs(r - s) < 1e-5, f"resume step {i}: {r} != {s}"
    check("checkpoint_restart", checkpoint_restart)

    # 6. metrics.csv is written at the logging cadence even when eval_every=0.
    def metric_dependency():
        import tempfile
        d = tempfile.mkdtemp()
        args = _test_args(max_steps=3, eval_every=2, eval_iters=2, save_every=0,
                          log_csv=os.path.join(d, "m.csv"), log_every=1)
        train(args)  # must not crash even with tiny synthetic val
        args0 = _test_args(max_steps=3, eval_every=0, sample_every=0, save_every=0,
                           log_csv=os.path.join(d, "m0.csv"), log_every=1)
        train(args0)  # eval_every=0 path must not crash and must still log
        import csv as _csv
        with open(os.path.join(d, "m0.csv")) as f:
            rows = list(_csv.DictReader(f))
        assert len(rows) == 3 and all(r["train_loss"] and r["tok_s"] for r in rows), rows
        utils.plot_metrics("does_not_exist.csv", "x.png")  # missing file -> no crash
    check("graceful_metric_dependency", metric_dependency)

    # 6a. Evaluation columns are named in the header even when the first row has none,
    #     and an old short-header file is upgraded in place.
    def csv_header():
        import csv as _csv
        import tempfile
        plain = {"step": 1, "train_loss": 2.0, "lr": 0.1, "tokens": 8, "tok_s": 9.0}
        with tempfile.TemporaryDirectory() as d:
            new, old = os.path.join(d, "new.csv"), os.path.join(d, "old.csv")
            with open(old, "w") as f:
                f.write("step,train_loss,lr,tokens,tok_s\n1,2.0,0.1,8,9.0\n")
            utils.append_csv(new, plain)
            for path in (new, old):
                utils.append_csv(path, {**plain, "step": 2, "val_loss": 1.5, "val_perplexity": 4.5})
                with open(path) as f:
                    rows = list(_csv.DictReader(f))
                assert [r["step"] for r in rows] == ["1", "2"], rows
                assert rows[0]["val_loss"] == "" and rows[1]["val_loss"] == "1.5", rows
                assert rows[1]["val_perplexity"] == "4.5" and None not in rows[1], rows
    check("csv_header", csv_header)

    # 6a. An extra metric becomes a new column; later rows without it leave it blank, values stay aligned.
    def csv_extra_columns():
        import csv as _csv
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.csv")
            utils.append_csv(path, {"step": 1, "train_loss": 2.0})
            utils.append_csv(path, {"step": 2, "train_loss": 1.9, "wikitext_loss": 3.3})
            utils.append_csv(path, {"step": 3, "train_loss": 1.8})
            with open(path) as f:
                rows = list(_csv.DictReader(f))
            assert [r["wikitext_loss"] for r in rows] == ["", "3.3", ""], rows
            assert [r["train_loss"] for r in rows] == ["2.0", "1.9", "1.8"] and None not in rows[2], rows
    check("csv_extra_columns", csv_extra_columns)

    # 6b. Sampling restores the model's training mode, even when generation raises.
    def sampling_restores_mode():
        from sampler import sample_tokens
        args = _test_args()
        comp = build_components(args)
        m = comp["model"]
        m.train()
        idx = torch.tensor([[1, 2, 3]], dtype=torch.long)
        out = sample_tokens(m, idx, 3, temperature=0.8, top_k=5)
        assert out.shape[1] == 6 and m.training, "sample_tokens must restore model.train()"

        class Boom:
            training = True
            cfg = GPTConfig(vocab_size=64, block_size=16, n_layer=1, n_head=1, n_embd=8)
            def eval(self):
                self.training = False
                return self
            def train(self, mode=True):
                self.training = mode
                return self
            def __call__(self, x):
                raise RuntimeError("boom")
        stub = Boom()
        try:
            sample_tokens(stub, idx, 1, temperature=0.8)
            raise AssertionError("expected RuntimeError")
        except RuntimeError:
            pass
        assert stub.training, "training mode must be restored even on exception"
    check("sampling_restores_mode", sampling_restores_mode)

    # 6c. top_k=0 disables top-k filtering (must not reach torch.topk with k=0).
    def topk_zero_disabled():
        args = _test_args(vocab_size=257)  # match the byte tokenizer's vocab so prompts encode in-range
        comp = build_components(args)
        tok = Tokenizer("bytes")
        a = generate(comp["model"], tok, "ab", 5, 0.8, None, None, "cpu", seed=7)
        b = generate(comp["model"], tok, "ab", 5, 0.8, 0, None, "cpu", seed=7)
        assert a == b, "top_k=0 must behave like top_k=None"
    check("topk_zero_disabled", topk_zero_disabled)

    # 6d. stop_token ends finished rows (padded with it) and stops early; stop strings cut the continuation only.
    def stop_handling():
        from sampler import sample_tokens, truncate_at
        comp = build_components(_test_args())
        m = comp["model"]
        idx = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
        first = sample_tokens(m, idx, 1, temperature=0.0)[:, -1]
        out = sample_tokens(m, idx, 10, temperature=0.0, stop_token=int(first[0]))
        assert out[0, 3] == first[0] and (out[0, 3:] == first[0]).all(), "a finished row must stay finished"
        if first[0] == first[1]:
            assert out.shape[1] == 4, "generation must stop once every row is finished"
        assert sample_tokens(m, idx, 5, temperature=0.0).shape[1] == 8, "no stop_token: full length"
        assert truncate_at("x = 1\ny = 2\n", ["\n"]) == "x = 1"
        assert truncate_at("a\nb\nc", ["\n"], start=2) == "a\nb", "stops inside the prompt are ignored"
        assert truncate_at("abc", None) == "abc"
    check("stop_handling", stop_handling)

    # 6e. KV cache and left padding change speed only: greedy tokens match uncached sampling of each prompt
    #     alone, including past block_size (16 here), where the cache gives way to window recompute.
    def kv_cache_and_padding():
        from sampler import pad_left, sample_tokens
        torch.manual_seed(0)
        m = GPT(GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32)).eval()
        p = torch.tensor([[3, 1, 4, 1, 5]])
        slow = sample_tokens(m, p, 20, temperature=0.0, use_cache=False)
        fast = sample_tokens(m, p, 20, temperature=0.0)
        assert torch.equal(slow, fast), f"cache changed the tokens:\n{slow}\n{fast}"
        prompts = [[7, 8, 9], [1, 2, 3, 4, 5, 6, 7, 8, 9], [5]]
        idx, mask = pad_left(prompts, 0)
        batch = sample_tokens(m, idx, 12, temperature=0.0, attention_mask=mask)
        for row, pr in zip(batch, prompts):
            alone = sample_tokens(m, torch.tensor([pr]), 12, temperature=0.0, use_cache=False)[0]
            assert torch.equal(row[idx.size(1):], alone[len(pr):]), f"padding changed prompt {pr}"
        full, _ = m(idx[1:2], full_logits=True)
        pos = torch.arange(idx.size(1))[None]
        last, _ = m.forward_cached(idx[1:2], pos, mask[1:2].bool())
        assert torch.allclose(full[:, -1], last, atol=1e-5), "prefill logits must match the plain forward"
        try:
            sample_tokens(m, idx, 2, attention_mask=mask, use_cache=False)
            raise AssertionError("padding without the cache must raise")
        except ValueError:
            pass
    check("kv_cache_and_padding", kv_cache_and_padding)

    # 4b. --mirror_dir: saves are copied there, and a run whose local files vanished resumes from the copy.
    def mirror_dir_resume():
        import tempfile
        d = tempfile.mkdtemp()
        base = dict(checkpoint=os.path.join(d, "local", "c.pt"), log_csv=os.path.join(d, "local", "m.csv"),
                    mirror_dir=os.path.join(d, "drive"), save_every=2, eval_every=0, sample_every=0, warmup=1)
        train(_test_args(max_steps=4, **base))
        assert os.path.exists(os.path.join(d, "drive", "c.pt")) and os.path.exists(os.path.join(d, "drive", "m.csv"))
        shutil.rmtree(os.path.join(d, "local"))  # the Colab VM was recycled
        train(_test_args(max_steps=6, **base))
        ck = torch.load(os.path.join(d, "drive", "c.pt"), map_location="cpu", weights_only=False)
        assert ck["step"] == 6, f"expected to resume to step 6, got {ck['step']}"
    check("mirror_dir_resume", mirror_dir_resume)

    # 6d. Indexed CUDA device strings ("cuda:0") enable the same paths as "cuda".
    def device_string_normalization():
        assert not isinstance(autocast_ctx("cuda:0", "bfloat16"), nullcontext)
        assert not isinstance(autocast_ctx("cuda", "float16"), nullcontext)
        assert isinstance(autocast_ctx("cpu", "bfloat16"), nullcontext)
        assert utils.auto_dtype("cuda:0", "float32") == "float32"
    check("device_string_normalization", device_string_normalization)

    # 7. Path handling: data caches under a temp root; auto-detect returns a writable dir.
    def path_handling():
        import tempfile
        root = utils.auto_data_root(tempfile.mkdtemp())
        assert os.path.isdir(root) and os.access(root, os.W_OK)
        assert utils.auto_data_root(None)  # never empty
    check("path_handling", path_handling)

    # 8. Special-token handling: <|endoftext|> in a text file becomes the real EOT id.
    def eot_tokenization():
        import tempfile
        d = tempfile.mkdtemp()
        txt = os.path.join(d, "docs.txt")
        with open(txt, "w") as f:
            f.write("ab<|endoftext|>cde<|endoftext|>f")
        tok = Tokenizer("bytes")
        out = tokenize_file_to_bin(txt, tok, os.path.join(d, "docs.bin"))
        ids = np.fromfile(out, dtype=np.uint16).tolist()
        assert ids == [97, 98, 256, 99, 100, 101, 256, 102, 256], ids
    check("eot_tokenization", eot_tokenization)

    # 8b. Same through the tiktoken code path (tiny offline encoding with a real special token).
    def eot_tokenization_tiktoken():
        try:
            import tiktoken
        except Exception:
            raise _Skip("tiktoken not installed")
        import tempfile
        pat = r"\'s|\'t|\'re|\'ve|\'m|\'ll|\'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
        enc = tiktoken.Encoding("tiny", pat_str=pat, mergeable_ranks={bytes([i]): i for i in range(256)},
                                special_tokens={EOT_STR: 256})
        tok = Tokenizer.__new__(Tokenizer)
        tok.kind, tok.enc, tok.vocab_size, tok.eot = "gpt2", enc, 257, enc.eot_token
        d = tempfile.mkdtemp()
        txt = os.path.join(d, "docs.txt")
        with open(txt, "w") as f:
            f.write("ab" + EOT_STR + "cde" + EOT_STR + "f")
        ids = np.fromfile(tokenize_file_to_bin(txt, tok, os.path.join(d, "docs.bin")), dtype=np.uint16).tolist()
        assert ids == [97, 98, 256, 99, 100, 101, 256, 102, 256], ids
    check("eot_tokenization_tiktoken", eot_tokenization_tiktoken)

    # 8b. write_docs_txt skips documents that contain the delimiter, so every document survives intact.
    def write_docs_skips_eot():
        import tempfile
        from process import write_docs_txt, _iter_doc_batches
        path = os.path.join(tempfile.mkdtemp(), "docs.txt")
        assert write_docs_txt(["a = 1\n", "s = '<|endoftext|>'\n", "b = 2\n"], path) == (2, 1)
        assert write_docs_txt(["c = 3\n"], path, append=True) == (1, 0)
        docs = [d for batch in _iter_doc_batches(path) for d in batch]
        assert docs == ["a = 1\n", "b = 2\n", "c = 3\n"], docs
    check("write_docs_skips_eot", write_docs_skips_eot)

    # 8c. build_python_data: per-file hash split with no overlap, size/EOT filters, token budget, and
    #     prepare_dataset("python_code") picks the files up from the cache with no download.
    def python_data_builder():
        import tempfile
        import build_python_data as bpd
        tok = Tokenizer("bytes")
        docs = ["x = '<|endoftext|>'\n", "y = 1\n" * 50_000]  # first, so they are read before the budget stops it
        docs += [f"def f{i}():\n    return {i}\n" * (1 + i % 3) for i in range(3000)]
        root = tempfile.mkdtemp()
        st = bpd.build(iter(docs), root, tok, train_tokens=40_000, val_tokens=2_000, val_every=10, batch_docs=50)
        tr, va, dt = prepare_dataset(bpd.TAG, root, tok)
        assert (tr, va) == bpd.bin_paths(root, tok) and not os.path.exists(tr + ".part")

        def split_docs(path):
            arr = np.fromfile(path, dtype=dt).tolist()
            out, cur = [], []
            for t in arr:
                if t == tok.eot:
                    out.append(bytes(cur).decode())
                    cur = []
                else:
                    cur.append(t)
            assert not cur, "every document must end with the end-of-text token"
            return out

        train_docs, val_docs = split_docs(tr), split_docs(va)
        assert st["train_tokens"] == len(np.fromfile(tr, dtype=dt)) >= 40_000, st
        assert st["val_tokens"] == len(np.fromfile(va, dtype=dt)) >= 2_000, st
        assert len(train_docs) == st["train_files"] and len(val_docs) == st["val_files"], st
        assert all(bpd.is_val(d, 10) for d in val_docs), "a non-val file reached validation"
        assert not any(bpd.is_val(d, 10) for d in train_docs), "a val file reached training"
        assert not set(train_docs) & set(val_docs), "train and val overlap"
        assert set(train_docs) | set(val_docs) <= set(docs), "documents must come back unchanged"
        assert st["skipped_eot"] == 1 and st["skipped_size"] == 1, st
    check("python_data_builder", python_data_builder)

    # 9. Parity with the reference HuggingFace GPT-2 (same weights -> same logits).
    def hf_parity():
        try:
            from transformers import GPT2Config, GPT2LMHeadModel
        except Exception:
            raise _Skip("transformers not installed")
        torch.manual_seed(0)
        cfg = GPTConfig(vocab_size=96, block_size=16, n_layer=2, n_head=2, n_embd=64, dropout=0.0)
        mine = GPT(cfg).eval()
        ref = GPT2LMHeadModel(GPT2Config(vocab_size=96, n_positions=16, n_embd=64, n_layer=2, n_head=2,
                                         resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
                                         activation_function="gelu_new")).eval()
        sd, t = ref.state_dict(), mine.transformer
        with torch.no_grad():
            for p in mine.parameters():
                p.normal_(0, 0.3)  # large, non-trivial weights (incl. biases, LN gains) so GELU variants differ
            sd["transformer.wte.weight"].copy_(t.wte.weight)
            sd["transformer.wpe.weight"].copy_(t.wpe.weight)
            sd["transformer.ln_f.weight"].copy_(t.ln_f.weight); sd["transformer.ln_f.bias"].copy_(t.ln_f.bias)
            for i, b in enumerate(t.h):
                pre = f"transformer.h.{i}."
                for name, mod in (("ln_1", b.ln_1), ("ln_2", b.ln_2)):
                    sd[pre + name + ".weight"].copy_(mod.weight); sd[pre + name + ".bias"].copy_(mod.bias)
                for name, mod in (("attn.c_attn", b.attn.c_attn), ("attn.c_proj", b.attn.c_proj),
                                  ("mlp.c_fc", b.mlp.c_fc), ("mlp.c_proj", b.mlp.c_proj)):
                    sd[pre + name + ".weight"].copy_(mod.weight.t()); sd[pre + name + ".bias"].copy_(mod.bias)
            x = torch.randint(0, 96, (2, 16))
            ours = mine.lm_head(mine.transformer.ln_f(_hidden(mine, x)))
            theirs = ref(x).logits
        assert torch.allclose(ours, theirs, atol=2e-5, rtol=1e-4), f"max diff {(ours - theirs).abs().max():.2e}"
    check("hf_gpt2_parity", hf_parity)

    # 9b. The reverse direction: random HF weights saved to a folder, loaded with load_hf_gpt2 -> identical logits.
    def hf_load_parity():
        import tempfile
        try:
            from transformers import GPT2Config, GPT2LMHeadModel
        except Exception:
            raise _Skip("transformers not installed")
        torch.manual_seed(1)
        ref = GPT2LMHeadModel(GPT2Config(vocab_size=96, n_positions=16, n_embd=64, n_layer=2, n_head=2,
                                         resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
                                         activation_function="gelu_new")).eval()
        with torch.no_grad():
            for p in ref.parameters():
                p.normal_(0, 0.3)
        folder = tempfile.mkdtemp()
        ref.save_pretrained(folder)
        mine = GPT(GPTConfig(vocab_size=96, block_size=16, n_layer=2, n_head=2, n_embd=64, dropout=0.0)).eval()
        load_hf_gpt2(mine, folder)
        x = torch.randint(0, 96, (2, 16))
        with torch.no_grad():
            ours = mine.lm_head(mine.transformer.ln_f(_hidden(mine, x)))
            theirs = ref(x).logits
        assert torch.allclose(ours, theirs, atol=2e-5, rtol=1e-4), f"max diff {(ours - theirs).abs().max():.2e}"
        bad = GPT(GPTConfig(vocab_size=96, block_size=16, n_layer=3, n_head=2, n_embd=64))
        try:
            load_hf_gpt2(bad, folder)
            raise AssertionError("a shape mismatch must raise")
        except ValueError:
            pass
    check("hf_load_parity", hf_load_parity)

    # 9c. HFGPT2 (the base model as-is) and GPT loaded with the same weights give the same loss and logits.
    def hf_adapter_matches():
        import tempfile
        try:
            from transformers import GPT2Config, GPT2LMHeadModel
        except Exception:
            raise _Skip("transformers not installed")
        from model import HFGPT2
        torch.manual_seed(2)
        ref = GPT2LMHeadModel(GPT2Config(vocab_size=96, n_positions=16, n_embd=64, n_layer=2, n_head=2,
                                         activation_function="gelu_new"))
        folder = tempfile.mkdtemp()
        ref.save_pretrained(folder)
        base = HFGPT2(folder).eval()
        mine = load_hf_gpt2(GPT(GPTConfig(vocab_size=96, block_size=16, n_layer=2, n_head=2, n_embd=64)), folder).eval()
        x, y = torch.randint(0, 96, (2, 16)), torch.randint(0, 96, (2, 16))
        with torch.no_grad():
            (la, a), (lb, b) = base(x, y), mine(x, y)
            assert torch.allclose(a, b, atol=1e-5), f"loss {a.item()} vs {b.item()}"
            fa, _ = base(x, full_logits=True)
            fb, _ = mine(x, full_logits=True)
            assert fa.shape == (2, 16, 96) and torch.allclose(fa, fb, atol=2e-5, rtol=1e-4)
            assert mine(x)[0].shape == (2, 1, 96) and base(x)[0].shape == (2, 1, 96)
            from sampler import pad_left, sample_tokens
            p = torch.randint(0, 96, (1, 5))
            assert torch.equal(sample_tokens(base, p, 14, temperature=0.0, use_cache=False),
                               sample_tokens(base, p, 14, temperature=0.0)), "HF cache changed the tokens"
            prompts = [[7, 8, 9], [1, 2, 3, 4, 5, 6, 7]]
            idx, mask = pad_left(prompts, 0)
            batch = sample_tokens(base, idx, 6, temperature=0.0, attention_mask=mask)
            for row, pr in zip(batch, prompts):
                alone = sample_tokens(base, torch.tensor([pr]), 6, temperature=0.0, use_cache=False)[0]
                assert torch.equal(row[idx.size(1):], alone[len(pr):]), f"HF padding changed prompt {pr}"
    check("hf_adapter_matches", hf_adapter_matches)

    # 10. Generation: the sampling RNG must live on the model's device (this crashed on CUDA before).
    def generator_device():
        from sampler import make_generator
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            assert make_generator(0, dev).device.type == dev
            cfg = GPTConfig(vocab_size=257, block_size=16, n_layer=1, n_head=2, n_embd=32)
            m = GPT(cfg).to(dev).eval()
            text = generate(m, Tokenizer("bytes"), "ab", max_new_tokens=5, temperature=0.8, top_k=10, device=dev, seed=3)
            assert isinstance(text, str)
        if "cuda" not in devices:
            print("  (no CUDA here: the cuda generation path ran only on CPU)")
    check("generator_device", generator_device)

    # 11b. P1 regressions: eval leaves the training stream alone (G3), --no-bias works (G2), truncated download fails (G4)
    def p1_regressions():
        import io
        import tempfile
        import process as _proc
        comp = build_components(_test_args())
        data, model = comp["data"], comp["model"]
        before = data.gen.get_state().clone()
        evaluate(model, data, 4, 2, nullcontext())
        assert torch.equal(before, data.gen.get_state()), "evaluate() must not advance the training generator"
        model.eval()
        evaluate(model, data, 4, 2, nullcontext())
        assert not model.training, "evaluate() must leave an eval-mode model in eval mode"
        model.train()
        evaluate(model, data, 4, 2, nullcontext())
        assert model.training, "evaluate() must put a training model back in train mode"
        a = build_parser().parse_args(["--no-bias"])
        assert a.bias is False and build_parser().parse_args([]).bias is True
        class _R(io.BytesIO):
            headers = {"Content-Length": "100"}
            def __enter__(self): return self
            def __exit__(self, *e): return False
        real = _proc.urllib.request.urlopen
        _proc.urllib.request.urlopen = lambda req: _R(b"x" * 10)
        try:
            dest = os.path.join(tempfile.mkdtemp(), "f.txt")
            try:
                _proc._download("http://example.invalid/f", dest)
                raise AssertionError("truncated download must raise")
            except IOError:
                pass
            assert not os.path.exists(dest) and not os.path.exists(dest + ".part")
        finally:
            _proc.urllib.request.urlopen = real
    check("p1_regressions", p1_regressions)

    # 11. run metadata files are written and parse back
    check("run_metadata", _check_run_metadata)

    # 12. run records: bench JSON, metrics summary, mirrored records
    check("run_records", _check_run_records)

    if skipped:
        print(f"{len(checks)} checks passed, {len(skipped)} SKIPPED: " + "; ".join(skipped))
        if os.environ.get("REQUIRE_ALL_CHECKS") == "1":
            print("REQUIRE_ALL_CHECKS=1: a skipped check is a failure.")
            sys.exit(1)
        return
    print("All checks passed.")


def _hidden(model, idx):
    """Final hidden states of every position (the model itself only returns the last at inference)."""
    pos = torch.arange(0, idx.size(1), dtype=torch.long)
    x = model.transformer.wte(idx) + model.transformer.wpe(pos)
    for block in model.transformer.h:
        x = block(x)
    return x


def _check_run_metadata():
    import json
    import tempfile
    d = tempfile.mkdtemp()
    _check_git_sha_fallback()
    utils.write_run_metadata(_test_args(), d)
    cfg = json.load(open(__import__("glob").glob(os.path.join(d, "config.*.json"))[0]))
    env = json.load(open(__import__("glob").glob(os.path.join(d, "environment.*.json"))[0]))
    assert "args" in cfg and cfg["args"]["dataset"] == "synthetic" and "git_sha" in cfg
    assert env["python"] and env["torch"] and "cuda_available" in env
    assert env["host"] in ("modal", "colab", "kaggle", "local") and "gpus" in env and env["cpu_count"]
    assert env["gpu"] == (env["gpus"][0]["name"] if env["gpus"] else None)


def _check_run_records():
    """bench writes a parseable bench.<utc>.json; summarize_metrics reads a run CSV; mirror_save copies the records."""
    import json
    import tempfile
    d = tempfile.mkdtemp()
    a = _test_args(bench=2, max_steps=100, price_per_hour=1.0)
    path = bench(a, d)
    rec = json.load(open(path))
    assert rec["steps_timed"] == 2 and rec["tok_s"] > 0 and rec["tokens_per_step"] == a.batch_size * a.block_size * a.grad_accum
    assert rec["projected"]["steps"] == 100 and rec["device_info"]["host"] and rec["peak_mem_gib"] is None
    assert bench(_test_args(bench=1), None) is None
    csv_path = os.path.join(d, "metrics.csv")
    rows = [{"step": 10 * i, "train_loss": 3.0 - 0.1 * i, "lr": 1e-4, "tokens": 1000 * (i + 1), "tok_s": 500.0 + i}
            for i in range(12)]
    rows[5].update(val_loss=2.5, val_perplexity=12.18)
    rows[11].update(val_loss=2.6, val_perplexity=13.46)
    for r in rows:
        utils.append_csv(csv_path, r)
    sm = utils.summarize_metrics(csv_path, price_per_hour=2.0)
    assert sm["last_step"] == 110 and sm["tokens"] == 12000
    assert sm["final_val_loss"] == 2.6 and sm["best_val_loss"] == 2.5 and sm["best_val_step"] == 50
    assert sm["final_val_perplexity"] == 13.46 and sm["median_tok_s"] == 505.5
    assert abs(sm["final_train_loss_mean_last10"] - round(sum(3.0 - 0.1 * i for i in range(2, 12)) / 10, 4)) < 1e-9
    assert sm["est_gpu_hours"] == round(12000 / 505.5 / 3600, 3) and sm["est_cost_usd"] == round(sm["est_gpu_hours"] * 2.0, 2)
    utils.write_run_metadata(a, d, "train")
    m = os.path.join(d, "mirror")
    mirror_save(_test_args(checkpoint=os.path.join(d, "ckpt.pt"), log_csv=csv_path, mirror_dir=m))
    names = os.listdir(m)
    for pre in ("config.train.", "environment.train.", "bench."):
        assert any(n.startswith(pre) and n.endswith(".json") for n in names), (pre, names)
    assert "metrics.csv" in names


def _check_git_sha_fallback():
    """Without a git binary (as in the Modal image) the SHA must come from GIT_SHA."""
    import subprocess
    from unittest import mock
    with mock.patch.object(subprocess, "run", side_effect=FileNotFoundError("git")), \
            mock.patch.dict(os.environ, {"GIT_SHA": "abc123"}):
        assert utils.git_sha() == "abc123", "GIT_SHA must be used when git is missing"


def main():
    args = build_parser().parse_args()
    if args.test:
        run_tests()
        return
    if args.data_root:
        args.data_root = utils.auto_data_root(args.data_root)
    run_dir = os.path.dirname(os.path.abspath(args.checkpoint)) if args.checkpoint else os.path.abspath(args.sample_dir)
    utils.write_run_metadata(args, run_dir, utils.run_tag(args))
    if args.bench:
        bench(args, run_dir)
        return
    if args.generate:
        generate_stories(args)
        return
    train(args)


if __name__ == "__main__":
    main()
