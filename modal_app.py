"""Modal execution layer for gpt2-tinystories: a thin wrapper around ``train.py``.
 
Modes:
 
    modal run modal_app.py::preflight                                                                # no GPU: imports, versions, volume
    modal run modal_app.py::smoke                                                                    # tiny train + commit/reload check
    modal run modal_app.py::build_data                                                               # no GPU: Python corpus -> /vol/data/python_code-gpt2-*.bin
    modal run modal_app.py::bench --steps 20                                                         # measured tok/s and projected cost
    modal run modal_app.py::train --dataset tinystories --max-steps 20000 --time-budget-hours 7
    modal run modal_app.py::generate --checkpoint /vol/runs/gpt2/ckpt.pt --sample-prompt "Once upon a time"
    modal run modal_app.py::export --run-name py-cpt-1b                                              # run + bench records -> ./results/
 
Checkpoints are made durable by committing the Volume
every 5 minutes while a job runs and again when it ends; readers call volume.reload() first.
TIKTOKEN_CACHE_DIR points into /vol/cache so the BPE vocab is not re-downloaded.
"""
 
import os
import subprocess
import sys
import time
 
import modal
 
VOL_MOUNT = "/vol"
VOL_NAME = "gpt2-tinystories"
GPU = os.environ.get("MODAL_GPU", "L4")  # e.g. MODAL_GPU=A100 modal run ...
 
 
def _git_sha():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or "unknown"
    except Exception:
        return "unknown"
 
 
app = modal.App("gpt2-tinystories")
volume = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
 
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("numpy", "tiktoken", "matplotlib", "transformers", "datasets")
    .env({"GIT_SHA": _git_sha()})
    .add_local_python_source("train", "model", "process", "sampler", "utils", "build_python_data", "evals")
)
 
CACHE_ENV = {
    "TORCH_HOME": f"{VOL_MOUNT}/cache/torch",
    "TIKTOKEN_CACHE_DIR": f"{VOL_MOUNT}/cache/tiktoken",
    "HF_HOME": f"{VOL_MOUNT}/cache/hf",
}
 
 
def _run(cmd, timeout_s, commit_every=300):
    """Run ``cmd``; commit the Volume every ``commit_every`` s so checkpoints survive preemption.
    Raises RuntimeError (with the exit code) when the command fails or times out."""
    print("+ " + " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd)
    start = time.time()
    try:
        while True:
            try:
                rc = p.wait(timeout=commit_every)
                break
            except subprocess.TimeoutExpired:
                if time.time() - start > timeout_s:
                    p.kill()
                    raise RuntimeError(f"command timed out after {timeout_s}s: {' '.join(cmd)}")
                try:
                    volume.commit()
                except Exception as e:  # keep training; the final commit still runs
                    print(f"[warn] periodic volume.commit failed: {e}", flush=True)
    except BaseException:
        if p.poll() is None:
            p.kill()
        raise
    if rc != 0:
        raise RuntimeError(f"command failed ({rc}): {' '.join(cmd)}")
 
 
@app.function(image=image, volumes={VOL_MOUNT: volume}, timeout=3600, env=CACHE_ENV)
def preflight():
    import torch
    import tiktoken
    print(f"python={sys.version.split()[0]} torch={torch.__version__} tiktoken={tiktoken.__version__} "
          f"cuda_available={torch.cuda.is_available()} cuda={torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"gpu={torch.cuda.get_device_name(0)}")
    volume.reload()
    print(f"volume {VOL_NAME!r} mounted at {VOL_MOUNT}:", os.path.isdir(VOL_MOUNT))
    return {"torch": str(torch.__version__), "cuda": torch.cuda.is_available()}
 
 
def _column(csv_path, name):
    import csv
    with open(csv_path) as f:
        return [int(r[name]) for r in csv.DictReader(f)]
 
 
@app.function(image=image, volumes={VOL_MOUNT: volume}, gpu=GPU, timeout=5400, env=CACHE_ENV)
def smoke(max_steps: int = 40):
    # Run twice in a fresh folder: the second call must resume on the GPU, not start over.
    run_dir = f"{VOL_MOUNT}/smoke/{int(time.time())}"
    for n in (max_steps, max_steps + 20):
        _run([sys.executable, "train.py", "--dataset", "shakespeare", "--tokenizer", "bytes",
              "--max_steps", str(n), "--n_layer", "4", "--n_head", "4", "--n_embd", "128",
              "--block_size", "128", "--batch_size", "8", "--grad_accum", "1", "--warmup", "5",
              "--eval_every", "20", "--eval_iters", "2", "--sample_every", "40", "--sample_tokens", "60",
              "--save_every", "20", "--log_every", "10", "--data_root", f"{VOL_MOUNT}/data",
              "--checkpoint", f"{run_dir}/ck.pt", "--log_csv", f"{run_dir}/m.csv",
              "--sample_dir", f"{run_dir}/samples"], 3600)
        volume.commit()  # durable before the next run reads it
        volume.reload()
    assert os.path.exists(f"{run_dir}/ck.pt"), "checkpoint missing after commit+reload"
    seen = _column(f"{run_dir}/m.csv", "step")
    assert seen == sorted(set(seen)) and seen[-1] == max_steps + 20, f"resume did not continue: steps logged {seen}"
    print("smoke OK: checkpoint committed, reloaded and resumed")
    return {"checkpoint": f"{run_dir}/ck.pt"}
 
 
@app.function(image=image, volumes={VOL_MOUNT: volume}, cpu=8, memory=16384, timeout=6 * 3600, env=CACHE_ENV)
def build_data(train_tokens: float = 1.6e9, val_tokens: float = 5e6, val_every: int = 200):
    # No GPU: streaming and tokenizing the Python corpus on an L4 would bill idle GPU time.
    _run([sys.executable, "build_python_data.py", "--data_root", f"{VOL_MOUNT}/data",
          "--train_tokens", str(train_tokens), "--val_tokens", str(val_tokens),
          "--val_every", str(val_every)], 6 * 3600)
    volume.commit()
    return {"data_root": f"{VOL_MOUNT}/data", "dataset": "python_code"}
 
 
@app.function(image=image, volumes={VOL_MOUNT: volume}, gpu=GPU, timeout=5400, env=CACHE_ENV)
def bench(steps: int = 20):
    # Records (bench/config/environment JSON) go to their own folder per call; `export` picks up the latest.
    out = f"{VOL_MOUNT}/bench/{GPU}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}"
    _run([sys.executable, "train.py", "--bench", str(steps), "--checkpoint", f"{out}/unused.pt",
          "--sample_dir", f"{out}/samples"], 3600)
    volume.commit()
    return {"bench_steps": steps, "records": out}
 
 
@app.function(image=image, volumes={VOL_MOUNT: volume}, gpu=GPU, timeout=86400, env=CACHE_ENV)
def train(dataset: str = "tinystories", max_steps: int = 20000, time_budget_hours: float = 7.0,
          batch_size: int = 8, grad_accum: int = 8, run_name: str = "gpt2", lr: float = 6e-4,
          min_lr: float = 6e-5, warmup: int = 500, init_from: str = "", val_fraction: float = 0.1,
          sample_prompt: str = ""):
    # One folder per run_name: a checkpoint in it is resumed, so never reuse a name for a new experiment.
    run_dir = f"{VOL_MOUNT}/runs/{run_name}"
    cmd = [sys.executable, "train.py", "--dataset", dataset, "--max_steps", str(max_steps),
           "--eval_every", "500", "--sample_every", "1000",
           "--batch_size", str(batch_size), "--grad_accum", str(grad_accum),
           "--lr", str(lr), "--min_lr", str(min_lr), "--warmup", str(warmup),
           "--val_fraction", str(val_fraction),
           "--time_budget_hours", str(time_budget_hours),
           "--data_root", f"{VOL_MOUNT}/data", "--checkpoint", f"{run_dir}/ckpt.pt",
           "--log_csv", f"{run_dir}/metrics.csv", "--sample_dir", f"{run_dir}/samples"]
    if init_from:
        cmd += ["--init_from", init_from]
    if sample_prompt:  # default is train.py's "Once upon a time" (TinyStories)
        cmd += ["--sample_prompt", sample_prompt]
    _run(cmd, int(time_budget_hours * 3600) + 1800)
    volume.commit()
    volume.reload()
    assert os.path.exists(f"{run_dir}/ckpt.pt")
    return {"checkpoint": f"{run_dir}/ckpt.pt", "metrics": f"{run_dir}/metrics.csv"}
 
 
@app.function(image=image, volumes={VOL_MOUNT: volume}, timeout=600, env=CACHE_ENV)
def collect_records(run_name: str = "", price_per_hour: float = 0.82):
    """No GPU. Small, commit-worthy records as {file name: bytes}: a run's metrics CSV, its latest config and
    environment JSON, a summary (utils.summarize_metrics plus git SHA, GPU and number of launches), and the latest bench."""
    import glob
    import json

    import utils

    volume.reload()
    files = {}
    if run_name:
        d = f"{VOL_MOUNT}/runs/{run_name}"
        if not os.path.isdir(d):
            raise FileNotFoundError(f"no run folder {d}")
        cfgs = sorted(glob.glob(f"{d}/config.train.*.json"))
        envs = sorted(glob.glob(f"{d}/environment.train.*.json"))
        summary = {"run_name": run_name, "launches": len(cfgs)}
        if os.path.exists(f"{d}/metrics.csv"):
            files[f"metrics_{run_name}.csv"] = open(f"{d}/metrics.csv", "rb").read()
            summary.update(utils.summarize_metrics(f"{d}/metrics.csv", price_per_hour))
        if cfgs:
            files[f"config_{run_name}.json"] = open(cfgs[-1], "rb").read()
            summary["git_sha"] = json.load(open(cfgs[-1])).get("git_sha")
        if envs:
            files[f"env_{run_name}.json"] = open(envs[-1], "rb").read()
            env = json.load(open(envs[-1]))
            summary.update(host=env.get("host"), gpu=env.get("gpu"))
        files[f"summary_{run_name}.json"] = json.dumps(summary, indent=2).encode()
        temps = f"{d}/samples/temperatures.txt"  # written by `generate`
        if os.path.exists(temps):
            files[f"samples_{run_name}.txt"] = open(temps, "rb").read()
    benches = sorted(glob.glob(f"{VOL_MOUNT}/bench/*/bench.*.json"), key=os.path.basename)
    if benches:
        info = json.load(open(benches[-1]))["device_info"]
        slug = "".join(c if c.isalnum() else "-" for c in (info.get("gpu") or "cpu")).strip("-")
        files[f"bench_{info.get('host', 'modal')}_{slug}.json"] = open(benches[-1], "rb").read()
    return files


@app.local_entrypoint()
def export(run_name: str = "", prefix: str = "python_cpt", out_dir: str = "results", price_per_hour: float = 0.82):
    """Write collect_records() into ./results/ as <prefix>_<name>, ready to commit (checkpoints never included)."""
    files = collect_records.remote(run_name, price_per_hour)
    if not files:
        print("nothing to export (no run folder named, no bench records on the Volume)")
    os.makedirs(out_dir, exist_ok=True)
    for name, data in sorted(files.items()):
        path = os.path.join(out_dir, f"{prefix}_{name}")
        with open(path, "wb") as f:
            f.write(data)
        print(path)


@app.function(image=image, volumes={VOL_MOUNT: volume}, gpu=GPU, timeout=7200, env=CACHE_ENV)
def generate(checkpoint: str = f"{VOL_MOUNT}/runs/gpt2/ckpt.pt", sample_prompt: str = "", sample_tokens: int = 0):
    volume.reload()
    run_dir = os.path.dirname(checkpoint)
    cmd = [sys.executable, "train.py", "--generate", "--checkpoint", checkpoint, "--sample_dir", f"{run_dir}/samples"]
    if sample_prompt:  # default is train.py's "Once upon a time" (TinyStories)
        cmd += ["--sample_prompt", sample_prompt]
    if sample_tokens:
        cmd += ["--sample_tokens", str(sample_tokens)]
    _run(cmd, 5400)
    volume.commit()
    return {"stories": f"{run_dir}/samples/temperatures.txt"}
 