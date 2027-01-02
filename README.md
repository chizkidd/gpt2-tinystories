# GPT‑2 124M
A PyTorch implementation of [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (Radford et al., 2019), used two ways:

- **From scratch on TinyStories** (1.3B tokens, val loss 0.991).
- **Continued pretraining on Python** from the OpenAI weights (1B tokens, Python loss 2.035 to 0.952, next-line exact match 1.4% to 17.2%); see [REPORT.md](REPORT.md).

GPT‑2 small (124M parameters): decoder‑only transformer with causal attention, pre‑LayerNorm blocks, learned positional embeddings and a weight‑tied output head.

## What matches the paper

| Component | Here | Paper / reference |
|---|---|---|
| Architecture | 12 layers, 12 heads, 768 dims, 1024 context, vocab 50,257, 124.4M parameters in total; the script prints **123.7M**, which leaves out the position embeddings | GPT-2 small (the released "124M" model; the paper's table says 117M) |
| Blocks | pre-LayerNorm, extra LayerNorm after the last block, **tanh-approximate GELU**, biases everywhere | Sec. 2.3 and the released code |
| Init | N(0, 0.02), positions N(0, 0.01), residual projections scaled by 1/sqrt(2 * n_layer) | released code; residual scaling from Sec. 2.3 |
| Tokenizer | GPT-2 byte-level BPE (`tiktoken`); `<\|endoftext\|>` in the corpus becomes the real end-of-text token (id 50256) | Sec. 2.2 |
| Parity | `python train.py --test` loads the same random weights into HuggingFace `GPT2LMHeadModel` and requires matching logits (atol 2e-5, rtol 1e-4) | released implementation |
| Optimizer | AdamW (0.9, 0.95), weight decay 0.1 on matrices only, clip 1.0, 500-step warmup then cosine to 10% | the GPT-3 / nanoGPT recipe (the GPT-2 paper does not list a schedule) |

## What differs from the paper (on purpose)

- Data is **TinyStories** (about 0.5B tokens), not WebText, so this reproduces the *architecture and training procedure*, not the paper's zero-shot benchmark numbers.
- 64 sequences x 1024 tokens (65k tokens) per step; the paper used 512 sequences. Default length is 20,000 steps, about 1.3B tokens or 2.4 passes over TinyStories.
- bf16 autocast with TF32 matmuls on GPU.

## Architecture

```mermaid
flowchart TD
    T[token ids] --> W[token embedding 50257 x 768]
    P[positions 0..1023] --> E[learned position embedding 1024 x 768]
    W --> S((add))
    E --> S
    S --> D[dropout] --> B
    subgraph B [12 pre-LayerNorm blocks]
        direction TB
        L1[LayerNorm] --> A[causal self-attention, 12 heads] --> R1((residual add))
        R1 --> L2[LayerNorm] --> M[MLP 768 to 3072 to 768, tanh GELU] --> R2((residual add))
    end
    B --> F[final LayerNorm] --> H[output projection, weights tied to token embedding] --> O[logits, next-token cross-entropy]
```

## Results: TinyStories from scratch

20,000 steps (1.31B tokens), one Modal L4, about 30k tokens per second, about 12.2 hours and \$10 billed (including CPU, memory and short test runs, December 2026). Final validation loss **0.991** (perplexity 2.70); final training loss 0.936. The validation loss is the mean over 50 random batches of 8 x 1024 tokens (`--eval_iters 50`), about 0.4M of the 5.5M validation tokens, not a pass over the whole file; the training loss is the mean of the last 9 steps.

![Loss](figures/loss.png)

`python plot_results.py` redraws this from `results/`.

## Sample stories

Unedited output, prompt `Once upon a time`, temperature 0.8. Each is the first story in that step's saved sample.

**Step 1,000**

> Once upon a time, there was a tidy garden. In the garden, there was a rare carrot that lived in a big garden. The stones were red and blue.
> One day, a little girl came to the garden. She saw the hungry carrot and wanted to eat it. The girl started to stir the dirt on the ground. Suddenly, a big wind came and blew the basket. The basket fell on the ground.
> The lonely carrot was sad because the girl wanted to eat it. She thought of a plan. She would replace the basket with spicy peppers and bring them home. The girl wrote her favorite stories to the garden. The next day, she went to the garden to make a new friend.

**Step 6,000**

> Once upon a time, there was a big, round ball. A little boy named Tom loved to play with the ball. One day, Tom was playing with the round ball in the park. He was having so much fun.
> Tom saw his friend, Sue. Sue had a sour face. Tom thought Sue would be sad if she was sad. So, Tom asked, "Why are you sad, Sue?" Sue said, "I have no one to play with." Tom wanted to help Sue and make her happy.
> Tom thought for a moment. Then, he had an idea. Tom gave Sue a big hug and said, "Let's play together!" Sue smiled and they played with the round ball. They laughed and had lots of fun. Now, Sue was not sad anymore because her friend Tom made her happy.

**Step 20,000 (end of training)**

> Once upon a time, a little boy named Tim and his mom went to the park. They saw a big tree with a rope hanging from it. Tim's mom said, "Look, Tim! The rope is hanging from the tree!"
> As they walked closer, a small bird flew out of the tree. Tim was so surprised that he jumped back and said, "Mom, I don't like the bird!" His mom smiled and said, "That's okay, Tim. The bird is just playing."
> The bird hopped on the rope and started to swing. But then, something unexpected happened. The rope turned into a swing! The bird sang a pretty song as it swung back and forth. Tim and his mom laughed and clapped. They had a fun day at the park with the swing and the bird.

## Results: continued pretraining on Python code

GPT-2 124M from the OpenAI weights, continued on 1B tokens of `codeparrot-clean` Python (LR 1e-4, one Modal L4, about 9.35 GPU hours, about \$7.67 estimated). Full write-up, ablation and reproduction: **[REPORT.md](REPORT.md)**.

| Metric | Base GPT-2 | After 1B tokens |
|---|---:|---:|
| Python held-out loss (nats) | 2.035 | **0.952** |
| Python perplexity | 7.65 | **2.59** |
| Next-line exact match (strict, n=500) | 1.4% | **17.2%** |
| Wikitext-103 loss (forgetting) | 3.481 | 4.104 |

- **Gain:** Python perplexity drops 3x and next-line exact match rises about 12x. Most of it comes early: the second 500M tokens bought only about 0.03 nats.
- **Cost:** general English. Wikitext perplexity goes from 32.5 to 60.6, and forgetting keeps growing with tokens (+0.17 nats at 100M, +0.62 at 1B).
- **LR:** 1e-4 rather than 3e-4. A 100M-token ablation found 3e-4 slightly better on Python (0.07 nats) but with twice the forgetting, and this checkpoint is the base for post-training with English instructions.

![Python CPT training curve](figures/python_cpt_loss_py-cpt-1b.png)

Unedited sample from the final checkpoint (prompt `def fibonacci(n):`, temperature 0.7, excerpt; all samples in `results/python_cpt_samples_py-cpt-1b.txt`):

```python
def fibonacci(n):
    """Returns a list of integers representing the fibonacci numbers.

    Parameters
    ----------
    n : int
        The number of Fibonacci numbers.

    Returns
    -------
    result : ndarray
        List of Fibonacci numbers.
```

It has learned the shape of real library code (numpy-style docstrings) but not to implement the function; that is the job of post-training.

## Usage

```bash
pip install -r requirements.txt

python train.py --test                      # correctness suite incl. HF parity (offline, seconds)
python train.py --bench 20                  # tokens/s and projected cost on this GPU

# quick functional run on any machine
python train.py --dataset shakespeare --tokenizer bytes --max_steps 200 --n_layer 4 --n_head 4 \
    --n_embd 128 --block_size 128 --eval_every 50 --eval_iters 10

# production: 64 sequences/step (8 x 8 accumulation by default; `--bench` finds what fits your GPU); resumable, stops cleanly at the time budget
# the run above took about 12 hours on an L4, so at 7 hours per launch run this twice
python train.py --dataset tinystories --max_steps 20000 --eval_every 500 --sample_every 1000 \
    --time_budget_hours 7 --checkpoint /vol/gpt2/ckpt.pt --log_csv /vol/gpt2/metrics.csv \
    --sample_dir /vol/gpt2/samples --data_root /vol/data
```

Stories at several temperatures from a trained checkpoint: `python train.py --generate --checkpoint ckpt.pt --temperatures 0.3,0.7,1.0`.

The first TinyStories run downloads the 2.2 GB training file and tokenizes it once (a few minutes, cached as `.bin`). Re-running the same command resumes from the checkpoint.

## Evaluation

`evals.py` evaluates either the untouched Hugging Face GPT-2 124M base model or a trained checkpoint on identical batches and prompts, writing a JSON report to `results/eval_<name>.json`:

- **LM val loss / perplexity**: evaluated via `train.evaluate` (fixed seed `12345`, default `batch_size=8`, `eval_iters=50`), directly comparable to the training CSV's `val_loss`.
- **Wikitext-103 val loss** (`--wikitext_txt`): checks general-English forgetting on `wikitext-103-raw-v1` validation articles (auto-prepared if the file does not exist yet).
- **Next-line exact match** (`--nextline_n`, runs when `--dataset python_code`): greedy completion (`max_new_tokens=48`, prompts end before `\n` so GPT-2 can merge `\n` with indentation) on 500 reproducible held-out Python prompts, scored both strict (indentation counts) and whitespace-normalized.

```bash
# quick smoke check against base GPT-2
python evals.py --dataset shakespeare

# full base numbers on python_code + wikitext
python evals.py --dataset python_code --wikitext_txt wikitext_val.txt

# evaluate a trained checkpoint on the exact same batches and prompts
python evals.py --checkpoint runs/py/ckpt.pt --dataset python_code --wikitext_txt wikitext_val.txt
```

## Modal runs

`modal_app.py` is a thin execution layer around `train.py` (pinned image, local source packaged
in, named Volume `gpt2-tinystories` mounted at `/vol`, `volume.commit()` every 5 minutes and when the
run ends, `volume.reload()` before reads; `TIKTOKEN_CACHE_DIR` points into `/vol/cache`).
Install the CLI (`pip install modal`) and authenticate (`modal token new`), then:

```bash
modal run modal_app.py::preflight                              # no GPU: imports, versions, volume check
# GPU is chosen by env var: MODAL_GPU=A100 modal run ... (default L4)
modal run modal_app.py::smoke                        # tiny train, then resume it from the Volume
modal run modal_app.py::bench    --steps 20           # measured tok/s and projected cost (writes bench.<utc>.json)
modal run modal_app.py::train    --dataset tinystories --max-steps 20000 --time-budget-hours 14
modal run --detach modal_app.py::train --dataset python_code --init-from gpt2 --run-name py-cpt-1b \
    --lr 1e-4 --min-lr 1e-5 --warmup 200 --max-steps 15259 --time-budget-hours 11   # Python CPT (bins on the Volume first, see REPORT.md)
modal run modal_app.py::generate --checkpoint /vol/runs/gpt2/ckpt.pt --sample-prompt "Once upon a time"
modal run modal_app.py::export   --run-name py-cpt-1b  # copy metrics, config, env, summary, samples and latest bench to ./results/
```

## Repository Structure

```text
gpt2-tinystories/
├── train.py              # CLI, training loop, checkpoint/resume, eval, --bench (writes bench.<utc>.json), --test
├── evals.py              # before/after evaluation: LM loss/perplexity, wikitext forgetting, next-line exact match
├── build_python_data.py  # streams codeparrot-clean into python_code-gpt2-{train,val}.bin (hash-based file split)
├── modal_app.py          # Modal execution layer: preflight / smoke / bench / build_data / train / generate / export
├── model.py              # GPT-2 decoder: causal attention, learned positions, weight-tied LM head, KV cache, HFGPT2 adapter
├── process.py            # tokenizer (GPT-2 BPE, or `--tokenizer bytes` for offline tests) + streaming dataset download/tokenization
├── sampler.py            # autoregressive generation (temperature / top-k / top-p / greedy, batched + KV cache)
├── utils.py              # seeding, perplexity, CSV logging, LR schedule, plotting, device_info(), summarize_metrics()
├── plot_results.py       # redraws loss figures from single or overlaid CSVs in results/
├── notebooks/            # Colab notebooks: gpt2_pretrain_L4.ipynb (ablations), gpt2_pretrain_eval_L4.ipynb (final eval)
├── results/              # TinyStories metrics/samples + Python CPT evals, run CSVs, summaries, configs, benches, samples
├── figures/              # loss.png + Python CPT loss curves (main run, ablation, mini ablation)
├── REPORT.md             # Python continued-pretraining write-up
├── docs/                 # architecture notes (architecture.md)
├── requirements.txt
└── .github/workflows/ci.yml
```

## References

```bibtex
@article{
    radford2019gpt2,
    title={Language Models are Unsupervised Multitask Learners},
    author={Alec Radford and Jeffrey Wu and Rewon Child and David Luan and Dario Amodei and Ilya Sutskever},
    journal={OpenAI Technical Report},
    year={2019},
    url={https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf}
}
```
