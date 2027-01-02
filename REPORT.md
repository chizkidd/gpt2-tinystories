# Continued pretraining of GPT-2 124M on Python

**Question.** How much does a small, cheap continued-pretraining run on one domain change a pretrained model, and what does it cost in general ability?

**Answer.** About 1B tokens of Python (9.35 GPU hours on one L4, about \$7.67) cut held-out Python loss from 2.035 to 0.952 nats and raised next-line exact match from 1.4% to 17.2%. The cost is general English: wikitext loss rose from 3.481 to 4.104 nats (perplexity 32.5 to 60.6).

| Metric | Base GPT-2 | After 1B tokens | Change |
|---|---:|---:|---|
| Python held-out loss (nats) | 2.035 | **0.952** | -1.08 (perplexity x0.34) |
| Python perplexity | 7.65 | **2.59** | |
| Next-line exact match, strict | 1.4% (7/500) | **17.2%** (86/500) | about 12x |
| Next-line exact match, normalized | 1.6% (8/500) | **17.4%** (87/500) | |
| Wikitext-103 loss (nats) | 3.481 | 4.104 | +0.62 (perplexity x1.86) |

![Training curve of the 1B-token run](figures/python_cpt_loss_main.png)

## Setup

- **Model.** GPT-2 small (124M), initialized from the OpenAI weights (`--init_from gpt2`); same architecture and tokenizer as the rest of this repo. Load parity with Hugging Face is checked by `python train.py --test` (`hf_load_parity`).
- **Data.** `codeparrot/codeparrot-clean`, tokenized with GPT-2 BPE by `build_python_data.py`: 1.6B train tokens and 5M validation tokens. The train/val split is by file (hash of the file's content), so no file appears on both sides; files over 100 KB or containing `<|endoftext|>` are skipped.
- **Training.** 15,259 steps x 65,536 tokens (8 sequences x 8 accumulation x 1024) = 1.0B tokens, AdamW, 200-step warmup, cosine decay from 1e-4 to 1e-5, bf16, one Modal L4. Random windows are drawn with replacement, so 1B draws from a 1.6B-token file see about 0.74B distinct tokens.
- **Evaluation** (`evals.py`, identical batches and prompts for every model, seed 12345):
  - Python held-out loss: 50 batches of 8 x 1024 tokens from the validation file.
  - Wikitext-103 loss: general-English forgetting, on held-out `wikitext-103-raw-v1` validation articles.
  - Next-line exact match: 500 held-out Python prompts, greedy completion of the next line, scored strict (indentation counts) and whitespace-normalized. Prompts stop before the newline, so GPT-2's BPE can merge the newline with the next line's indentation.

All losses are mean cross-entropy per token in nats; perplexity = e^loss, and a loss difference d is a perplexity ratio e^d.

## Learning-rate ablation (100M tokens each)

Two 1,526-step runs (100M tokens, full cosine schedule each) chose the LR for the main run.

| Model | Python loss | Python ppl | Wikitext loss | Wikitext ppl |
|---|---:|---:|---:|---:|
| Base GPT-2 | 2.035 | 7.65 | 3.481 | 32.5 |
| LR 1e-4 | 1.122 | 3.07 | 3.653 | 38.6 |
| LR 3e-4 | **1.055** | **2.87** | 3.847 | 46.9 |

![LR ablation](figures/python_cpt_ablation.png)

- 3e-4 buys 0.067 nats of Python loss for 0.194 nats more wikitext forgetting, roughly 3 nats forgotten per nat gained.
- The pre-registered rule (take the lower Python loss unless its wikitext loss is more than 0.2 nats worse) picks 3e-4 by a margin of 0.006.
- **Decision: 1e-4.** This checkpoint is the base for post-training with English instructions, so general-text ability was worth more than the last 0.07 nats of Python. The expectation that 1e-4 would close the Python gap with more tokens held: the 1B run ends at 0.952, below the 3e-4 ablation.
- No sign of leakage: at the end of both ablations val loss sits just above train loss (3e-4: 1.056 vs 1.050; 1e-4: 1.123 vs 1.115).

A 10M-token mini ablation on dev data (`figures/python_cpt_ablation_mini.png`) checked the pipeline first.

## Main run: 1B tokens

Validation loss during training (training-time eval, from `results/python_cpt_metrics_py-cpt-1b.csv`):

| Step | Tokens | Val loss |
|---:|---:|---:|
| 500 | 33M | 1.170 |
| 3,000 | 197M | 1.036 |
| 5,000 | 328M | 0.999 |
| 7,500 | 492M | 0.971 |
| 10,000 | 655M | 0.954 |
| 12,500 | 819M | 0.943 |
| 15,000 | 983M | 0.939 |

Gains slow sharply after about 500M tokens: the second half of the run bought about 0.03 nats. Train and val loss track each other to the end (mean train loss over the last 10 logged steps 0.942, last val 0.939), so the model is not overfitting the 1.6B-token file. The final eval on `evals.py`'s fixed batches gives 0.952; the 0.01 gap to the training-time number comes from a different batch sample of the same validation file.

## Forgetting

| Tokens of Python | LR | Wikitext loss | vs base |
|---:|---|---:|---:|
| 0 | | 3.481 | |
| 100M | 1e-4 | 3.653 | +0.17 |
| 100M | 3e-4 | 3.847 | +0.37 |
| 1B | 1e-4 | 4.104 | +0.62 |

Forgetting grows steadily with tokens. A lower LR slows it but does not stop it, because the training data is 100% code. This is the main caveat for post-training, where instructions are English.

## Samples

Unedited output of the final checkpoint, prompt `def fibonacci(n):`, temperature 0.7 (`results/python_cpt_samples_py-cpt-1b.txt` has 3 samples each at 0.3, 0.7 and 1.0):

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

    See Also
    --------
    fibonacci: fibonacci_divide
    fibonacci_subrecarray: fibonacci_divide
```

The model has learned the shape of real Python libraries (numpy-style docstrings, sections, plausible cross-references and imports), but not to stop or to implement the function: content loops and drifts. That is expected of a 124M base model and is what post-training is for.

## Compute and cost

| | Value |
|---|---|
| GPU | NVIDIA L4 (22 GiB), Modal; Colab L4 for development |
| Throughput | 29.7k tok/s median during training; bench 30.3k tok/s (Modal), 31.0k tok/s (Colab), 9.3 GiB peak |
| Main run | 999.5M tokens, about 9.35 GPU hours, one launch |
| Cost | about \$7.67 estimated at \$0.82/h (the all-in rate of the earlier TinyStories run); Modal's billing page has the exact charge |
| Software | torch 2.6.0+cu124, transformers 5.27.1, tiktoken 0.14.0, Python 3.12 (`results/python_cpt_env_py-cpt-1b.json`) |

Development (tests, smoke run, dev-data base eval, mini and full ablations, all evals) ran on a Colab L4.

## Reproduce

Notebooks: [`notebooks/gpt2_pretrain_L4.ipynb`](notebooks/gpt2_pretrain_L4.ipynb) (setup, base eval, ablations, LR decision) and [`notebooks/gpt2_pretrain_eval_L4.ipynb`](notebooks/gpt2_pretrain_eval_L4.ipynb) (final eval, table, publishing).

```bash
# data: 1.6B train / 5M val tokens (built on Colab here; see note below)
python build_python_data.py --data_root data --train_tokens 1.6e9

# base model numbers
python evals.py --dataset python_code --data_root data --wikitext_txt wikitext_val.txt

# main run on Modal (data uploaded to the Volume's /data first)
modal run --detach modal_app.py::train --dataset python_code --init-from gpt2 --run-name py-cpt-1b \
    --lr 1e-4 --min-lr 1e-5 --warmup 200 --max-steps 15259 --time-budget-hours 11 \
    --sample-prompt "import numpy as np"
modal run modal_app.py::generate --checkpoint /vol/runs/py-cpt-1b/ckpt.pt --sample-prompt "def fibonacci(n):"
modal run modal_app.py::export --run-name py-cpt-1b          # records into results/

# final numbers (same batches and prompts as the base)
python evals.py --checkpoint py-cpt-1b.pt --dataset python_code --data_root data --wikitext_txt wikitext_val.txt
```

Note: `modal run modal_app.py::build_data` failed on Modal with `datasets` 5.2.0 / `pyarrow` 27 (a JSON reader limit on one large codeparrot file), so the bins built on Colab were uploaded with `modal volume put`.

## Files

| File | Contents |
|---|---|
| `results/python_cpt_eval_{base,abl_lr0.0003,abl_lr0.0001,py-cpt-1b}.json` | `evals.py` reports (metrics, git SHA, GPU, checkpoint training settings) |
| `results/python_cpt_metrics_<run>.csv` | training logs (step, losses, LR, tokens, tok/s) for every run |
| `results/python_cpt_summary_<run>.json` | headline numbers per run (final/best val, tokens, tok/s, GPU hours) |
| `results/python_cpt_{config,env}_py-cpt-1b.json` | exact arguments, git SHA, library versions and hardware of the main run |
| `results/python_cpt_bench_{modal,colab}_NVIDIA-L4.json` | throughput benchmarks |
| `results/python_cpt_samples_py-cpt-1b.txt` | generated code at three temperatures |
| `figures/python_cpt_*.png` | loss curves (main run, ablation, mini ablation) |

## Next

SFT on code instructions from this checkpoint, evaluated with MBPP/HumanEval pass@k; then rejection sampling or DPO with unit tests as the reward. A replay run (5 to 10% general text mixed into the Python data) would measure how much of the forgetting can be avoided and at what cost in Python loss.
