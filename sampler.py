"""Autoregressive text generation: temperature / top-k / top-p (nucleus) / greedy."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def sample_tokens(model, idx, max_new_tokens, temperature=1.0, top_k=None,
                  top_p=None, generator=None, stop_token=None):
    """Continue the (B, T) token tensor `idx` by `max_new_tokens` steps.

    ``top_k <= 0`` disables top-k filtering (never passed to ``torch.topk``). The model's
    prior training mode is restored afterwards, even if generation raises, so sampling
    between training steps cannot silently disable dropout.

    ``stop_token`` (e.g. the end-of-text id): a row that emits it is finished and is padded with
    it from then on; generation ends early once every row is finished.
    No KV cache: every step re-runs the model on the whole (cropped) context.
    """
    block_size = model.cfg.block_size
    was_training = model.training
    done = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device) if stop_token is not None else None
    model.eval()
    try:
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= block_size else idx[:, -block_size:]
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :]

            if temperature == 0.0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    k = min(top_k, logits.size(-1))
                    kth = torch.topk(logits, k)[0][:, [-1]]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                    probs = F.softmax(sorted_logits, dim=-1)
                    cum = torch.cumsum(probs, dim=-1)
                    remove = cum - probs > top_p
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1, generator=generator)

            if done is not None:
                next_id = next_id.masked_fill(done.unsqueeze(1), stop_token)  # finished rows stay finished
                done |= next_id.squeeze(1) == stop_token
            idx = torch.cat((idx, next_id), dim=1)
            if done is not None and bool(done.all()):
                break
    finally:
        model.train(was_training)
    return idx


def make_generator(seed, device):
    """A seeded RNG that lives on ``device``: torch.multinomial needs it on the same device as the probabilities."""
    return torch.Generator(device=torch.device(device)).manual_seed(seed)


def truncate_at(text, stops, start=0):
    """Cut ``text`` at the first occurrence of any string in ``stops`` found at or after ``start``."""
    cut = len(text)
    for s in stops or ():
        i = text.find(s, start)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=200, temperature=0.8,
             top_k=200, top_p=None, device="cpu", seed=None, stop=None, stop_token=None):
    """Encode `prompt`, generate a continuation, and decode back to text (prompt included).

    ``stop``: strings (e.g. ["\\n"] for next-line completion, ["\\ndef ", "\\nclass "] for a function
    body); the continuation is cut at the first one. ``stop_token`` ends generation early (see sample_tokens).
    """
    gen = make_generator(seed, device) if seed is not None else None
    ids = tokenizer.encode(prompt) if prompt else [tokenizer.eot]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = sample_tokens(model, idx, max_new_tokens, temperature, top_k, top_p, gen, stop_token)
    text = tokenizer.decode(out[0].tolist())
    if stop:
        head = tokenizer.decode(ids)
        text = truncate_at(text, stop, len(head) if text.startswith(head) else 0)
    return text
