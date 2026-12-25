"""Autoregressive text generation: temperature / top-k / top-p (nucleus) / greedy."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def sample_tokens(model, idx, max_new_tokens, temperature=1.0, top_k=None,
                  top_p=None, generator=None):
    """Continue the (B, T) token tensor `idx` by `max_new_tokens` steps.

    ``top_k <= 0`` disables top-k filtering (never passed to ``torch.topk``). The model's
    prior training mode is restored afterwards, even if generation raises, so sampling
    between training steps cannot silently disable dropout.
    """
    block_size = model.cfg.block_size
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= block_size else idx[:, -block_size:]
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :]

            if temperature == 0.0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
                idx = torch.cat((idx, next_id), dim=1)
                continue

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
            idx = torch.cat((idx, next_id), dim=1)
    finally:
        model.train(was_training)
    return idx


def make_generator(seed, device):
    """A seeded RNG that lives on ``device``: torch.multinomial needs it on the same device as the probabilities."""
    return torch.Generator(device=torch.device(device)).manual_seed(seed)


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=200, temperature=0.8,
             top_k=200, top_p=None, device="cpu", seed=None):
    """Encode `prompt`, generate a continuation, and decode back to text."""
    gen = make_generator(seed, device) if seed is not None else None
    ids = tokenizer.encode(prompt) if prompt else [tokenizer.eot]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = sample_tokens(model, idx, max_new_tokens, temperature, top_k, top_p, gen)
    return tokenizer.decode(out[0].tolist())
