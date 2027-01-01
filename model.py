"""Decoder-only transformer (GPT-2 style). Size is set entirely by GPTConfig.

Follows Radford et al. (2019): pre-LayerNorm blocks, an extra LayerNorm after the
last block, learned absolute positions, weight-tied embedding / output matrix,
tanh-approximate GELU and residual projections scaled by 1/sqrt(2 * n_layer).
The defaults are the 124M model (12 layers, 12 heads, 768 dims, 1024 context).
"""
import inspect
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50257
    block_size: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.dropout = cfg.dropout
        self.flash = hasattr(F, "scaled_dot_product_attention")
        if not self.flash:
            mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
            self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size))

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        if self.flash:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0, is_causal=True,
            )
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
            att = self.attn_dropout(F.softmax(att, dim=-1))
            y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))

    def forward_cached(self, x, past, mask):
        """Inference with a KV cache. ``past``: this layer's (k, v) from earlier steps or None; ``mask``:
        (B, 1, Tq, Tk) bool, True where a query may attend. Returns the output and the (k, v) to keep."""
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        if self.flash:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            y = F.softmax(att.masked_fill(~mask, float("-inf")), dim=-1) @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y), (k, v)


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x), approximate="tanh")))  # GPT-2 "gelu_new"


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

    def forward_cached(self, x, past, mask):
        a, kv = self.attn.forward_cached(self.ln_1(x), past, mask)
        x = x + a
        x = x + self.mlp(self.ln_2(x))
        return x, kv


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),
            wpe=nn.Embedding(cfg.block_size, cfg.n_embd),
            drop=nn.Dropout(cfg.dropout),
            h=nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
            ln_f=nn.LayerNorm(cfg.n_embd, bias=cfg.bias),
        ))
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight tying

        self.apply(self._init_weights)
        # GPT-2 scaled init for residual projections
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.01 if module is self.transformer.wpe else 0.02)

    def get_num_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wpe.weight.numel()
        return n

    def forward(self, idx, targets=None, full_logits=False):
        """Returns (logits, loss). Without targets only the last position's logits are computed
        (cheap for generation), unless ``full_logits=True`` asks for every position."""
        B, T = idx.size()
        assert T <= self.cfg.block_size, f"sequence length {T} > block_size {self.cfg.block_size}"
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
        else:
            logits = self.lm_head(x if full_logits else x[:, [-1], :])  # last position only, unless asked
            loss = None
        return logits, loss

    @torch.no_grad()
    def forward_cached(self, idx, pos, valid, past=None):
        """One inference step with a KV cache (eval only, no dropout).

        idx:   (B, Tq) new tokens (the whole prompt at prefill, one token per row at decode)
        pos:   (B, Tq) their positions, counted over real tokens only, so left padding does not shift them
        valid: (B, Tk) bool for every key, cached plus new; False marks left padding
        past:  per-layer list of (k, v) from the previous step, or None at prefill
        Returns (last-position logits (B, vocab), new per-layer cache).
        """
        Tq, Tk = idx.size(1), valid.size(1)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        qi = torch.arange(Tk - Tq, Tk, device=idx.device)[:, None]  # key index of each query
        kj = torch.arange(Tk, device=idx.device)[None, :]
        # causal and not padding; a query always sees itself, so padded query rows stay finite (their output is unused)
        mask = ((kj <= qi)[None, None] & valid[:, None, None, :]) | (kj == qi)[None, None]
        present = []
        for i, block in enumerate(self.transformer.h):
            x, kv = block.forward_cached(x, None if past is None else past[i], mask)
            present.append(kv)
        return self.lm_head(self.transformer.ln_f(x[:, -1, :])), present

    def configure_optimizers(self, weight_decay, lr, betas, device):
        params = {n: p for n, p in self.named_parameters() if p.requires_grad}
        decay = [p for p in params.values() if p.dim() >= 2]
        no_decay = [p for p in params.values() if p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        fused_ok = "fused" in inspect.signature(torch.optim.AdamW).parameters
        extra = {"fused": True} if (fused_ok and torch.device(device).type == "cuda") else {}
        return torch.optim.AdamW(groups, lr=lr, betas=betas, **extra)


def load_hf_gpt2(model, name="gpt2"):
    """Copy Hugging Face GPT-2 weights (a hub name such as "gpt2", or a local folder) into ``model``.

    The mirror image of the ``hf_parity`` check in train.py: HF stores attention and MLP weights in
    Conv1D layers as (in, out), ours are nn.Linear as (out, in), hence the ``.t()``. The tied output
    head shares ``wte``, and HF's ``attn.bias`` causal-mask buffers are not parameters, so both are skipped.
    """
    from transformers import GPT2LMHeadModel

    hf = GPT2LMHeadModel.from_pretrained(name)
    hc, cfg = hf.config, model.cfg
    want = (hc.vocab_size, hc.n_positions, hc.n_layer, hc.n_head, hc.n_embd)
    have = (cfg.vocab_size, cfg.block_size, cfg.n_layer, cfg.n_head, cfg.n_embd)
    if want != have or not cfg.bias:
        raise ValueError(f"--init_from {name!r} needs (vocab, block, layers, heads, dims)={want} with biases, "
                         f"but this model is {have} (bias={cfg.bias})")
    sd, t = hf.state_dict(), model.transformer
    with torch.no_grad():
        t.wte.weight.copy_(sd["transformer.wte.weight"])
        t.wpe.weight.copy_(sd["transformer.wpe.weight"])
        t.ln_f.weight.copy_(sd["transformer.ln_f.weight"])
        t.ln_f.bias.copy_(sd["transformer.ln_f.bias"])
        for i, b in enumerate(t.h):
            pre = f"transformer.h.{i}."
            for lname, mod in (("ln_1", b.ln_1), ("ln_2", b.ln_2)):
                mod.weight.copy_(sd[pre + lname + ".weight"])
                mod.bias.copy_(sd[pre + lname + ".bias"])
            for lname, mod in (("attn.c_attn", b.attn.c_attn), ("attn.c_proj", b.attn.c_proj),
                               ("mlp.c_fc", b.mlp.c_fc), ("mlp.c_proj", b.mlp.c_proj)):
                mod.weight.copy_(sd[pre + lname + ".weight"].t())
                mod.bias.copy_(sd[pre + lname + ".bias"])
    return model


class HFGPT2(nn.Module):
    """A Hugging Face GPT2LMHeadModel that answers like GPT: ``forward(idx, targets, full_logits)`` returns
    ``(logits, loss)`` and ``.cfg`` carries the sizes. So ``train.evaluate()`` and ``sampler.sample_tokens()``
    score the untouched base model on exactly the batches and prompts used for the trained one."""

    def __init__(self, name="gpt2"):
        super().__init__()
        from transformers import GPT2LMHeadModel

        self.hf = GPT2LMHeadModel.from_pretrained(name)
        c = self.hf.config
        self.cfg = GPTConfig(vocab_size=c.vocab_size, block_size=c.n_positions, n_layer=c.n_layer,
                             n_head=c.n_head, n_embd=c.n_embd, dropout=0.0, bias=True)

    def forward(self, idx, targets=None, full_logits=False):
        logits = self.hf(idx).logits
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
            return logits, loss
        return (logits if full_logits else logits[:, [-1], :]), None

    @torch.no_grad()
    def forward_cached(self, idx, pos, valid, past=None):
        """Same contract as GPT.forward_cached, using Hugging Face's own cache (kept opaque)."""
        # transformers renamed past_key_values to cache (5.x); use whichever this version has
        key = "cache" if "cache" in inspect.signature(self.hf.forward).parameters else "past_key_values"
        out = self.hf(input_ids=idx, position_ids=pos, attention_mask=valid.long(), use_cache=True, **{key: past})
        return out.logits[:, -1, :], out[key]
