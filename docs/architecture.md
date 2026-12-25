# Architecture: GPT-2 124M (`model.py`)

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

Residual projections are initialised with std `0.02 / sqrt(2 * 12)`.
