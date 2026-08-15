# Transformer vs. Mamba: Building Both From Scratch

A single Jupyter notebook that implements a small Transformer and a small
Mamba (selective state-space model) language model from scratch in PyTorch,
trains both on the same character-level data, and runs a set of experiments
that probe *why* the two architectures behave differently — not just
*that* they do.

Everything is built from the ground up: no `mamba-ssm` package, no
`transformers` library. The point is to see every mechanism (selective scan,
KV cache, recurrent state) work end-to-end in readable code.

## Contents

- `transformer_vs_mamba_from_scratch.ipynb` — the notebook

## What's inside

1. **Setup and data** — tiny-Shakespeare, character-level tokenizer
2. **Why plain (non-selective) SSMs fall short** — a toy fixed-dynamics SSM
   to make the problem concrete
3. **The selective SSM (S6)** — Mamba's core mechanism, $\Delta$, $B$, $C$ as
   functions of the input
4. **Three selective-scan implementations** — naive loop, vectorized loop,
   and a Hillis–Steele parallel (associative) scan, cross-checked for
   numerical agreement and benchmarked
5. **`MambaBlock` / `MiniMamba`** — full model, with both a parallel-scan
   forward pass (training) and an O(1)-per-token recurrent `.step()` path
   (generation), verified to produce identical outputs
6. **`MiniTransformer`** — pre-norm causal decoder with KV-cache generation,
   verified against a full forward pass
7. **Training both on tiny-Shakespeare** under roughly matched parameter
   budgets
8. **Benchmark** — parameter count, inference state/cache size, and
   per-token generation latency as context length grows
9. **Recall experiment** — hide a secret near the start of a sequence, ask
   for it back at the end, and measure how retrieval accuracy holds up as
   the gap grows and as optimization budget increases
10. **What comes after Mamba** — brief note on Mamba-2 / structured
    state-space duality and hybrid architectures
11. **Conclusions**, including an explicit "what this notebook does **not**
    prove" section

## Requirements

- Python 3.9+
- `torch`, `matplotlib`, `pandas` (the first cell will `pip install torch`
  if it isn't already present)
- Internet access — the data cell fetches tiny-Shakespeare from
  `raw.githubusercontent.com/karpathy/char-rnn`

No GPU is required or used. Models are intentionally tiny (tens of
thousands of parameters) so the whole notebook runs in a few minutes on
CPU.

## Running it

```bash
pip install torch matplotlib pandas jupyter
jupyter notebook transformer_vs_mamba_from_scratch.ipynb
```

Run all cells top to bottom. Two experiment sections are gated behind
flags near the top of their cells:

- `RUN_EXTENDED_RECALL` — sweeps recall accuracy at 300 / 1,000 / 3,000
  training steps per sequence length (slower; set `False` for a single
  fixed-budget pass)
- `RUN_RECALL_DIAGNOSTICS` — a finer-grained ablation over secret length
  and gap size, comparing the naive and parallel scans (opt-in, trains
  several additional tiny models)

## On the numbers

All timing results are **educational CPU/PyTorch measurements from
unoptimized implementations** — not production Mamba/Transformer
benchmarks. Where it matters, the notebook calls out how results would
change at real scale on a GPU with fused kernels.

## License

No license is currently specified. Add a `LICENSE` file if you intend
this to be reused.
