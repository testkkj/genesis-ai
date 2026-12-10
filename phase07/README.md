# Phase 07 - Single-head Attention

[한국어](README.ko.md) | [Project Genesis](../README.md)

Version: v0.0.8

## 1. Objective

Implement scaled dot-product attention, learned positional
embeddings and a residual connection from scratch.

The context length increases from two to four characters.
All parameters are newly initialized.

## 2. Architecture

Four characters -> Token and position embeddings ->
Query, Key and Value projections -> Attention ->
Residual addition -> Tanh MLP -> Softmax.

Only the final-position query is computed. This is a
next-character attention model, not a complete Transformer.

## 3. Parameter allocation

| Component | Shape | Parameters |
|---|---|---:|
| Token embeddings | 23 x 8 | 184 |
| Position embeddings | 4 x 8 | 32 |
| Query matrix | 8 x 8 | 64 |
| Key matrix | 8 x 8 | 64 |
| Value matrix | 8 x 8 | 64 |
| Hidden weights | 32 x 8 | 256 |
| Hidden bias | 32 | 32 |
| Output weights | 23 x 32 | 736 |
| Output bias | 23 | 23 |
| Total | | 1455 |

## 4. Attention equations

    x[i] = E[token[i]] + P[i]
    q = Wq * x[last]
    k[i] = Wk * x[i]
    v[i] = Wv * x[i]
    score[i] = dot(q, k[i]) / sqrt(8)
    a = softmax(score)
    r = x[last] + sum(a[i] * v[i])
    h = tanh(W * r + b)
    p = softmax(U * h + c)

Attention weights are context-dependent and sum to one.

## 5. Manual backpropagation

Gradients are propagated through the output layer,
Tanh, residual connection, attention values, attention
softmax, query and key projections, and embeddings.

The attention softmax derivative is:

    ds[i] = a[i] * (da[i] - sum(a[j] * da[j]))

Finite-difference checks cover every parameter group
and a repeated-token context.

## 6. Training configuration

- Python standard library only
- CPU execution
- Full-batch Adam
- Learning rate: 0.015
- Beta1: 0.9
- Beta2: 0.999
- Epsilon: 1e-8
- Epochs: 250
- Random seed: 42
- Character embedding dimension: 8
- Hidden dimension: 32

The Phase 06 corpus is reused: 12 training sentences
and 4 validation sentences. Previous weights are not reused.

## 7. Experimental results

| Metric | Result |
|---|---:|
| Parameters | 1455 |
| Context length | 4 |
| Attention heads | 1 |
| Training transitions | 270 |
| Training contexts | 121 |
| Validation contexts | 72 |
| Unseen validation contexts | 1 |
| Initial training loss | 3.15778319 |
| Final training loss | 0.23549086 |
| Initial validation loss | 3.15731617 |
| Final validation loss | 0.47254065 |
| Validation perplexity | 1.604064 |
| Best recorded epoch | 130 |
| Best recorded validation loss | 0.44680757 |
| Uniform attention validation loss | 3.12635189 |
| Maximum sampled gradient error | 1.575e-10 |
| Checkpoint bytes | 39444 |
| Recorded elapsed time | 11.449 s |

![Actual training and validation loss](loss.svg)

## 8. Previous model comparison

| Metric | Phase 06 | Phase 07 |
|---|---:|---:|
| Parameters | 1487 | 1455 |
| Context length | 2 | 4 |
| Training loss | 0.43885408 | 0.23549086 |
| Validation loss | 0.43400862 | 0.47254065 |
| Perplexity | 1.543432 | 1.604064 |

Training loss decreased, but final validation loss
increased by 8.88 percent.

The recorded curves suggest overfitting.
The final checkpoint is preserved without selecting
or reconstructing the best recorded epoch.

## 9. Attention inspection

| Context | Position 1 | Position 2 | Position 3 | Position 4 |
|---|---:|---:|---:|---:|
| the + space | 65.63% | 10.32% | 20.40% | 3.66% |
| cat + space | 19.53% | 17.67% | 59.56% | 3.23% |
| dog + space | 39.89% | 26.99% | 28.72% | 4.40% |
| fish | 99.95% | 0.00% | 0.05% | 0.00% |
| bird | 2.04% | 2.03% | 56.00% | 39.93% |

Rounded percentages may not sum to exactly 100.

## 10. Inference-only ablation

Replacing learned attention weights with uniform weights
raises validation loss from 0.47254065 to 3.12635189.

This demonstrates reliance on learned attention in
the current trained model. It is not a comparison
against an independently trained uniform-attention model.

## 11. Verification

- Numerical gradient checks: PASS
- Repeated-token gradient checks: PASS
- Query, Key and Value updates: PASS
- Positional embedding updates: PASS
- Dynamic attention: PASS
- Position sensitivity: PASS
- Checkpoint restoration: PASS
- Independent inference: PASS

## 12. Reproduction

From the repository root:

    cd phase07
    python3 genesis.py train
    python3 genesis.py generate "the "

The Phase 06 source supplies the dataset and baseline.
Training recreates the final checkpoint.

## 13. Limitations

- Only one attention head and one query position.
- No full Transformer block or layer normalization.
- Tiny dataset with heavily overlapping contexts.
- Validation loss is worse than Phase 06.
- Context length and optimizer settings differ.
- Attention weights do not establish semantic understanding.
- Uniform mode is intended for inference only; its
  backward path is not implemented or validated as
  a separate uniform-attention training algorithm.

## 14. Next phase

Implement a complete causal Transformer block,
including multi-head attention, normalization,
feed-forward layers and residual connections.

Introduce stronger evaluation and checkpoint selection.

## 15. License and transparency

AGPL-3.0-only.
AI-assisted development and documentation.
All reported experiment metrics come from the actual
local execution. Negative results are preserved.

[Source](genesis.py) |
[Checkpoint](genesis_model.json) |
[Training log](result.txt)
