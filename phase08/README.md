# Phase 08 - Decoder-only Transformer

[한국어](README.ko.md) | [Project Genesis](../README.md)

Version: v0.0.9

## 1. Objective

Implement a decoder-only Transformer from scratch.
No external ML libraries or pretrained weights.

## 2. Architecture

    Character IDs
        |
    Token + position embeddings
        |
    LayerNorm
        |
    Two-head causal self-attention
        |
    Output projection + residual
        |
    LayerNorm
        |
    FFN (16 -> 32 -> 16)
        |
    Residual addition
        |
    Final LayerNorm
        |
    Linear projection + Softmax

## 3. Parameter allocation

| Parameter group | Count |
|---|---:|
| Token embedding | 368 |
| Position embedding | 64 |
| Q, K, V, O projections | 1024 |
| FFN weights | 1024 |
| FFN biases | 48 |
| Output weights | 368 |
| Output bias | 23 |
| Three LayerNorm gain/bias pairs | 96 |
| Total | 3015 |


## 4. Attention and differentiation

Every position computes Query, Key and Value vectors.
Future keys are excluded before the attention softmax.

    score[i,j] = dot(q[i],k[j]) / sqrt(8)

Two attention heads are concatenated and projected.

Layer normalization uses trainable gain and bias.
The position-wise FFN uses Tanh.

All major operations have manually implemented gradients.
Numerical checks sample every parameter group.
Actual training applies loss at the last position of each window.

## 5. Training configuration

- Pure Python, CPU only
- Full-batch Adam
- Learning rate: 0.005
- Beta1: 0.9, Beta2: 0.999
- Adam epsilon: 1e-8
- LayerNorm epsilon: 1e-5
- Seed: 42
- Maximum epochs: 200
- Validation every 10 epochs
- Early stopping patience: 6 evaluations

## 6. Dataset and evaluation

Reuse the Phase 07 training and validation corpus.
Reserve four additional sentences for testing.
Test data is excluded from checkpoint selection.

## 7. Actual experimental results

| Metric | Result |
|---|---:|
| Parameters | 3015 |
| Context length | 4 |
| Attention heads | 2 |
| Embedding dimension | 16 |
| FFN dimension | 32 |
| Training sentences | 12 |
| Validation sentences | 4 |
| Test sentences | 4 |
| Training transitions | 270 |
| Selected epoch | 150 |
| Training loss | 0.25028874 |
| Validation loss | 0.39167592 |
| Validation perplexity | 1.479458 |
| Last epoch | 200 |
| Last validation loss | 0.40125052 |
| Test loss | 0.89629751 |
| Test perplexity | 2.450513 |
| Unseen test contexts | 10 |
| Unseen context loss | 1.61105517 |
| Maximum sampled gradient error | 3.614e-11 |
| Checkpoint bytes | 83235 |
| Recorded elapsed time | 36.768 s |

![Actual learning curve](loss.svg)

## 8. Comparison with Phase 07

| Model | Validation loss | Test loss |
|---|---:|---:|
| Phase 07 | 0.47254065 | 1.40857753 |
| Phase 08 | 0.39167592 | 0.89629751 |


Validation loss decreased by approximately 17.11%.
Test loss decreased by approximately 36.37%.

Architecture, parameter count and training settings differ.
This is not a controlled architecture ablation.

## 9. Technical verification

- Sampled numerical gradients: PASS
- Future token influence: 0
- Prefix consistency error: 0
- Multi-head causal attention: PASS
- All 18 parameter groups updated: PASS
- Checkpoint save and restoration: PASS
- Independent inference: PASS

Epoch 150 is selected using validation loss.
Early stopping was not triggered before epoch 200.
Saved checkpoint losses were independently recomputed.

## 10. Reproduction

From the repository root:

    cd phase08
    python3 genesis.py train
    python3 genesis.py generate "the "

Training recreates the selected checkpoint.

## 11. Limitations

Only one Transformer block and four characters of context.
The dataset is extremely small.
Test sentences share the training vocabulary and patterns.
Generated text remains repetitive and imperfect.
Broad language competence is not established.

## 12. Next objective

Scale toward 10 million parameters through efficient
tensor operations, batching, tokenization and larger data.

## 13. License and transparency

AGPL-3.0-only.
AI-assisted implementation and documentation.
Metrics originate from actual local execution.

[Source](genesis.py) |
[Checkpoint](genesis_model.json) |
[Training log](result.txt)
