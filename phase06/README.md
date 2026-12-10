# Phase 06 - Trainable Character Embeddings

[한국어](README.ko.md) | [Project Genesis](../README.md)

Version: v0.0.7

## 1. Objective

Replace context-specific weight tables with trainable
character embeddings and a shared neural network.
All weights are initialized from scratch.

## 2. Architecture

Two characters -> Embeddings -> Concatenation ->
Tanh hidden layer -> Output logits -> Softmax.

| Component | Shape | Parameters |
|---|---|---:|
| Embedding | 23 x 8 | 184 |
| Hidden weights | 32 x 16 | 512 |
| Hidden bias | 32 | 32 |
| Output weights | 23 x 32 | 736 |
| Output bias | 23 | 23 |
| Total | | 1487 |

## 3. Forward propagation

- x = concat(E[a], E[b])
- h = tanh(Wx + b)
- z = Uh + c
- p = softmax(z)

## 4. Backpropagation

Cross-entropy gradients are calculated manually.
Identical contexts are aggregated by occurrence count.

The output gradient is:

    dz[t] = (n * p[t] - count[t]) / N

Gradients propagate through the output layer, hidden layer
and shared embeddings. Repeated character gradients accumulate
in the same embedding row.

## 5. Optimization

Adam implemented directly in Python.

- Learning rate: 0.02
- Beta1: 0.9
- Beta2: 0.999
- Epsilon: 1e-8
- Epochs: 200
- Seed: 42
- Full-batch training
- CPU only
- No external libraries

## 6. Dataset

Same corpus as Phase 05.
12 training sentences and 4 validation sentences.
Vocabulary: 23 characters. Context length: 2.

## 7. Actual results

| Metric | Result |
|---|---:|
| Parameters | 1,487 |
| Trainable parameters | 1,487 |
| Training transitions | 270 |
| Training contexts | 75 |
| Initial training loss | 3.13649641 |
| Final training loss | 0.43885408 |
| Initial validation loss | 3.13428092 |
| Final validation loss | 0.43400862 |
| Validation perplexity | 1.543432 |
| Embedding L2 change | 8.70415952 |
| Maximum sampled gradient error | 8.856e-11 |
| Checkpoint bytes | 40,201 |
| Recorded elapsed time | 4.586 seconds |


![Actual learning curve](loss.svg)

## 8. Previous model comparison

| Metric | Phase 05 | Phase 06 |
|---|---:|---:|
| Parameters | 2254 | 1487 |
| Trainable parameters | 1725 | 1487 |
| Validation loss | 0.62548597 | 0.43400862 |
| Perplexity | 1.869154 | 1.543432 |

Parameter reduction: 34.03%.
Validation loss reduction: 30.61%.

## 9. Verification

- Numerical gradient check: PASS
- Shared embedding gradient check: PASS
- Embedding updates: PASS
- Context distinction: PASS
- Unseen context probability calculation: PASS
- Bigram backoff: NOT USED
- Checkpoint restoration: PASS
- Independent inference: PASS

## 10. Reproduction

Run from the repository root:

    cd phase06
    python3 genesis.py train
    python3 genesis.py generate "the "

Phase 05 weights are used only for baseline comparison.

## 11. Limitations

All validation contexts occur in the training corpus.
Unseen-context testing checks valid probability computation,
not prediction accuracy.

The optimization and smoothing schemes differ from Phase 05.
This is not a controlled architecture ablation.
Generated text remains repetitive and grammatically imperfect.
Semantic understanding is not established.

## 12. Next phase

Attention and context-dependent token interactions.

## 13. License and transparency

AGPL-3.0-only.
AI-assisted development and documentation.
Metrics originate from the actual local execution.

[Source](genesis.py) |
[Checkpoint](genesis_model.json) |
[Training log](result.txt)
