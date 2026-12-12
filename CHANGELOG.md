# Changelog

## Unreleased

- Add repository-based development continuity.
- Add development instructions for AI coding agents.
- Record the verified state and pending research roadmap.
- Preserve the executable Phase 09-A environment probe.
- Require ongoing handoff updates.
- No model architecture or checkpoint changes.

## v0.0.9 - 2026-12-11

- Implement decoder-only Transformer.
- Add two-head causal self-attention.
- Add LayerNorm, FFN and residual connections.
- Verify manual gradients and causal consistency.
- Add validation-based checkpoint selection.
- Add held-out test evaluation.
- Preserve bilingual documentation and learning curves.

## v0.0.8 - 2026-12-11

- Implement single-head scaled dot-product attention.
- Add trainable position embeddings and residual addition.
- Extend context from two to four characters.
- Verify manual attention gradients.
- Reduce parameter count from 1487 to 1455.
- Record validation loss regression and overfitting signs.
- Add inference-only uniform attention ablation.
- Preserve the final checkpoint and actual learning curves.

## v0.0.7

- Add trainable character embeddings and shared MLP.
- Implement manual backpropagation and Adam.
- Reduce parameters from 2254 to 1487.
- Reduce validation loss from 0.62548597 to 0.43400862.
- Verify gradients and checkpoint restoration.
- Add bilingual documentation and learning curves.

## v0.0.6 - 2026-12-10

### Phase 05: Sparse Trigram Language Model

- Extended context length from one to two characters.
- Implemented sparse context-specific logits.
- Preserved 529 frozen bigram parameters.
- Added 1725 trainable context parameters.
- Reached 2254 total stored parameters.
- Implemented bigram prior smoothing.
- Implemented unseen-context backoff.
- Reduced validation loss by 50.20 percent.
- Achieved validation perplexity of 1.869154.
- Verified context distinction and checkpoint restoration.

## v0.0.5 - 2026-12-10

### Phase 04: First Character Language Model

- Implemented character-level tokenization.
- Implemented a 529-parameter neural bigram model.
- Implemented numerically stable softmax.
- Implemented categorical cross-entropy.
- Implemented transition-count-based gradient calculation.
- Introduced training and validation loss evaluation.
- Achieved validation perplexity of 3.511723.
- Implemented autoregressive text generation.
- Added independent checkpoint-based inference.

## v0.0.4 - 2026-12-10

### Phase 03: Custom Automatic Differentiation

- Implemented a scalar differentiation engine.
- Implemented computational graph tracking.
- Implemented reverse-mode gradient propagation.
- Verified gradient accumulation.
- Compared gradients with numerical differentiation.
- Implemented reusable neural network components.
- Added JSON model serialization and reload verification.
- Preserved nine trainable parameters.

## v0.0.3 - 2026-12-10

### Phase 02: Multilayer Neural Network

- Implemented a 2-2-1 neural network.
- Increased trainable parameters to nine.
- Implemented forward propagation.
- Implemented manual backpropagation.
- Demonstrated successful XOR classification.
- Documented nonlinear feature transformations.

## v0.0.2 - 2026-12-10

### Phase 01: Binary Classification

- Implemented sigmoid activation.
- Extended the model to three trainable parameters.
- Implemented binary cross-entropy.
- Evaluated AND, OR, and XOR classification.
- Documented the linear separability limitation.
- Preserved successful and failed experiment results.

## v0.0.1 - 2026-12-10

### Phase 00: First Trainable Neuron

- Implemented a two-parameter linear model.
- Implemented mean squared error.
- Implemented gradient descent manually.
- Verified predictions on unseen numerical inputs.
- Used no external libraries or pretrained weights.
