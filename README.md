# Project Genesis

## Resume Development

This repository is the authoritative project record.

- [Development instructions](AGENTS.md)
- [Current development handoff](HANDOFF.md)
- [Development history](CHANGELOG.md)

New developers and AI coding assistants should read the
instructions and handoff before implementing changes.

The handoff records the current verified state, pending
tasks, research decisions, limitations and next commands.

It must be kept current so development can continue
without previous conversations or proprietary AI memory.

## Latest Development - v0.0.9

[Phase 08: Decoder-only Transformer](phase08/README.md)

- Parameters: 3,015
- Validation loss: 0.39167592
- Held-out test loss: 0.89629751
- Manual gradients and causal tests passed.
- Next objective: 10M parameters.

The current model has one Transformer block and a
four-character context window. Its experiments use
small datasets and do not establish general language
understanding capabilities.

[Learning curve](phase08/loss.svg)

## Phase 07 - v0.0.8

[Phase 07: Single-head Attention](phase07/README.md)

- Parameters: 1,455
- Context length: 4
- Validation loss: 0.47254065
- Validation perplexity: 1.604064
- Attention implementation and gradient tests passed.
- Validation loss increased by 8.88% from Phase 06.
- Negative experimental results are preserved.
- Next phase: Transformer

[Training log](phase07/result.txt) |
[Learning curve](phase07/loss.svg)

## Phase 06 - v0.0.7

[Phase 06: Trainable Character Embeddings](phase06/README.md)

- Architecture: Embedding MLP
- Parameters: 1,487
- Validation loss: 0.43400862
- Validation perplexity: 1.543432
- Next phase: Attention

[Training log](phase06/result.txt) |
[Learning curve](phase06/loss.svg)

**Building Artificial Intelligence from Absolute Scratch**

[한국어 문서](README.ko.md)

## About

Project Genesis is an independent educational
AI research project that starts with a single
trainable neuron and gradually progresses toward
a complete language model.

The first model contains only two trainable
parameters: one weight and one bias.

No external pretrained model weights are used.

## Motivation

Artificial intelligence should remain accessible
to individuals regardless of their financial
resources or access to commercial AI services.

This project explores how individuals can understand,
implement, train, and eventually improve their own
AI models using consumer hardware.

## Development Principles

- Start from fundamental mathematical operations.
- Do not use pretrained model weights.
- Implement learning algorithms directly.
- Preserve previous development stages.
- Document both successful and failed experiments.
- Evaluate models using reproducible tests.
- Introduce external dependencies only when necessary.

## Development Roadmap

| Phase | Architecture | Total parameters | Trainable parameters |
|---|---|---:|---:|
| [00](phase00/) | Linear neuron | 2 | 2 |
| [01](phase01/) | Binary classifier | 3 | 3 |
| [02](phase02/) | Multilayer neural network | 9 | 9 |
| [03](phase03/) | Custom automatic differentiation | 9 | 9 |
| [04](phase04/) | Character bigram | 529 | 529 |
| [05](phase05/) | Sparse trigram | 2,254 | 1,725 |
| [06](phase06/) | Trainable character embeddings | 1,487 | 1,487 |
| [07](phase07/) | Single-head attention | 1,455 | 1,455 |
| [08](phase08/) | Decoder-only Transformer | 3,015 | 3,015 |

Phase 05 includes 529 frozen parameters from Phase 04.

**Next milestone:** An independent language model
with 10 million parameters.

The next development objectives include efficient tensor
operations, batch training, tokenization, and larger datasets.

Development stages are documented and committed
individually.

## Long-Term Research Goals

- Independent language model development
- Resource-efficient AI architectures
- Offline inference
- Collaborative learning
- Decentralized model training

These are research objectives, not existing capabilities.

## Development Environment

- Windows 11 / WSL2 Ubuntu
- Python 3.14.4
- AMD Radeon RX 9060 XT 16GB

The initial experiments use only the CPU and
Python standard library.

## Reproducibility

Every development stage includes source code,
technical documentation, and experimental results.

## License

Project Genesis is licensed under the
[GNU Affero General Public License v3.0](LICENSE)
(AGPL-3.0-only).

Copyright (c) 2026 testkkj.

This license applies to the original project materials,
including earlier development stages, to the extent
that the contributors hold the applicable rights.

## Open Development Philosophy

- Everyone should be able to access artificial intelligence.
- Everyone should be able to study, use, and improve it.
- Commercial use is permitted under the license.
- Modified covered software must comply with AGPL
  source-code obligations when distributed or offered
  for remote interaction under Section 13.
- Model weights and training methods are openly shared.
- The project seeks to reduce technological dependence
  on any single individual or organization.

The legal treatment of independently trained model
weights and datasets requires separate consideration.

Our goal is not merely to make AI accessible today,
but to help keep it accessible as it evolves.

## AI-Assisted Development

AI assistance is used for implementation guidance, documentation, and experimental analysis. The project maintainer executes and verifies the experiments on local hardware.
