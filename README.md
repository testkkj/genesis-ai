# Project Genesis

**Building Artificial Intelligence from Absolute Scratch**

[한국어 문서](README.ko.md)

## About

Project Genesis is an independent educational
AI research project that starts with a single
trainable neuron and gradually progresses toward
a complete language model.

The first model contains only two trainable
parameters: one weight and one bias.

No pretrained model weights are used.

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

| Phase | Architecture | Parameters |
|---|---|---:|
| [00](phase00/) | Linear neuron | 2 |
| [01](phase01/) | Binary classifier | 3 |
| [02](phase02/) | Multilayer neural network | 9 |
| [03](phase03/) | Custom automatic differentiation | 9 |
| [04](phase04/) | Character bigram | 529 |
| [05](phase05/) | Sparse trigram | 2,254 |
| Future | Neural embeddings | TBD |
| Future | Self-attention | TBD |
| Future | Transformer | TBD |
| Milestone | Independent language model | 10M |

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

License selection is pending.

## AI-Assisted Development

AI assistance is used for implementation guidance, documentation, and experimental analysis. The project maintainer executes and verifies the experiments on local hardware.
