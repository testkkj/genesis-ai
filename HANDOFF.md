# Project Genesis - Development Handoff

This document is the current operational record of the project.
Read AGENTS.md before continuing development.

## 1. Project identity

- Project: Genesis
- Repository: https://github.com/testkkj/genesis-ai
- Default branch: main
- License: AGPL-3.0-only
- Maintainer: testkkj
- Latest completed model version: v0.0.9
- Latest completed model phase: Phase 08
- Current work: Phase 09-A
- Next milestone: v0.1.0, approximately 10M parameters

Documentation-only commits do not change the model version.

## 2. Original motivation

Genesis investigates whether individuals can understand,
build, train, own and improve artificial intelligence
without dependence on centralized commercial AI services.

The long-term vision is accessible and independently
developable AI on consumer hardware.

Collaborative and decentralized training are future
research directions, not currently implemented features.

AGPL-3.0-only was selected instead of MIT because the
maintainer prefers reciprocal source-code obligations
for covered software while preserving commercial use.

Licensing cannot physically prevent copying or guarantee
that every independently trained model or derivative
weight file will remain open. Model and dataset licensing
require separate consideration as the project grows.

Open implementations, reproducible training, accessible
hardware and independent copies are central to the project.

## 3. Completed research history

| Phase | Version | Architecture | Parameters |
|---|---|---|---:|
| 00 | v0.0.1 | Linear neuron | 2 |
| 01 | v0.0.2 | Binary classification | 3 |
| 02 | v0.0.3 | Multilayer network | 9 |
| 03 | v0.0.4 | Scalar automatic differentiation | 9 |
| 04 | v0.0.5 | Character bigram | 529 |
| 05 | v0.0.6 | Sparse trigram | 2254 |
| 06 | v0.0.7 | Embedding MLP | 1487 |
| 07 | v0.0.8 | Single-head attention | 1455 |
| 08 | v0.0.9 | Decoder-only Transformer | 3015 |

The historical phase directories and version tags are
the authoritative records of earlier experiments.

Phase 05 includes 529 frozen Phase 04 parameters.

Phase 07 experienced validation regression and signs
of overfitting. These negative results were preserved.

## 4. Latest verified implementation

Reference: phase08/

- One decoder-only Transformer block
- Vocabulary: 23 characters
- Context length: 4 characters
- Embedding dimension: 16
- Two attention heads
- Head dimension: 8
- Feed-forward dimension: 32
- Learned token and position embeddings
- Causal self-attention
- Pre-LayerNorm and final LayerNorm
- Residual connections
- Tanh feed-forward activation
- Manual backpropagation
- Adam optimizer
- Validation-based checkpoint selection
- Pure Python standard library
- CPU execution

### Verified experimental results

| Metric | Value |
|---|---:|
| Total parameters | 3015 |
| Trainable parameters | 3015 |
| Training sentences | 12 |
| Validation sentences | 4 |
| Held-out test sentences | 4 |
| Training transitions | 270 |
| Selected epoch | 150 |
| Last epoch | 200 |
| Selected training loss | 0.25028874 |
| Selected validation loss | 0.39167592 |
| Validation perplexity | 1.479458 |
| Held-out test loss | 0.89629751 |
| Held-out test perplexity | 2.450513 |
| Unseen-context test loss | 1.61105517 |
| Maximum sampled gradient error | 3.614e-11 |
| Future token influence | 0 |
| Prefix consistency error | 0 |
| Recorded execution time | 36.768 seconds |

All 18 parameter groups updated.
Checkpoint restoration and independent inference passed.
Saved checkpoint losses were independently recomputed.

Early stopping was implemented but was not triggered
before the maximum epoch limit.

Reference model commit: 0a7d981
Reference model tag: v0.0.9

### Reference files

- phase08/genesis.py
- phase08/genesis_model.json
- phase08/result.txt
- phase08/loss.svg
- phase08/README.md
- phase08/README.ko.md

Phase 08 uses earlier phase source files for shared
functions and data. Preserve this dependency chain.

### Safe reproduction

Independent inference:

    python3 phase08/genesis.py generate "the "

Retraining recreates the checkpoint. Perform retraining
in a disposable copy when historical artifacts must be
preserved exactly.

### Known limitations

The dataset is extremely small.
Most validation contexts overlap training contexts.
The held-out test uses related vocabulary and patterns.
Generated sentences remain repetitive and imperfect.

The model is a verified educational Transformer,
not a general-purpose conversational language model.

## 5. Development environment

Reference environment reported by the maintainer:

- Windows 11
- WSL2 Ubuntu
- Python 3.14.4 at the earlier development stage
- AMD Radeon RX 9060 XT
- 16GB GPU memory
- ROCm/HIP available in the broader local environment,
  subject to verification in the current environment

The initial nine phases use pure Python and CPU execution.

Current compiler versions, runtime availability, memory
and GPU behavior must be measured again before acceleration.

Do not install or upgrade packages merely to match a
historical version without a demonstrated requirement.

## 6. Phase 09-A - Current pending task

Status: PENDING EXECUTION

The next task is to verify native C++ and HIP computation
without modifying existing system settings.

An executable diagnostic script is preserved at:

    bash tools/phase09a_probe.sh

The script checks:

- CPU and memory information
- Python and compiler availability
- WSL GPU device availability
- ROCm architecture discovery
- Numerical library availability
- Native HIP compilation
- Actual GPU execution of a 2x2 matrix multiplication

Expected matrix result:

    19 22
    43 50

The GPU probe must report a successful compilation
and correct numerical output before the native GPU
backend is considered verified.

No Phase 09-A execution result has been established
in this repository at the time of this handoff.

If the test fails, inspect the actual report before
changing drivers, runtime packages or system settings.

A successful probe does not establish large-model
training performance or full GPU backend correctness.

## 7. Proposed 10M architecture

Status: DESIGN PROPOSAL - NOT IMPLEMENTED

| Component | Proposed value |
|---|---:|
| Transformer blocks | 5 |
| Vocabulary | 1024 |
| Context length | 256 |
| Embedding dimension | 384 |
| Attention heads | 6 |
| Head dimension | 64 |
| Feed-forward dimension | 1536 |
| Proposed parameters | 9751168 |
| Tokenizer | Self-implemented BPE |
| Training devices | CPU and optional GPU |

The parameter estimate assumes:

- Separate input and output embeddings
- Learned absolute positional embeddings
- Four bias-free attention projection matrices per block
- Two FFN matrices and their biases per block
- Two LayerNorm gain/bias pairs per block
- One final LayerNorm
- Output projection bias

Parameter formula:

    N = 2*V*D + C*D
        + L*(4*D*D + 2*D*F + F + D + 4*D)
        + 2*D + V

Where V=1024, D=384, C=256, L=5, F=1536.

The result is 9,751,168 parameters.

This is approximately 9.75M, not 1B.

The proposed architecture can be revised if actual
correctness, memory or performance measurements justify it.
Do not treat the proposal as an implemented model.

## 8. Proposed expansion sequence

The following sequence is a planning recommendation,
not a set of completed phases.

### A. Native compute environment

Verify C++ and HIP compilation and actual GPU computation.

### B. Tensor operation engine

Implement contiguous tensor storage, matrix multiplication,
transpose, reductions, broadcasting and basic operations.

Create CPU reference implementations and numerical tests.

### C. Optional GPU backend

Implement and verify GPU operations against CPU results.
Measure memory transfer and computation costs.

Optimize only after establishing correctness.
Use justified low-level numerical libraries if appropriate.

### D. Transformer training engine

Port the verified Phase 08 architecture to tensor operations.

First reproduce small reference computations.
Then implement batching, multiple blocks, gradient propagation,
optimizer state, checkpointing and training resume.

### E. Tokenizer and dataset pipeline

Implement BPE with deterministic training and encoding.
Verify round-trip behavior.

Use datasets with documented provenance and redistribution
rights. Preserve separation between training, validation
and held-out evaluation.

### F. Scale tests

Increase model size incrementally.

Measure numerical stability, throughput, memory usage,
checkpoint size, training resume and inference quality.

Do not jump directly from 3015 to 10M parameters
without validating the intermediate training engine.

### G. Genesis v0.1.0

Train an approximately 10M parameter independent model
from random initialization.

Publish source, documented training data provenance,
checkpoints, evaluation results and reproduction instructions.

The milestone requires actual training and evaluation,
not just allocating ten million parameters.

## 9. Long-term scaling direction

The immediate milestone is approximately 10M parameters.

Possible later research milestones include 100M and
eventually 1B parameters, subject to measured feasibility.

The existing 16GB GPU does not establish that a 1B model
can be trained efficiently.

Potential memory-saving techniques include:

- Mixed precision
- Gradient accumulation
- Activation checkpointing
- Efficient attention
- Reduced optimizer-state precision
- CPU memory offloading

Memory feasibility and useful training throughput must
be evaluated separately.

No larger-scale training capability is currently claimed.

## 10. Research evaluation principles

- Report actual measurements only.
- Compare models using compatible evaluation conditions.
- Distinguish training loss, validation loss and test loss.
- Do not claim semantic understanding from tiny datasets.
- Do not attribute gains to one architectural change
  without a suitable controlled comparison.
- Preserve failed and negative experiments.
- Keep checkpoint selection separate from held-out testing.
- Record seeds, hyperparameters, environment and limitations.

## 11. Operational continuation

Before the next implementation task:

    git status --short
    git log -1 --oneline
    git tag --list

Then execute:

    bash tools/phase09a_probe.sh

Inspect the returned report.

After actual verification, update this document with:

- Completed task
- Actual results
- Relevant artifact paths
- Decisions and their rationale
- Remaining blockers
- Exact next action

Do not invent a successful Phase 09-A result.

## 12. 한국어 인수인계 요약

현재 v0.0.9까지 개발과 GitHub 공개를 완료했다.

3015개 파라미터의 자체 Transformer를 순수 Python으로
구현했으며 수동 역전파, 다중 헤드 Attention,
인과적 마스킹, LayerNorm, 체크포인트 검증을 완료했다.

다음 작업은 Phase 09-A 연산 환경 검사다.

    bash tools/phase09a_probe.sh

실제 검사 결과를 검토한 뒤 자체 텐서 연산 엔진,
CPU 기준 구현, 선택적 GPU 가속, 배치 학습,
자체 BPE 토크나이저 및 데이터 처리로 확장한다.

현재 10M 설계안은 9,751,168개 파라미터이며
Transformer 블록 5개, 임베딩 384차원,
Attention 헤드 6개, 문맥 길이 256이다.

이는 미구현 설계안이며 실제 결과가 아니다.

장기적으로 개인의 독립적인 AI 소유와 학습,
저자원 AI, 오프라인 추론, 공동 학습 및 탈중앙화
학습을 연구한다. 1B 규모는 후속 도전 목표다.

개발은 한 단계씩 진행하고 실제 검증 결과를 받은 뒤
다음 단계로 넘어간다. 기존 모델과 실험 기록을 보존한다.

외부 사전학습 가중치를 사용하지 않는다.
핵심 학습 알고리즘은 직접 구현한다.
필요한 저수준 연산 도구는 검토 후 사용할 수 있다.

AGPL-3.0-only를 유지한다.

모든 주요 변경 후 이 문서를 갱신하며,
다음 실행 명령과 미완료 작업을 명확하게 기록한다.
