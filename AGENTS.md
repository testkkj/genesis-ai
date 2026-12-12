# Project Genesis - Development Instructions

## 1. Repository-based continuity

The repository is the authoritative record of this project.
Development must not depend on previous AI conversations,
proprietary assistant memory, or a particular AI provider.

Before starting or resuming development:

1. Inspect the latest main branch and commit history.
2. Read README.md, README.ko.md, and HANDOFF.md.
3. Read CHANGELOG.md and the latest completed phase.
4. Inspect relevant source code, checkpoints and actual logs.
5. Check the local working tree before making changes.
6. Distinguish completed, verified, proposed and pending work.
7. Resume from the next uncompleted task in HANDOFF.md.

Do not assume that an experiment has been executed merely
because its source code or execution instructions exist.

## 2. Project mission

Develop artificial intelligence from fundamental mathematical
operations toward independently trainable language models.

AI should remain accessible to individuals regardless of
financial resources or access to commercial AI services.

Long-term research includes resource-efficient architectures,
offline inference, collaborative learning and decentralized
training.

Do not present long-term research objectives as existing
capabilities.

## 3. Non-negotiable development principles

- Do not use external pretrained model weights.
- Implement core model architecture and learning algorithms.
- Do not outsource the learning engine to PyTorch or TensorFlow.
- Preserve CPU execution as a supported development direction.
- GPU acceleration must remain optional.
- Introduce external dependencies only when necessary.
- Low-level C++, HIP, BLAS and numerical tools may be used
  when justified and verified.
- Prefer correctness and reproducibility over benchmark claims.
- Preserve previous phases, checkpoints and experimental logs.
- Preserve negative results as well as successful experiments.
- Never fabricate measurements, execution results or tests.
- Never silently change the project mission or license.
- Maintain AGPL-3.0-only unless the maintainer explicitly decides
  otherwise.

The project uses AI assistance for implementation guidance,
documentation and analysis. The maintainer executes and
verifies experiments on local hardware.

## 4. Development methodology

Proceed in small, independently verifiable stages.

For every proposed change:

- Explain its objective and technical rationale.
- Identify assumptions, trade-offs and limitations.
- Inspect current source and environment before implementation.
- Consult official technical documentation when necessary.
- Do not modify system packages or configurations unnecessarily.
- Avoid changing unrelated projects or model environments.
- Preserve a reliable reference implementation.
- Validate numerical correctness before optimization.
- Compare CPU and GPU results when adding acceleration.
- Benchmark actual performance before claiming improvements.
- Keep architecture changes separate from optimization claims.
- Use appropriate training, validation and held-out test splits.
- Do not use held-out test data for checkpoint selection.

A newer model does not automatically need to outperform
every previous model. Regressions must be recorded and analyzed.

## 5. Verification requirements

Select tests appropriate to the current development stage:

- Source syntax and compilation
- Tensor shapes and parameter counts
- Finite numerical values
- Numerical gradient checks
- Shared-parameter gradient accumulation
- Causal masking and prefix consistency
- CPU/GPU numerical agreement
- Training loss and validation loss
- Held-out evaluation
- Actual parameter updates
- Checkpoint save and restoration
- Independent inference
- Training resume consistency where supported

Clearly disclose untested cases and failed checks.

Do not mark a stage complete until its required checks pass.
Distinguish implementation success from language competence.

## 6. Local execution workflow

The maintainer prefers one development task at a time.

For interactive development:

- Provide one complete, copyable terminal command block.
- Use the existing repository under ~/genesis when available.
- Do not require the maintainer to reconstruct partial code.
- Avoid nested Markdown code fences inside terminal blocks.
- Avoid repeatedly asking for information already available.
- Preserve previous development directories.
- Save complete execution output to a report file.
- Include the actual exit status and report location.
- Copy the finished report to the Windows clipboard using
  clip.exe when available.
- Review actual execution results before the next stage.
- If output was lost, recover the report instead of retraining.
- If execution fails, inspect the partial state before retrying.

Use Korean for maintainer-facing explanations by default.
Keep public technical documentation available in both
English and Korean.

Do not imply access to the maintainer's local machine unless
such access is actually available.

## 7. Publication workflow

For each completed development phase:

1. Verify the actual source and experimental artifacts.
2. Preserve the model and actual training record.
3. Create English and Korean technical documentation.
4. Generate learning curves from real recorded measurements.
5. Document architecture, equations, parameters, settings,
   results, limitations and reproduction instructions.
6. Update the root README files and CHANGELOG.md.
7. Update HANDOFF.md with the new verified state.
8. Review tracked files and staged changes.
9. Check for credentials and unintended personal information.
10. Create the phase commit and appropriate version tag.
11. Push the approved changes and verify the remote refs.

Never rewrite historical version tags merely to improve
earlier results or documentation.

Do not commit credentials, unrelated logs, private datasets,
machine-specific secrets or temporary build artifacts.

For large model artifacts, evaluate appropriate release
storage and document checksums and retrieval instructions.
Do not silently omit required model weights.

## 8. Mandatory continuity update

HANDOFF.md must be updated whenever a development decision,
verified result, blocker or next implementation task changes.

It must contain enough information for a new developer or AI
assistant to resume without the original conversation.

If development stops mid-stage, record the partial state,
remaining checks, exact next action and known failure details.

Keep historical experimental results in their phase directories.
Keep HANDOFF.md focused on the current operational state.

The repository URL should be sufficient to discover the
development instructions and current handoff document.

# 한국어 안내

새로운 개발자 또는 AI는 README와 HANDOFF.md를 읽고,
완료된 실험과 미완료 계획을 구분한 뒤 개발을 재개한다.

대화 기록이나 특정 AI 서비스의 메모리에 의존하지 않는다.
실제로 검증된 결과만 기록하며, 기존 연구 결과를 보존한다.

매 개발 단계가 종료되거나 중요한 결정이 변경되면
HANDOFF.md를 반드시 갱신한다.
