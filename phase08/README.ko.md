# Phase 08 - 자체 Decoder-only Transformer

[English](README.md) | [프로젝트 소개](../README.ko.md)

버전: v0.0.9

## 1. 개발 목표

Decoder-only Transformer를 처음부터 직접 구현한다.
외부 머신러닝 라이브러리와 사전 학습 가중치를 사용하지 않는다.

## 2. 모델 구조

    문자 ID
        |
    문자 + 위치 임베딩
        |
    LayerNorm
        |
    2헤드 인과적 Self-Attention
        |
    출력 투영 + 잔차 연결
        |
    LayerNorm
        |
    FFN (16 -> 32 -> 16)
        |
    잔차 연결
        |
    최종 LayerNorm
        |
    선형 투영 + Softmax

## 3. 파라미터 구성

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


## 4. Attention 및 역전파

모든 입력 위치의 Query, Key, Value를 계산한다.
미래 위치는 Attention Softmax 계산에서 제외한다.

    score[i,j] = dot(q[i],k[j]) / sqrt(8)

두 헤드의 출력을 연결하고 출력 행렬을 적용한다.

LayerNorm의 Gain과 Bias도 학습한다.
FFN 활성화 함수는 Tanh를 사용한다.

주요 연산의 역전파를 직접 구현했으며
모든 파라미터 그룹의 표본 수치 미분을 검증한다.
실제 학습은 각 문맥의 마지막 위치에 손실을 적용한다.

## 5. 학습 설정

- 순수 Python, CPU 실행
- 전체 배치 Adam
- 학습률: 0.005
- Beta1: 0.9, Beta2: 0.999
- Adam epsilon: 1e-8
- LayerNorm epsilon: 1e-5
- 난수 시드: 42
- 최대 200 Epoch
- 검증 간격: 10 Epoch
- 조기 종료 인내 횟수: 6회

## 6. 데이터셋 및 평가

Phase 07의 학습 및 검증 데이터를 재사용한다.
별도의 테스트 문장 4개를 추가한다.
테스트 데이터는 체크포인트 선택에 사용하지 않는다.

## 7. 실제 실험 결과

| 항목 | 결과 |
|---|---:|
| 파라미터 | 3015 |
| 문맥 길이 | 4 |
| Attention 헤드 | 2 |
| 임베딩 차원 | 16 |
| FFN 차원 | 32 |
| 학습 문장 | 12 |
| 검증 문장 | 4 |
| 테스트 문장 | 4 |
| 학습 전이 | 270 |
| 선택 Epoch | 150 |
| 선택 모델 학습 손실 | 0.25028874 |
| 검증 손실 | 0.39167592 |
| 검증 Perplexity | 1.479458 |
| 마지막 Epoch | 200 |
| 마지막 검증 손실 | 0.40125052 |
| 테스트 손실 | 0.89629751 |
| 테스트 Perplexity | 2.450513 |
| 미학습 테스트 문맥 | 10 |
| 미학습 문맥 손실 | 1.61105517 |
| 최대 표본 기울기 오차 | 3.614e-11 |
| 체크포인트 크기 | 83235 |
| 기록된 실행 시간 | 36.768 s |

![실제 학습 곡선](loss.svg)

## 8. 이전 모델 비교

| Model | Validation loss | Test loss |
|---|---:|---:|
| Phase 07 | 0.47254065 | 1.40857753 |
| Phase 08 | 0.39167592 | 0.89629751 |


검증 손실은 약 17.11% 감소했다.
독립 테스트 손실은 약 36.37% 감소했다.

아키텍처 및 학습 조건도 달라졌으므로
단일 요소의 효과를 분리한 비교는 아니다.

## 9. 기술 검증

- 표본 수치 미분: 통과
- 미래 문자 영향: 0
- Prefix 일관성 오차: 0
- 다중 헤드 인과적 Attention: 통과
- 전체 18개 파라미터 그룹 업데이트: 통과
- 모델 저장 및 복원: 통과
- 독립 추론: 통과

검증 손실이 가장 낮은 150 Epoch 모델을 저장한다.
이번 실행에서는 200 Epoch 이전 조기 종료가 발생하지 않았다.
저장 모델의 학습, 검증, 테스트 손실을 재계산하여 확인했다.

## 10. 재현 방법

저장소 최상위에서 실행한다.

    cd phase08
    python3 genesis.py train
    python3 genesis.py generate "the "

학습을 실행하면 선택된 체크포인트가 재생성된다.

## 11. 한계

Transformer 블록 1개, 문맥 길이 4글자에 불과하다.
데이터셋 규모도 매우 작다.
테스트 문장은 학습 데이터의 어휘와 패턴을 공유한다.
생성 결과에는 반복과 문법 오류가 존재한다.
범용 언어 능력은 입증되지 않았다.

## 12. 다음 목표

효율적인 텐서 연산, 배치 학습, 토크나이저,
대규모 데이터를 통해 1000만 파라미터 모델로 확장한다.

## 13. 라이선스 및 투명성

AGPL-3.0-only.
AI의 도움을 받아 구현 및 문서화를 수행했다.
모든 실험 수치는 실제 로컬 실행 기록에 기반한다.

[소스코드](genesis.py) |
[체크포인트](genesis_model.json) |
[학습 기록](result.txt)
