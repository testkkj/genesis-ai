# Phase 06 - 학습 가능한 문자 임베딩

[English](README.md) | [프로젝트 소개](../README.ko.md)

버전: v0.0.7

## 1. 개발 목표

문맥별 독립 가중치 테이블을 학습 가능한 문자 임베딩과
공유 신경망으로 대체한다.
모든 가중치는 처음부터 학습한다.

## 2. 모델 구조

입력 문자 2개 -> 임베딩 -> 벡터 연결 ->
Tanh 은닉층 -> 출력 Logit -> Softmax.

| 구성 요소 | 크기 | 파라미터 |
|---|---|---:|
| 임베딩 | 23 x 8 | 184 |
| 은닉층 가중치 | 32 x 16 | 512 |
| 은닉층 편향 | 32 | 32 |
| 출력층 가중치 | 23 x 32 | 736 |
| 출력층 편향 | 23 | 23 |
| 합계 | | 1487 |

## 3. 순전파

- x = concat(E[a], E[b])
- h = tanh(Wx + b)
- z = Uh + c
- p = softmax(z)

## 4. 역전파

교차 엔트로피 기울기를 직접 구현한다.
동일한 문맥은 출현 빈도로 집계한다.

출력층 기울기:

    dz[t] = (n * p[t] - count[t]) / N

출력층에서 은닉층과 임베딩까지 기울기를 전달한다.
같은 문자가 반복되면 동일한 임베딩에 기울기를 누적한다.

## 5. 최적화

순수 Python으로 Adam을 직접 구현한다.

- 학습률: 0.02
- Beta1: 0.9
- Beta2: 0.999
- Epsilon: 1e-8
- 학습 횟수: 200 Epoch
- 난수 시드: 42
- 전체 배치 학습
- CPU 실행
- 외부 라이브러리 미사용

## 6. 데이터셋

Phase 05와 동일한 데이터셋.
학습 문장 12개, 검증 문장 4개.
문자 종류 23개, 문맥 길이 2글자.

## 7. 실제 학습 결과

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


![실제 학습 곡선](loss.svg)

## 8. 이전 모델 비교

| 항목 | Phase 05 | Phase 06 |
|---|---:|---:|
| 전체 파라미터 | 2254 | 1487 |
| 학습 가능 파라미터 | 1725 | 1487 |
| 검증 손실 | 0.62548597 | 0.43400862 |
| Perplexity | 1.869154 | 1.543432 |

전체 파라미터 34.03% 감소.
검증 손실 30.61% 감소.

## 9. 검증 결과

- 수치 미분 검증: 통과
- 공유 임베딩 기울기 검증: 통과
- 임베딩 실제 학습: 통과
- 문맥 구별: 통과
- 미학습 문맥 확률 계산: 통과
- Bigram 백오프: 사용하지 않음
- 체크포인트 복원: 통과
- 독립 추론: 통과

## 10. 재현 방법

저장소 최상위 디렉터리에서 실행한다.

    cd phase06
    python3 genesis.py train
    python3 genesis.py generate "the "

Phase 05 가중치는 성능 비교에만 사용한다.

## 11. 한계

검증 데이터의 모든 문맥은 학습 데이터에도 등장한다.
미학습 문맥 테스트는 확률 계산을 검증하며
예측 정확성을 입증하지 않는다.

이전 모델과 최적화 및 평활화 조건도 다르다.
아키텍처만의 효과를 분리한 비교 실험은 아니다.
생성 문장에는 반복 및 문법 오류가 존재한다.
의미 이해와 일반화는 입증되지 않았다.

## 12. 다음 개발 단계

Attention 및 문맥 의존적 토큰 상호작용 구현.

## 13. 라이선스 및 투명성

AGPL-3.0-only.
AI의 도움을 받아 개발 및 문서화를 수행했다.
측정 결과는 실제 로컬 실행 기록에 기반한다.

[소스코드](genesis.py) |
[체크포인트](genesis_model.json) |
[학습 기록](result.txt)
