# 멀티에이전트 강화학습에서의 통신 효율성 분석

**Evaluating Deadline-Limited Communication in Multi-Agent Reinforcement Learning: Delivery, Computation, and Control**

다섯 에이전트가 동시에 메시지를 보내도 행동을 결정하기 전에 첫 패킷만 도착한다면, 나머지 네 건을 보내지 않아도 팀의 행동은 같을까? 이 프로젝트에서는 전송을 시도한 바이트 수부터 마감 전에 받은 메시지, 발신자와 수신 시각, 캐시에 남은 정보, CPU 처리 시간, 실제 행동과 보상까지 추적했다.

[실험별 코드와 설정](experiments/docs/EXPERIMENTS.md) · [모델](models/) · [체크포인트](checkpoints/) · [결과표](results/tables/) · [재현 방법](experiments/docs/REPRODUCE.md)

## 무엇을 어떻게 검증했나

1. **학습된 정책이 통신을 활용할 수 있는지 확인했다.** 통신 조건별로 독립 학습한 정책을 평가했다. 정답 시범을 이용한 5인 Hallway와 시범 없이 학습한 Broadcast를 구분했다. Broadcast는 학습 기준을 통과했고 XOR는 10개 시드 모두 실패했다.
2. **전송량과 실제 수신 정보를 따로 측정했다.** 같은 체크포인트와 초기 상태, 캐시 규칙을 사용해 전체 전송(Full)과 순환 전송(RR)을 비교했다. 메시지 준비 시간을 고정한 실험과 CPU에서 직접 측정한 실험을 구분했다.
3. **발신자만 바꿔 봤다.** 환경과 정책의 내부 상태를 복제하고 수신 개수를 유지한 채 한 번의 결정에서 발신자 조합을 바꿨다. 그 뒤 원래 규칙으로 돌아가 남은 누적 보상을 비교했다. RR과 우선순위 방식(DAC)의 선택을 가능한 조합에서 균등하게 고른 경우와 비교했다.
4. **받은 정보를 행동에 쓰는지 확인했다.** 별도 판독 모델(Probe)과 기존 행동 정책을 같은 수신 입력으로 평가했다. 이어서 추가 정답 데이터로 행동 출력층을 학습하고 새로운 에피소드에서 실제로 실행된 행동을 평가했다.

## 주요 결과

| 분석 | 관측 결과 | 근거 |
| --- | --- | --- |
| Hallway 전송량 | Slow/5 ms에서 준비 시간과 전송 순서를 맞추자 RR의 전송 시도량이 80% 줄었다. 10개 시드 × 20개 초기 상태 × 캐시 설정 2개로 구성한 400쌍 모두 수신 이력, 캐시, 행동과 보상이 같았다. | [대응 기록](results/runs/review_identity_20261119_001/) |
| Hallway 발신자 선택 | 2,654개 표본 상태 중 발신자 조합에 따라 이후 보상이 달라진 비율은 네 조건에서 13.94~18.86%였다. 에피소드별로 같은 가중치를 주면 기존 선택과 균등 선택 간 보상 차이의 신뢰구간이 모두 0을 포함했다. | [발신자 분석](results/tmlr_revision/results/editorial_audit.json) |
| Broadcast 정보 활용 | 발신원을 아는 선택기를 사용한 진단에서 판독 정확도는 99.91~100%, 기존 행동 정책 정확도는 64.17~78.44%였다. | [판독 실험](results/runs/tmlr_receiver_probe_20261119_001/summary.json) |
| Broadcast 행동 정책 개선 | 일반 RR 접근과 2 ms 조건에서 행동 출력층을 100회 지도학습하자 정확도가 56.58%에서 63.01%로 올랐다. 평균 차이는 +6.43%p [3.32, 9.54]였다. | [행동 정확도 CSV](results/tables/receiver_controls_acting_rows.csv) |
| Broadcast 계산 비용 | 2 ms를 넘기면 직전 행동을 유지할 때 개선 폭은 +5.63%p [1.80, 9.46]였다. 후처리에 500 μs를 추가하자 모든 후보가 늦어져 개선 폭이 0이 됐다. | [마감 조건별 CSV](results/tables/hard_action.csv) |
| MNIST-sum 전송 선택 | 준비 시각을 아는 모의 환경에서 수신 마감은 750 μs, 평균 전송량은 양쪽 모두 에피소드당 8.5바이트였다. 예상 정확도는 무작위 선택 18.78%, 준비 시각 기반 선택 29.37%로 차이는 +10.59%p [7.25, 13.92]였다. | [전송 선택 CSV](results/tables/external_deadlines.csv) |

대괄호는 독립 학습 시드 간 대응 차이의 95% 신뢰구간이다. Broadcast는 10개, MNIST-sum은 3개 시드를 사용했다. CPU 반복 측정은 각 시드 안에서 평균했다.

## 결과를 어떻게 해석할 수 있나

- **전송량만으로 수신 내용을 알 수 없다.** 한 패킷만 도착할 때는 늦게 도착할 전송을 줄여도 행동이 같았다. 두 패킷을 받을 수 있는 Medium/2 ms에서는 수신 개수가 같아도 400쌍 모두 발신자 이력이 달랐다.
- **발신자를 바꾸면 보상이 달라져도 어느 방식이 더 좋은지는 별도로 평가해야 한다.** 표본 상태와 에피소드 중 어디에 같은 가중치를 주는지에 따라 평균 차이의 해석이 달라졌다. DAC가 일관되게 우수하다는 근거는 얻지 못했다.
- **정보를 읽어 내는 능력과 실행할 행동을 정하는 능력 사이에 차이가 있었다.** 추가 학습의 이득은 행동을 제때 계산할 수 있는 조건에서 나타났다. MNIST-sum에서도 [준비 시각의 추정 오차와 계산 비용](results/tables/uncertain_readiness.csv)이 커지면 무작위 선택이 앞섰다.

Hallway에서는 자기 위치에서 목표까지의 거리와 공용 시계만으로 1,024개 시작 상태 모두에서 통신 없이 보상 20을 얻었다. 학습 정책의 통신 이득만으로 과제에 통신이 필수라고 결론 내릴 수 없다. 초기 SMACv2 학습 실패와 후속 독립 재생 실패, 제한된 기술 검증은 [실험 한계](experiments/docs/RESULTS.md)에 기록했다. [별도 순차 환경 실험](experiments/docs/SEQUENTIAL_SENDER_REPLAY.md)도 표준 벤치마크 전반의 성능을 보장하지 않는다.

## 저장된 결과 재현

[설치 안내](experiments/docs/REPRODUCE.md)에 따라 환경을 준비하고 저장소 최상위에서 실행한다. 아래 명령은 CPU에서 저장된 입력을 검증하고 결과를 다시 계산한다. 새 학습은 수행하지 않는다.

```bash
python experiments/verify_results.py --recompute --tests
python experiments/reproduce_paper_tables.py
```

기본 출력 위치는 `results/local_recompute/paper_tables/`이다. [공개 결과표](results/tables/)와 비교할 수 있다. [검증 범위](experiments/docs/TABLE_REPRODUCTION.md)와 [원자료 목록](results/manifest.json)에 입력과 계산 방법을 기록했다.
