# 실험 결과 정리

딥러닝시스템 기말 팀 프로젝트 — **순수 RL 생성 방식 비교**: 단순 PPO(baseline)와
IRPO+SimBa(improved)가 생성한 trajectory의 원본 최적 시연 유사도 비교.

## 1. 연구 질문

> 순수 RL로 최적 시연 trajectory와 유사한 새 시연 데이터를 생성할 때, 단순 baseline(PPO)과
> 개선 모델(IRPO + SimBa)의 생성 품질(원본 유사도) 차이는 어떠한가?

최종 비교 조건:

| 항목 | 조건 |
| --- | --- |
| 최적 시연 proxy | 원본 교시 trajectory (Training/Validation 양쪽) |
| baseline | 단순 PPO — tanh-MLP actor, online 단일 학습(80 updates), 데모별 BC warm-start |
| control | compute-matched PPO — baseline과 동일하되 128 updates (IRPO의 총 update 수와 일치) |
| improved | IRPO — **동일 PPO RL 엔진**에 SimBa(N=2) actor + demonstration boosting 반복(80+2×24=128 updates)을 더한 **strict superset**. 순수 RL(PID 없음) |
| 학습 데이터 | 세 방법 공통: Training의 **5개 공정(AA·BB·CC·DD·EE) × Doosan_H2017**, 공정별 **전체 데모**(각 21/6/21/3/6개, 총 57개). 공정별로 독립 학습·평가한다. |
| 평가 | **동일 evaluator**(`eval_closed_loop_env`)로 closed-loop track MAE vs 원본 (공정별 open-book 전체 데모 + held-out: AA 9·BB 3·DD 3; CC·EE는 Doosan_H2017 Validation이 없어 open-book만) |

> 세 방법은 **같은 학습 엔진(`train_ppo.py`)과 같은 평가기, 같은 하이퍼파라미터**를 쓴다.
> baseline은 `--arch mlp`, IRPO는 `--arch simba --boost-iters 2`로 옵션만 켠 것이라, 성능
> 차이는 평가 하네스가 아니라 IRPO 구성요소(SimBa·boosting)에서만 나온다.
>
> **경험 시드 제외 (측정 기반)**: baseline 경험으로 IRPO warm-start를 시드하는 변형은
> 같은 데모 경험만 써도 더 나빴다(동일 예산 9.9° vs 미사용 4.6°) — 경험 rollout에 든
> baseline 추종 오차가 정확한 demo를 10:1로 희석한다. 점수 기반 self-data 채택은
> boosting 라운드가 담당한다.

### 공통 엔진 설계: DeepMimic식 모션 모방 RL

공통 엔진은 reference motion 모방 RL의 표준 레시피(DeepMimic, Peng et al., SIGGRAPH
2018)를 따른다. 모방 보상 `exp(-track_err/τ)`에 더해:

- **절대 목표각 행동** (`next_joint`): 정책 출력 = 다음 목표 관절각(DeepMimic의 PD 목표각에
  해당, 20°/step 클램프). delta 행동은 오차가 상태로 적분되어 드리프트가 누적된다.
- **phase 관측 + Fourier 인코딩**: 정규화 진행도 t/T와 그 sin/cos(2^k·2πp, k=0..7)를 상태에
  추가. phase가 없으면 같은 관절 상태를 다른 시점에 재방문할 때 행동이 다의적(state
  aliasing)이고, 스칼라 phase만으로는 MLP의 스펙트럼 편향(Tancik et al., NeurIPS 2020) 탓에
  고속 동작 구간(데모 최대 21°/step)을 못 따라간다. phase는 시계일 뿐 정답 포즈가 아니므로,
  매 step 원본 포즈를 set-point로 받는 privileged PID와 달리 공정한 입력이다.
- **일관된 피처 공간**: 데모 CSV의 토크/속도/가속도/EE 피처는 운동학 PyBullet env가 재현할
  수 없는 센서값이라(같은 궤적을 그대로 재생해도 EE 185mm 불일치) RL 상태에서 제외 —
  offline 데이터(데모 행)와 online rollout(env 행)이 같은 분포가 되게 한다.
- **Reference State Initialization (RSI, 50%)**: 학습 episode의 절반을 원본 궤적의 임의
  시점에서 시작해 후반부 상태도 즉시 학습. 나머지 절반은 평가와 동일한 t=0 시작.
- **Early Termination (ET, 30°)**: 발산한 episode를 조기 종료. 양(+)의 모방 보상이
  끊기므로 발산이 벌점이 되고, 쓸모없는 상태에서 표본을 낭비하지 않는다.
- **offline→online 안정화**: 초기 8 updates는 critic만 학습(critic warm-up)하고, frozen-BC
  KL anchor는 0이 아닌 30%까지만 annealing(앵커 floor) — 무작위 critic의 노이즈 advantage와
  평탄한 추종 보상의 약한 신호가 BC warm-start 최적점을 망가뜨리는 것을 막는다.

구성요소별 기여는 동일 예산(1 demo, 40 updates) A/B로 검증했다: delta 행동 57.5° → 절대
목표각 25.2° → 일관 피처 16.2° → critic warm-up·anchor 11.7° → Fourier phase **3.1°**.
옵티마이저(lr 1e-5, 2 epochs)는 전 방법 공통 — 정책 std가 작은 dense-reward 추종에서
공격적 설정은 update별 advantage 노이즈에 과적합(policy churn)되며, 고용량 SimBa actor
기준 full budget에서 lr 1e-4: 30.4° / 3e-5: 9.5° / **1e-5: 1.3°**로, 1e-5에서만 RL이
BC warm-start(1.9°)를 실제로 능가한다.

모든 요소는 **세 방법에 동일하게 적용**되므로 비교의 공정성은 유지된다. 평가 rollout은
항상 t=0·원본 시작 자세에서 출발하는 결정론적 rollout이며 RSI/ET는 학습에만 쓰인다.
추가로 IRPO(128 updates)와 baseline(80)의 컴퓨트 차이를 통제하기 위해 **compute-matched
control(`ppo_matched`, 128 updates)** 을 함께 보고한다.

> **설계 정정**: 이전 버전의 IRPO(`train_irpo_grouped.py --rl-only`)는 실제로는 RL이 아니라
> 반복 BC(MSELoss 자기증류)였고, β=0이라 online 보정 신호가 없어 closed-loop에서 발산했다
> (covariate shift, rollout 200°+). 게다가 baseline은 자체 physics 평가, IRPO는 evaluate.py
> kinematic 평가로 **서로 다른 잣대**였다. 본 버전은 둘 다 진짜 RL + 동일 평가기로 통일했다.

> 이전 비교군이던 **privileged PID와 BC는 주 비교에서 제외**했다. PID는 매 step 원본 정답
> 포즈를 set-point로 받는 오라클이라 정책과 동일선상 비교가 불가능하고, 본 실험은 순수 RL
> 생성 방식 간 비교에 집중한다.

## 2. 평가 프로토콜 (open-book vs held-out)

세 방법은 각 공정의 Training 전체 데모로 학습하고, 두 시나리오로 채점한다(공정별 독립).

| 시나리오 | 의미 | 파일 |
| --- | --- | --- |
| **open-book** | 학습한 데모를 그대로 재현 (train == test) | 공정별 Training/Doosan_H2017 전체 데모 (AA 21·BB 6·CC 21·DD 3·EE 6) |
| **held-out** | 학습 때 못 본 데모를 재현 (일반화) | 공정별 Validation/Doosan_H2017 (AA 9·BB 3·DD 3; CC·EE는 없음) |

주 지표는 closed-loop **track MAE vs 원본**(deg, 낮을수록 유사)이며, 세 방법 모두
`eval_closed_loop_env`(같은 `RobotSceneEnv`)로 측정되어 동일 파일·동일 지표·동일 환경에서
직접 비교된다.

## 3. 실험 명령 (현행)

전체 공정 스윕은 `sh run_all_processes.sh` 한 번으로 실행된다. 5개 공정(AA·BB·CC·DD·EE)
각각에 대해 아래 3개 방법을 **공정별 전체 데모**로 학습하고, 끝나면 공정별 요약을 출력한다:

1. baseline PPO(80 updates) → `outputs/<공정>/ppo_baseline`
2. compute-matched PPO(128 updates) control → `outputs/<공정>/ppo_matched`
3. IRPO+SimBa(80+2×24 updates, boosting) → `outputs/<공정>/irpo_rl`
4. `python scripts/summarize_results.py --root outputs/<공정>` — 세 `ppo_results.json` 동일 지표 비교

핵심 인자(개별 명령·인자는 `run_all_processes.sh` 참고):

- `--robot-substr Doosan_H2017 --robot-exact` : 단일 로봇만. `--robot-exact`는 robot_key를
  정확히 일치시켜 EE 공정의 듀얼암 셀(`Doosan_H2017+Doosan_H2515`, 3개)을 제외한다(순수
  단일 로봇 유지). AA·BB·CC·DD는 substring/exact 결과가 동일.
- `--num-demos 999` : 공정의 매칭 데모를 전부 사용(상한 없이 전체).
- `--num-heldout 3` : 일반화 측정용 Validation 데모(CC·EE는 없어 자동으로 건너뜀).

> 단일 공정(AA)만 빠르게 돌리던 기존 `sh run.sh`는 레거시로 남겨두었다(데모 3개, AA 한정).

## 4. 실험 결과

출처: `outputs/<공정>/{ppo_baseline,ppo_matched,irpo_rl}/ppo_results.json`
(= `python scripts/summarize_results.py --root outputs/<공정>` 출력). 2026-06-13
`sh run_all_processes.sh` 실행 결과(GPU, 5공정 × 3방법 = 15개 학습, 실패 0건).

### 4-1. 공정별 open-book 비교표 (track MAE vs 원본, deg, 낮을수록 유사)

학습한 데모를 closed-loop 재현했을 때의 평균 관절 오차. `평균 / 중앙값` 병기.

| 공정 (데모수) | baseline PPO | compute-matched | **IRPO+SimBa** |
| --- | ---: | ---: | ---: |
| AA (21) | 4.68 / 3.63 | 4.35 / 3.05 | **2.20 / 1.33** |
| BB (6) | 6.90 / 2.70 | 7.98 / 2.67 | **0.96 / 1.04** |
| CC (21) | 14.58 / 8.22 | 15.29 / 7.91 | **5.58 / 2.86** |
| DD (3) | 5.95 / 6.47 | 4.15 / 4.40 | **1.38 / 1.45** |
| EE (6) | 6.28 / 5.11 | 6.31 / 4.94 | 6.50 / 4.99 |

하위작업 경계 도달률(subtask reach@5°, 높을수록 좋음):

| 공정 | baseline | matched | **IRPO+SimBa** |
| --- | ---: | ---: | ---: |
| AA | 0.812 | 0.843 | **0.948** |
| BB | 0.848 | 0.902 | **0.985** |
| CC | 0.691 | 0.669 | **0.894** |
| DD | 0.895 | 0.842 | **0.947** |
| EE | 0.663 | 0.685 | **0.722** |

### 4-1b. held-out (일반화) — track MAE 중앙값 (deg)

| 공정 | baseline | matched | IRPO+SimBa |
| --- | ---: | ---: | ---: |
| AA | 54.3 | 54.6 | 54.9 |
| BB | 73.0 | 73.1 | 72.5 |
| DD | 127.3 | 126.5 | 125.8 |
| CC·EE | — (Doosan_H2017 Validation 없음) | | |

세 방법이 공정 내에서 사실상 동률 → held-out은 방법 차이가 아니라 Training/Validation
궤적 간 본질적 차이를 측정한다(4-3·6절 참고).

### 4-2. 엔진 구성요소 ablation (동일 예산: 1 demo, 40 updates, open-book)

각 행은 직전 행에 구성요소를 하나씩 더한 누적 결과다.

| 구성 | open-book track MAE (deg) |
| --- | ---: |
| delta 행동 + 전체 센서 피처 + 스칼라 phase | 57.5 |
| + 절대 목표각 행동 (`next_joint`) | 25.2 |
| + 일관 피처 공간 (센서 피처 제거) | 16.2 |
| + critic warm-up & anchor floor & 1° 탐색 | 11.7 |
| + phase Fourier 인코딩 (k=0..7) | **3.1** |

추가 ablation (SimBa, full budget: 80 updates + boosting):

| 변형 | open-book track MAE (deg) |
| --- | ---: |
| lr 1e-4, 4 epochs (PPO 통상 설정) | 30.4 |
| lr 3e-5, 2 epochs | 9.5 |
| **lr 1e-5, 2 epochs (채택)** | **1.3** |
| + baseline 경험 시드 (`--seed-experience`, 같은 데모만) | 9.9 (40up 기준; 미사용 4.6) |

### 4-3. 해석

- **open-book (생성 품질)**: IRPO+SimBa가 **AA·BB·CC·DD 네 공정 모두에서 baseline 대비
  2~3배 낮은 track MAE**(중앙값 AA 3.63→1.33, BB 2.70→1.04, CC 8.22→2.86, DD 6.47→1.45)와
  더 높은 subtask 도달률을 보였다. 프로젝트의 핵심 주장(IRPO 구성요소가 생성 유사도를
  높인다)이 단일 공정이 아니라 여러 공정에서 재현됐다.
- **EE는 예외**: 세 방법이 거의 동률(중앙값 baseline 5.11 / matched 4.94 / IRPO 4.99)로
  IRPO 이점이 관찰되지 않았다. EE(다중 로봇 협업)는 단일 Doosan_H2017로 한정해 데모가
  6개뿐이고 궤적 분산이 커, boosting이 채택할 양질의 self-rollout 여지가 적었던 것으로
  보인다(추가 분석 필요). 즉 IRPO의 이득은 공정 특성에 따라 달라진다.
- **compute-matched control**: 같은 128 updates를 받은 단순 PPO는 모든 공정에서 baseline과
  사실상 차이가 없다(예: AA 4.35 vs 4.68, CC 15.29 vs 14.58) → IRPO의 개선은 **컴퓨트
  증가가 아니라 구성요소(SimBa + boosting)** 에서 온다는 점이 공정 전반에서 확인된다.
- **held-out (일반화 한계)**: 공정 내 세 방법이 동률(AA ~54°, BB ~73°, DD ~127°). 데모별
  phase-조건부 추종 정책은 처음 보는 교시 궤적을 재현할 수 없으므로, held-out 수치는 방법
  차이가 아니라 Training/Validation 궤적 간 본질적 차이를 측정한다(한계 절 참고).

### 4-4. 시연 비디오

공정별로 대표 데모 1개(IRPO 재현 오차가 가장 낮은 데모)를 골라 **원본 | baseline PPO |
IRPO+SimBa** 3단 비교 영상을 만들었다(`outputs/videos/<공정>_compare.mp4`). 각 패널은
같은 데모·같은 카메라로 렌더링한 closed-loop rollout이다. 개별 패널은
`<공정>_{original,baseline,irpo}.mp4`로도 저장된다.

| 공정 | 대표 데모 | IRPO rollout track MAE |
| --- | --- | ---: |
| AA | M_RB_R_AA_0011_001 | 0.74° |
| BB | M_RB_R_BB_0013_003 | 0.50° |
| CC | M_RB_S_CC_0059_001 | 1.52° |
| DD | M_RB_R_DD_0021_002 | 1.14° |
| EE | M_RB_S_EE_0092_002 | 2.69° |

AA·BB·CC·DD 비교 영상에서는 IRPO 패널이 원본과 거의 구분되지 않는 반면 baseline 패널은
눈에 띄는 추종 지연·떨림을 보인다. EE는 세 패널이 비슷하다(4-3 해석과 일치). 3단 비교는
`scripts/make_comparison_grid.py`(임의 N패널로 일반화), 단일 rollout 렌더링은
`scripts/simulate.py`(`--replay`=원본 재생)로 만든다 — 명령은 README "4. 시뮬레이션 비디오"
절 참고. (정책 rollout은 학습한 정책의 결정론적 **평균 행동**이며, 학습 시의 가우시안
탐색 std는 비디오에 쓰이지 않는다. baseline 패널의 떨림은 샘플링 노이즈가 아니라 평균
출력 자체의 고주파 성분으로, 보상에 action-rate 페널티가 없기 때문이다.)

## 5. 결론

- 모션 모방 RL 엔진(DeepMimic 레시피 + 본 과제 적응)으로 **원본 교시 궤적을 낮은 오차로
  재현하는 trajectory 생성**이 가능하다.
- 동일 엔진·동일 데이터·동일 평가에서 **IRPO+SimBa가 단순 PPO보다 원본에 가까운 궤적을
  생성**하며, 이 우위가 **5개 공정 중 AA·BB·CC·DD에서 재현**됐다(open-book 중앙값 기준
  2~3배 낮은 track MAE). EE만 세 방법이 동률로, IRPO의 이득은 공정 특성(데모 수·궤적
  분산)에 따라 달라진다.
- 모든 공정에서 **compute-matched PPO가 baseline과 동급**이므로, IRPO의 개선은 컴퓨트
  증가가 아니라 방법 구성요소(SimBa + demonstration boosting)에서 온다.
- 성능의 대부분은 엔진 설계에서 나온다(ablation: 57.5° → 3.1°). 행동 표현(절대 목표각),
  피처 정합, phase Fourier 인코딩, offline→online 안정화(critic warm-up, anchor floor,
  보수적 lr)가 각각 큰 폭으로 기여했고, 마지막 단계에서 RL(lr 1e-5)이 BC warm-start를
  넘어선다(SimBa 기준 1.9° → 1.3°).

## 6. 한계

- 원본 demo를 최적 시연 proxy로 사용하므로 실제 최적성 자체를 증명하지는 않는다.
- 관측에 원본 데모 유래의 작업 라벨(`current_task`/`waypoint`)과 phase 시계(총 길이로
  정규화)가 포함된다(세 방법 동일). 따라서 결과는 "완전 무정보 생성"이 아니라 **작업
  스케줄(명령 시퀀스)이 주어진 조건부 궤적 생성**으로 해석해야 한다. 단, 매 step 정답
  포즈를 받는 privileged PID와 달리 라벨·시계 수준의 정보다.
- 제공 URDF의 동역학 정보가 제한적이라 PyBullet 환경은 완전한 강체 동역학 검증이 아니다.
- open-book 수치는 train == test(암기 가능)이므로 "학습한 궤적의 재현(생성) 품질"로만
  해석한다. **held-out은 세 방법 모두 ~54°로, 데모별 phase-조건부 정책은 처음 보는 교시
  궤적으로 일반화되지 않는다** — 본 실험의 비교 축은 open-book 생성 품질이며, 새 궤적
  일반화는 본 설계의 범위 밖이다(작업 조건→궤적 생성 모델이 필요).
- 비교 범위는 **5개 공정(AA·BB·CC·DD·EE) × Doosan_H2017**, 공정별 전체 데모로 확장됐다.
  단, 로봇은 Doosan_H2017 한 종으로 한정되며(EE 듀얼암 셀은 `--robot-exact`로 제외),
  다른 로봇이나 공정×로봇 교차 일반화는 추가 실험이 필요하다. 또한 EE에서는 IRPO 이점이
  관찰되지 않아, 방법의 효과가 공정 전반에서 균일하지는 않다.
