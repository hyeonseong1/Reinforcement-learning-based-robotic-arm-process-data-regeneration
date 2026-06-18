# 순수 RL 기반 로봇 시연 데이터 생성 방식 비교

[English](README_EN.md) | 한국어

딥러닝시스템 기말 팀 프로젝트용 코드입니다. 목표는 **순수 RL 방식으로 최적 시연
trajectory와 유사한 새 시연 데이터를 생성할 때, 단순 baseline(PPO)과 개선 모델
(IRPO + SimBa)의 생성 품질 차이를 비교**하는 것입니다.

- **비교군 (baseline)**: 단순 PPO — online-only, 단일 학습 (80 updates).
- **비교군 (control)**: compute-matched PPO — baseline과 동일하되 IRPO와 같은 128 updates.
- **비교군 (improved)**: IRPO + SimBa — SimBa 네트워크(N=2 residual block) +
  **demonstration boosting 반복**(최고 self-rollout 채택 → actor 미세조정 → KL anchor
  재중심화 → 더 날카로운 보상으로 계속 학습).

핵심 주장은 "실제 공정 성공을 검증했다"가 아니라, **두 RL 방식이 생성한 closed-loop
trajectory가 원본 최적 시연 trajectory에 얼마나 가까운지(유사도)를 비교했다**는 것입니다.
원본 데모는 최적 시연의 proxy로 사용합니다.

> 이전 버전에서 비교군으로 쓰던 **privileged PID 추종기와 BC는 주 비교에서 제외**했습니다.
> PID는 매 step 원본 정답 포즈를 set-point로 받는 오라클이라 정책과 공정 비교가 어렵고,
> 본 실험은 순수 RL 생성 방식 간 비교에 집중합니다. (PID/BC/FQL은 보조 실험으로만 유지)

## 공정한 비교 설계

세 방법(baseline / matched / IRPO) 모두 **각 공정의 Training 전체 데모**(robot=Doosan_H2017)로
학습하고, 두 가지 시나리오로 채점합니다. 공정은 **AA·BB·CC·DD·EE** 5개를 각각 독립적으로
학습·평가합니다(공정별 데모 수 21/6/21/3/6, 총 57개).

| 시나리오 | 의미 | 평가 대상 |
| --- | --- | --- |
| **open-book** | 학습한 데모를 그대로 재현 (train == test) | 공정별 Training 전체 데모 |
| **held-out** | 학습 때 보지 못한 데모를 재현 (일반화) | 공정별 Validation (AA 9·BB 3·DD 3; CC·EE 없음) |

지표는 **closed-loop track MAE vs 원본 trajectory**(평균 관절 오차, 낮을수록 원본과
유사)입니다. 세 방법이 동일한 파일 집합·동일한 지표로 측정되어 직접 비교됩니다.

### 공통 학습 엔진: DeepMimic식 모션 모방 RL

세 방법은 같은 학습 엔진(`scripts/train_ppo.py`)을 공유하며, 이 엔진은 reference motion
모방 RL의 표준 레시피(DeepMimic, Peng et al., SIGGRAPH 2018)를 따릅니다.

| 구성요소 | 구현 | 근거 |
| --- | --- | --- |
| 모방 보상 | `exp(-track_err/τ)` (τ 10°→4° annealing) | 원본 궤적과의 유사도를 보상으로 직접 최적화. PPO는 자기 rollout 분포에서 학습하므로 BC의 covariate shift가 없음 |
| **절대 목표각 행동** (`--action-mode next_joint`) | 정책 출력 = 다음 목표 관절각(20°/step 클램프로 추종) | DeepMimic도 정책 출력이 PD 목표각. delta 행동은 오차가 상태로 적분되어 드리프트가 누적되지만, 절대 목표는 매 step 자기보정됨 (동일 예산 A/B: 57.5°→25.2°) |
| **phase 관측 + Fourier 인코딩** | t/T ∈ [0,1] + sin/cos(2^k·2πp), k=0..7 | ① 무기억 정책은 같은 관절 상태를 다른 시점에 재방문할 때 행동이 다의적(state aliasing). phase는 시계일 뿐 정답 포즈가 아니므로 PID식 oracle set-point와 다름. ② 스칼라 phase만으로는 MLP의 스펙트럼 편향(Tancik et al., NeurIPS 2020) 때문에 고속 동작 구간(최대 21°/step)을 못 따라감 — Fourier 인코딩으로 해소 (A/B: 11.7°→3.1°) |
| **일관된 피처 공간** | RL 상태 = 관절각+phase+작업 one-hot만 (`include_dynamics/ee=False`) | 데모 CSV의 토크/속도/가속도/EE는 운동학 env가 재현 불가능한 센서값(같은 궤적을 재생해도 EE 185mm·토크 3.7 불일치) → 두지 않아야 offline 데이터와 online rollout이 같은 분포 |
| **Reference State Initialization** | episode의 50%를 원본 궤적의 임의 시점 t₀에서 시작 (`--rsi-prob`) | 궤적 후반부 상태를 앞부분을 통과하지 않고도 즉시 학습. 나머지 50%는 평가와 같은 t=0 전체 episode로 학습 분포를 평가 분포에 고정 |
| **Early Termination** | 추종 오차 > 30°면 episode 종료 (`--et-deg`) | 발산한 상태에서 표본을 낭비하지 않고, 양(+)의 모방 보상이 끊기므로 발산 자체가 벌점이 됨 |
| **critic warm-up** | 초기 8 updates는 critic만 학습 (`--critic-warmup`) | offline→online 전환 시 무작위 초기화된 가치함수의 노이즈 advantage가 BC warm-start된 actor를 망가뜨리는 것을 방지 |
| **BC anchor floor** | KL anchor를 0이 아닌 30%까지만 annealing | 추종 보상은 거의 평탄(dense)해서 후반부 advantage 신호가 약함 — anchor가 없으면 정책이 warm-start 최적점에서 random walk로 이탈 (IRPO가 KL 정규화를 끝까지 유지하는 이유와 동일) |
| **보수적 PPO 최적화** | lr 1e-5, PPO epochs 2 (전 방법 공통) | 정책 std가 작아(탐색 1°) 같은 2048 표본을 여러 epoch 돌리면 update별 advantage 노이즈에 과적합(policy churn). 고용량 SimBa actor 기준 full budget에서 lr 1e-4: 30.4° / 3e-5: 9.5° / **1e-5: 1.3°** — 1e-5에서만 RL이 warm-start(1.9°)를 실제로 능가 |

각 구성요소는 동일 예산(1 demo, 40 updates) A/B로 검증했습니다:
delta 행동 57.5° → 절대 목표각 25.2° → 일관 피처 16.2° → critic warm-up·anchor 11.7°
→ **Fourier phase 3.1°** (BC warm-start 단독 1.9°, RL은 lr 1e-5에서 1.3°로 이를 능가 —
`result.md` ablation 표 참고).

## 설치

```bash
conda create -n robot python=3.11 -y
conda activate robot
pip install -r requirements.txt
```

`requirements.txt`에는 `numpy`, `torch`, `pybullet`이 들어 있습니다. PyBullet은 물리
시뮬레이션, 충돌 proxy, 비디오 생성에 필요합니다.

## Run all

전체 공정 스윕(권장):

```bash
sh run_all_processes.sh
```

5개 공정(AA·BB·CC·DD·EE) 각각에 대해 (1) PPO baseline(80 updates), (2) compute-matched
PPO control(128 updates), (3) IRPO+SimBa(80+2×24 updates)를 **공정별 전체 데모**로 학습하고,
끝나면 공정별 요약표를 출력합니다. 산출물은 `outputs/<공정>/<방법>/`에 저장됩니다. 로봇은
`--robot-substr Doosan_H2017 --robot-exact`로 단일 로봇만 사용합니다(EE 듀얼암 셀 제외).

공정 하나의 요약만 다시 보려면:

```bash
python scripts/summarize_results.py --root outputs/AA            # 공정 AA 비교표
python scripts/summarize_results.py --root outputs/AA --detail   # + 가장 유사/비유사 trajectory
```

> 단일 공정(AA)만 빠르게 돌리는 레거시 스크립트 `sh run.sh`(데모 3개, AA 한정)도 남아
> 있습니다. 아래 §1·§2의 개별 명령은 공정 하나를 직접 돌릴 때의 형태입니다.

## 1. Baseline: 단순 PPO (online-only)

PPO는 각 데모를 closed-loop로 재현하도록 online으로 학습하는 단순 RL baseline입니다.
안정화를 위해 actor를 BC로 초기화한 뒤(IRPO식 frozen-BC anchor를 annealing) online
PPO를 1회 돌립니다. 보상은 원본 추종 오차에 대한 `exp(-track_err/τ)`이고, 위의
DeepMimic식 구성요소(phase 관측·RSI·ET)는 baseline에도 동일하게 적용됩니다.

```bash
python scripts/train_ppo.py \
  --data-root Dataset \
  --output-dir outputs/AA/ppo_baseline \
  --split Training \
  --heldout-split Validation \
  --num-heldout 3 \
  --process AA \
  --robot-substr Doosan_H2017 --robot-exact \
  --num-demos 999 \
  --ppo-updates 80 \
  --experience-rollouts 0
```

- `--split Training` : open-book(학습/재현) 데모를 Training에서 선택 → IRPO와 동일한 파일.
- `--heldout-split Validation --num-heldout 3` : 학습한 정책을 처음 보는 Validation 데모에서
  재현해 일반화 성능을 측정 (CC·EE는 Doosan_H2017 Validation이 없어 자동 생략).
- `--robot-substr Doosan_H2017 --robot-exact` : 단일 로봇만. `--robot-exact`는 robot_key를
  정확히 일치시켜 EE 듀얼암 셀(`Doosan_H2017+Doosan_H2515`)을 제외합니다.
- `--num-demos 999` : 공정의 매칭 데모를 전부 사용(상한 없이 전체).
- `--experience-rollouts 0` : 경험 시드는 측정 결과 해로워 끕니다(아래 §2 주석 참고; 옵션은
  ablation용으로만 유지).

### PPO 산출물

- `outputs/<공정>/ppo_baseline/ppo_results.json` : open-book / held-out track MAE (그리고
  내부 BC 서브 baseline) 집계. step별 오차 프로파일(`step_err_deg`) 포함.
- `outputs/<공정>/ppo_baseline/policy.pt` : 데모별 학습 정책 번들(배포용). `simulate.py` /
  `evaluate.py`가 CSV 파일명으로 해당 데모의 정책을 선택합니다.
- (`--experience-rollouts N`을 주면 `experience.json`에 데모별 태깅된 rollout 경험을
  저장합니다 — 현재는 ablation용)

## 2. Improved: IRPO + SimBa

IRPO는 **PPO baseline과 같은 학습 엔진(`train_ppo.py`)의 strict superset**입니다.
옵션으로 다음 두 가지 IRPO 구성요소만 켭니다(따라서 성능 차이는 평가 하네스가 아니라
이 구성요소들에서만 나옵니다).

1. **SimBa actor** (`--arch simba`): RSNorm + residual block N=2 네트워크.
2. **Demonstration boosting** (`--boost-iters`): 자기 rollout 중 추종 오차가 가장 낮은
   것을 채택해 actor를 미세조정하고, KL anchor(frozen reference)를 재중심화한 뒤 더
   날카로운 보상(τ 추가 감소)으로 PPO를 계속합니다. 각 라운드는 직전 정책의 연속입니다.
   IRPO의 "점수 기준 rollout admission"이 구현되는 지점입니다.

> **경험 시드 제외 (측정 기반 결정)**: baseline PPO의 rollout 경험으로 warm-start를
> 시드하는 변형(`--seed-experience`)은 동일 예산에서 오히려 나빴습니다(같은 데모 경험만
> 써도 9.9° vs 미사용 4.6°). 경험 rollout에는 baseline의 추종 오차(~2.7°)가 들어 있어,
> 정확한 원본 demo(700행)를 노이즈 낀 데이터(7,000행)로 10:1 희석하기 때문입니다. 점수
> 필터링된 자기 데이터 채택은 boosting 라운드가 수행합니다. (옵션은 ablation용으로 유지)

```bash
python scripts/train_ppo.py \
  --data-root Dataset \
  --output-dir outputs/AA/irpo_rl \
  --method-name irpo \
  --arch simba \
  --simba-blocks 2 \
  --split Training \
  --heldout-split Validation \
  --num-heldout 3 \
  --process AA \
  --robot-substr Doosan_H2017 --robot-exact \
  --num-demos 999 \
  --ppo-updates 80 \
  --boost-iters 2 \
  --boost-updates 24 \
  --boost-rollouts 8 \
  --boost-keep 3 \
  --boost-epochs 8 \
  --experience-rollouts 0
```

(공정만 `--process BB/CC/DD/EE`로 바꾸면 다른 공정도 동일하게 학습합니다. 5개 공정 전체는
`sh run_all_processes.sh`가 위 baseline·matched·IRPO 3종을 공정마다 돌립니다.)

(이전 버전의 그룹별 반복 BC 구현 `train_irpo_grouped.py`/`train_irpo.py`는 보조
실험으로만 남아 있습니다. closed-loop 보정 신호가 없어 주 비교에서는 제외했습니다.)

### SimBa 네트워크 (`bc_robot/model.py: make_simba`)

```text
RSNorm → Linear → [ LayerNorm → Linear → ReLU → Linear → (+ residual) ] × N → LayerNorm → Linear(head)
```

- **RSNorm**: running 통계(mean/var)로 입력 정규화(학습 중 누적, 평가 시 고정).
- residual block은 pre-norm 구조(스킵 연결이 LayerNorm 이전에서 분기). 기본 `N=2`.

### IRPO 산출물

- `outputs/<공정>/irpo_rl/ppo_results.json` : open-book / held-out track MAE 집계
  (PPO baseline의 `outputs/<공정>/ppo_baseline/ppo_results.json`과 같은 포맷·같은 평가기).
- `outputs/<공정>/irpo_rl/policy.pt` : 데모별 IRPO+SimBa 정책 번들(배포용, 비디오 생성에 사용).

## 3. 평가

평가는 "실제 task 성공"이 아니라 **생성 trajectory가 원본 최적 시연 proxy와 얼마나
유사한지**(closed-loop track MAE)를 봅니다. 세 방법 모두 학습 직후 동일한 평가기
(`eval_closed_loop_env`, 같은 `RobotSceneEnv`)로 공정별 open-book(전체 데모) + held-out을
closed-loop 재현해 `ppo_results.json`에 기록합니다. 평가 rollout은 항상 원본 시작
자세·t=0에서 출발하는 결정론적(평균 행동) rollout이며, RSI/ET는 학습에만 쓰입니다.

### 결과 요약

```bash
python scripts/summarize_results.py --root outputs/AA   # 공정 하나 (방법 3종 비교)
```

해당 공정 폴더 아래의 `ppo_results.json`들을 읽어, 같은 "원본 대비 track MAE" 축으로
**(method × scenario)** 컬럼 표를 출력합니다. open-book 컬럼이 먼저, held-out이 뒤에
나란히 배치됩니다(`--root`를 생략하면 `outputs/` 전체를 스캔하므로 공정이 섞입니다 —
공정별로 `--root outputs/<공정>`을 지정하세요). `run_all_processes.sh`는 끝에서 5개 공정의
요약을 차례로 출력하고 `outputs/<공정>/similarity_summary.json`에 저장합니다.

### 평가 지표

| 지표 | 의미 |
| --- | --- |
| `track_mae` | 정책이 자기 상태로 closed-loop rollout할 때의 평균 관절 오차 (주 지표, 원본 유사도) |
| `subtask_reach` / `subtask_reach_15` | 하위작업 경계 시점에서 오차가 5°/15° 이내인 비율 |
| within tol / similarity score | `--tol-deg` 허용오차 기준 매칭 비율과 soft 유사도 점수 (summarize 출력) |

### 평가 산출물

- `outputs/<run>/eval_*/summary.json` : task metrics, 진단 지표, worst/best case.
- `outputs/<run>/eval_*/per_file_metrics.csv` : CSV별 추종 오차, 도달률, 그룹 선택 정보.

### 타당성 범위

원본 demo를 최적 시연 proxy로 사용하므로 실제 최적성/실물 grasp·place 성공을 증명하지는
않습니다. 제공 URDF의 동역학 정보가 제한적이라 PyBullet 환경도 완전한 강체 동역학 검증은
아닙니다. 결과는 **원본 proxy와 유사한 품질의 trajectory 생성 성능 비교**로 해석합니다.

## 4. 시뮬레이션 비디오

`simulate.py`는 한 CSV를 컨텍스트로 정책을 rollout하고 PyBullet 프레임을 mp4로 저장합니다.
`train_ppo.py`가 저장하는 데모별 정책 번들(`outputs/<공정>/irpo_rl/policy.pt` 등)을
`--policy`로 지정하면 CSV 파일명에 맞는 데모 정책이 자동 선택됩니다. 데모별 phase-조건부
추종 정책은 처음 보는 데모로 일반화되지 않으므로(held-out 높음), 비디오는 **학습한 Training
데모(open-book)** 로 생성합니다.

정책 rollout 한 편(예: 공정 AA의 IRPO+SimBa 정책으로 학습 데모 재현):

```bash
python scripts/simulate.py \
  --policy outputs/AA/irpo_rl/policy.pt \
  --csv "Training/01.원천데이터/TS_로봇_상태_데이터_실제환경(RB).zip/M_RB_R_AA_0011_001.csv" \
  --backend pybullet \
  --out outputs/videos/AA_irpo.csv \
  --video outputs/videos/AA_irpo.mp4 \
  --video-width 560 --video-height 440 --video-fps 20 --video-every 2 \
  --camera-distance-scale 4.2 --camera-fov 60
```

GUI 직접 재생은 `--gui --sleep 0.02`를 사용합니다. 비디오와 함께 `<name>.csv`(rollout
궤적), `<name>.metrics.json`(단일 rollout 추종 오차)이 저장됩니다. 원본 시연(ground truth)
자체를 보려면 `--policy` 대신 `--replay`를 주면 CSV 관절 궤적을 그대로 재생합니다. baseline
패널은 `--policy outputs/AA/ppo_baseline/policy.pt`로 같은 데모를 렌더링합니다.

카메라 시점은 `--camera-yaw`(방위각, 기본 45)·`--camera-pitch`(고도, 기본 -32)로 조정합니다.
장면 구조물(작업대 등)이 로봇을 가리면 `--camera-yaw`에 180을 더해 반대편에서 봅니다 —
**AA·BB 공정은 기본 시점에서 로봇이 작업대에 가려 `--camera-yaw 225`로 렌더링**했습니다
(CC·DD·EE는 기본 45).

**원본 | baseline PPO | IRPO+SimBa** 3단 비교 영상은 세 rollout을 가로로 붙여 만듭니다
(임의 N패널 지원):

```bash
python scripts/make_comparison_grid.py \
  --videos outputs/videos/AA_original.mp4 outputs/videos/AA_baseline.mp4 outputs/videos/AA_irpo.mp4 \
  --labels "Original (AA)" "Baseline PPO" "IRPO+SimBa" \
  --out outputs/videos/AA_compare.mp4
```

위 과정(공정별 대표 데모 1개로 원본·baseline·IRPO 렌더 후 3단 비교)은 5개 공정에 대해
일괄 생성했습니다. 공정별 대표 데모는 IRPO 재현 오차가 가장 낮은 데모를 골랐습니다.

### 비디오 산출물 (공정별, `<공정>` ∈ {AA, BB, CC, DD, EE})

| 파일 | 내용 |
| --- | --- |
| `outputs/videos/<공정>_original.mp4` | 원본 시연 재생 (ground truth, `--replay`) |
| `outputs/videos/<공정>_baseline.mp4` | 단순 PPO closed-loop rollout |
| `outputs/videos/<공정>_irpo.mp4` | 제안 모델(IRPO+SimBa) closed-loop rollout |
| `outputs/videos/<공정>_compare.mp4` | 위 3개를 나란히 붙인 3단 비교 영상 |

| 공정 | 대표 데모 | IRPO rollout track MAE |
| --- | --- | ---: |
| AA | M_RB_R_AA_0011_001 | 0.74° |
| BB | M_RB_R_BB_0013_003 | 0.50° |
| CC | M_RB_S_CC_0059_001 | 1.52° |
| DD | M_RB_R_DD_0021_002 | 1.14° |
| EE | M_RB_S_EE_0092_002 | 2.69° |

> 비디오의 정책 rollout은 학습된 정책의 **결정론적 평균 행동**입니다(학습 시의 가우시안
> 탐색 std는 쓰지 않음). baseline 패널에서 보이는 떨림은 샘플링 노이즈가 아니라 평균 출력
> 자체의 고주파 성분으로, 보상에 action-rate 페널티가 없어 참조 궤적 주변에서 진동해도
> 손해가 거의 없기 때문입니다. 2패널(좌우) 비교가 필요하면 기존
> `scripts/make_comparison_video.py`도 그대로 사용할 수 있습니다.

## 참고: 데이터와 표현

### 데이터 구조

```text
Training/ , Validation/
├── 01.원천데이터/
│   ├── *_로봇_상태_데이터_*(RB)*/   # 로봇 상태 시계열 CSV
│   └── *_3D_CAD_데이터_*(3D)*/      # 장면 STL 메시
└── 02.라벨링데이터/
    ├── *_로봇_상태_데이터_*/        # CSV별 라벨 JSON
    └── *_3D_CAD_데이터_*_URDF*/     # 장면 URDF
```

로봇 상태 CSV 파일명은 `M_RB_<env>_<process>_<item>_<sequence>.csv` 형식이며, 한 파일은
한 번의 공정 수행 episode입니다.

| 컬럼 | 설명 |
| --- | --- |
| `timestamp` | 타임스탬프 |
| `current_task` | 현재 하위 작업 이름 |
| `joint1~6_angle/velocity/torque/acceleration` | 6축 관절 상태 |
| `EE_x,y,z` / `EE_rx,ry,rz` | 엔드이펙터 위치와 자세 |
| `waypoint` | 핵심 경유점 표시 |
| `description` | 비고 |

공정 코드: AA(정형 반복 핸들링), BB(비전 연계 투입), CC(이동로봇 협업 이송),
DD(검사 연계 반출), EE(다중 로봇 협업).

### 상태·행동 표현

`bc_robot/data.py`의 `FeatureSpec`이 특징 구성을 결정합니다.

- 상태(기본): 관절각 6 + 관절속도 6 + 관절토크 6 + 관절가속도 6 + EE 위치 3 + EE 자세 3 +
  waypoint 플래그 1 + 현재 작업 one-hot
- 상태(RL, `train_ppo.py`): 관절각 6 + waypoint 플래그 1 + 현재 작업 one-hot + phase 1 +
  phase Fourier 16 (`include_phase`, `phase_fourier=8`; 센서 피처는 env 재현 불가로 제외)
- 행동: 기본 `delta_joint`(다음 step까지의 관절 변화량). `next_joint`, `joint_velocity`도 선택 가능.

### 6축 로봇 한정

기본적으로 6축 로봇만 사용합니다. 6축이 아닌 로봇 CSV는 제외되며, 전체를 쓰려면
`--no-six-axis-only`를 추가합니다.

## 데이터 점검

```bash
python scripts/inspect_bc_dataset.py --data-root Dataset
python scripts/inspect_bc_dataset.py --data-root Dataset --max-files 5 --max-rows-per-file 200
```

## 코드 구조

```text
bc_robot/
├── data.py        # CSV 로딩, 특징/transition 구성
├── grouping.py    # 공정·로봇 그룹화, 6축 필터
├── augment.py     # PID 데이터 증강 (보조 실험용)
├── model.py       # MLP, SimBa(make_simba), torch 헬퍼
├── safety.py      # URDF 기반 충돌·관절한계 검사
├── pybullet_env.py # IRPO/PPO용 PyBullet 환경
└── urdf.py        # URDF 탐색/PyBullet 준비

scripts/train_ppo.py          # baseline: 단순 PPO + 경험(experience.json) 생성
scripts/train_irpo.py         # 단일 그룹 IRPO 학습 (SimBa, seed-experience 지원)
scripts/train_irpo_grouped.py # 그룹별 IRPO launcher
scripts/evaluate.py           # 궤적 재현/유사도 평가 (process/robot/max-files 필터)
scripts/summarize_results.py  # open-book/held-out 유사도 비교표
scripts/simulate.py           # 단일 궤적 rollout(--replay = 원본 재생), GUI 재생, 비디오 저장
scripts/make_comparison_video.py # 원본 vs 정책 rollout 좌우(2패널) 비교 영상
scripts/make_comparison_grid.py  # 임의 N패널 비교 영상 (원본|baseline|IRPO 3단)
scripts/inspect_bc_dataset.py # 데이터 점검

run_all_processes.sh         # (루트) 5개 공정 × 3방법 전체 학습 스윕 + 공정별 요약
run.sh                       # (루트) 단일 공정 AA, 데모 3개 레거시 파이프라인
```

## 보조 실험

- `scripts/train_bc.py`, `scripts/evaluate_pid.py` : 이전 PID/BC 비교용 스크립트. 현재 주
  비교 흐름(PPO vs IRPO+SimBa)에서는 사용하지 않습니다.
- `train_fql.py`와 `fql/` : Flow Q-Learning 기반 오프라인 RL 보조 구현.
