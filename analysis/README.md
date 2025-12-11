# Terra Project - Analysis Tools

ANYmal D Locomotion RL 비교 연구를 위한 분석 도구 모음입니다.

## 빠른 시작

```bash
# 대화형 메뉴 실행
python analyze.py

# 또는 직접 명령 실행
python analyze.py curves      # 학습 곡선
python analyze.py params      # 하이퍼파라미터 표
python analyze.py tensorboard # TensorBoard 실행
python analyze.py all         # 전체 리포트 생성
```

---

## 도구 목록

### 1. 학습 곡선 비교 (`plot_learning_curves.py`)

TensorBoard 로그에서 학습 곡선을 추출하여 알고리즘별로 비교 플롯을 생성합니다.

**기능:**
- Reward, Episode Length, Loss, FPS 등 메트릭 시각화
- 이동 평균 스무딩 지원
- 여러 실험 동시 비교
- PNG 파일 저장

**사용법:**
```bash
# 기본 실행 (logs 폴더의 모든 실험)
python analysis/plot_learning_curves.py

# 특정 로그 디렉토리
python analysis/plot_learning_curves.py --log_dir logs/rsl_rl

# 특정 실험만 비교
python analysis/plot_learning_curves.py --experiments rsl_rl skrl

# 스무딩 윈도우 조정 (기본: 10)
python analysis/plot_learning_curves.py --smooth 20

# 결과 저장
python analysis/plot_learning_curves.py --save --output results/curves.png
```

**출력 예시:**
- Reward 곡선: 알고리즘별 평균 보상 추이
- Episode Length: 에피소드 길이 변화
- Loss: 정책/가치 함수 손실
- FPS: 학습 속도 (frames per second)

---

### 2. 보행 퀄리티 평가 (`evaluate_locomotion.py`)

학습된 정책의 보행 품질을 정량적으로 평가합니다.

**평가 지표:**

| 지표 | 설명 | 가중치 |
|------|------|--------|
| 속도 추종 (Velocity Tracking) | 명령 속도 추종 정확도 | 40% |
| 안정성 (Stability) | 넘어지지 않고 보행하는 비율 | 30% |
| 에너지 효율 (Energy Efficiency) | Cost of Transport | 15% |
| 보행 자연스러움 (Gait Naturalness) | 행동 부드러움, 발 공중 시간 | 15% |

**사용법:**
```bash
# 특정 체크포인트 평가
python analysis/evaluate_locomotion.py --checkpoint logs/rsl_rl/Terra-Velocity-Flat-AnymalD-v0/2024-01-01_12-00-00/model_299.pt

# 환경 및 평가 설정 변경
python analysis/evaluate_locomotion.py \
    --task Terra-Velocity-Flat-AnymalD-Play-v0 \
    --checkpoint logs/.../model.pt \
    --num_envs 100 \
    --num_steps 1000

# 결과 JSON 저장
python analysis/evaluate_locomotion.py \
    --checkpoint logs/.../model.pt \
    --save results/metrics.json
```

**출력 리포트:**
```
============================================================
보행 퀄리티 평가 리포트
============================================================

[ 속도 추종 (Velocity Tracking) ]
  선속도 추종 오차: 0.0523 m/s
  각속도 추종 오차: 0.0312 rad/s
  점수: 85.2/100

[ 안정성 (Stability) ]
  생존율: 92.5%
  점수: 92.5/100

...

============================================================
종합 점수: 78.3/100
============================================================
```

---

### 3. 하이퍼파라미터 표 생성 (`generate_hyperparams_table.py`)

실험별 하이퍼파라미터를 자동으로 추출하여 비교 표를 생성합니다.

**출력 형식:**
- Markdown (논문/README용)
- LaTeX (학술 논문용)
- CSV (스프레드시트 분석용)

**사용법:**
```bash
# Markdown 표 (기본)
python analysis/generate_hyperparams_table.py

# LaTeX 표
python analysis/generate_hyperparams_table.py --format latex

# CSV 파일
python analysis/generate_hyperparams_table.py --format csv

# 모든 형식 생성
python analysis/generate_hyperparams_table.py --format all

# 출력 경로 지정
python analysis/generate_hyperparams_table.py --format markdown --output results/hyperparams.md

# 특정 실험만 포함
python analysis/generate_hyperparams_table.py --experiments rsl_rl skrl
```

**추출되는 하이퍼파라미터:**
- Algorithm, Seed
- Num Envs, Episode Length, Decimation
- Actor/Critic Network 구조
- Learning Rate, Gamma, Lambda (GAE)
- Entropy Coef, Clip Param
- Num Epochs, Num Mini-batches
- Reward 가중치

---

### 4. 통합 분석 도구 (`analyze.py`)

모든 분석 기능을 통합한 편의 도구입니다.

**대화형 메뉴:**
```bash
python analyze.py
```

```
╔══════════════════════════════════════════════════════════════╗
║            Terra Project - 분석 도구                         ║
╠══════════════════════════════════════════════════════════════╣
║  [분석 도구]                                                 ║
║    1. 학습 곡선 비교 (Learning Curves)                       ║
║    2. 하이퍼파라미터 표 생성 (Markdown)                      ║
║    3. 하이퍼파라미터 표 생성 (LaTeX)                         ║
║    4. 하이퍼파라미터 표 생성 (CSV)                           ║
║    5. TensorBoard 실행                                       ║
║                                                              ║
║  [전체 리포트]                                               ║
║    10. 전체 분석 리포트 생성                                 ║
╚══════════════════════════════════════════════════════════════╝
```

**CLI 명령:**
```bash
# 학습 곡선
python analyze.py curves
python analyze.py curves --experiments rsl_rl skrl --output results/curves.png

# 하이퍼파라미터 표
python analyze.py params
python analyze.py params --format latex --output results/params.tex

# TensorBoard 실행
python analyze.py tensorboard

# 전체 리포트 생성
python analyze.py all
```

---

## 로그 디렉토리 구조

분석 도구는 다음 구조의 로그를 자동 탐색합니다:

```
logs/
├── rsl_rl/
│   └── Terra-Velocity-Flat-AnymalD-v0/
│       └── 2024-01-01_12-00-00/
│           ├── events.out.tfevents.*     # TensorBoard 로그
│           ├── params/
│           │   ├── agent.yaml            # 에이전트 하이퍼파라미터
│           │   └── env.yaml              # 환경 설정
│           └── model_*.pt                # 체크포인트
├── skrl/
│   └── ...
└── sb3/
    └── ...
```

---

## 결과 출력 위치

```
results/
├── learning_curves.png     # 학습 곡선 비교 플롯
├── hyperparams.md          # 하이퍼파라미터 표 (Markdown)
├── hyperparams.tex         # 하이퍼파라미터 표 (LaTeX)
├── hyperparams.csv         # 하이퍼파라미터 표 (CSV)
├── metrics.json            # 보행 품질 평가 결과
└── REPORT.md               # 종합 리포트
```

---

## 의존성

```bash
pip install tensorboard matplotlib numpy pyyaml
```

---

## 연구 워크플로우 예시

```bash
# 1. 여러 알고리즘 학습 실행 (각각 별도 터미널에서)
python run.py train rsl flat
python run.py train skrl flat
python run.py train skrl flat --sac
python run.py train sb flat

# 2. 학습 중 모니터링
python analyze.py tensorboard

# 3. 학습 완료 후 분석
python analyze.py all

# 4. 개별 정책 평가 (선택)
python analysis/evaluate_locomotion.py --checkpoint logs/rsl_rl/.../model_299.pt
```

---

## 문제 해결

**Q: TensorBoard 데이터를 찾을 수 없습니다**
```
[Error] No experiments found in logs
```
- logs 폴더에 학습 로그가 있는지 확인하세요
- `--log_dir` 옵션으로 올바른 경로를 지정하세요

**Q: 하이퍼파라미터를 추출할 수 없습니다**
- `logs/.../params/agent.yaml`과 `env.yaml` 파일이 있는지 확인하세요
- SKRL, RSL-RL은 학습 시작 시 자동으로 params 폴더를 생성합니다

**Q: 보행 평가에서 오류가 발생합니다**
- Isaac Lab 환경이 올바르게 설정되었는지 확인하세요
- `--headless` 옵션이 기본값(True)입니다
