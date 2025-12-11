# Terra Project - Ubuntu Setup Guide

Ubuntu 환경에서 Terra 프로젝트를 실행하기 위한 가이드입니다.

## Prerequisites

- Ubuntu 20.04 / 22.04
- NVIDIA GPU (RTX 30xx 이상 권장)
- NVIDIA Driver 525+
- Isaac Sim 4.0+ / Isaac Lab 설치 완료

## 1. Isaac Lab 환경 확인

```bash
# Isaac Lab 디렉토리로 이동
cd ~/isaac-lab  # 또는 설치된 경로

# conda 환경 확인
conda env list

# Isaac Lab 환경 활성화
conda activate env_isaaclab

# Isaac Lab 설치 확인
python -c "import isaaclab; print(isaaclab.__version__)"
```

## 2. Terra 프로젝트 클론

```bash
# 프로젝트 클론
cd ~/isaac-lab
git clone <repository-url> terra

# 또는 기존 Windows에서 복사한 경우
# scp -r user@windows-pc:/path/to/terra ~/isaac-lab/terra
```

## 3. Terra 패키지 설치

```bash
# Isaac Lab 환경 활성화
conda activate env_isaaclab

# terra 디렉토리로 이동
cd ~/isaac-lab/terra

# 패키지 설치 (editable mode)
pip install -e source/terra

# 설치 확인
python -c "import terra; print('Terra installed successfully')"
```

## 4. 환경 등록 확인

```bash
# 등록된 환경 목록 확인
python scripts/list_envs.py

# 예상 출력:
# - Terra-Velocity-Flat-AnymalD-v0
# - Terra-Velocity-Rough-AnymalD-v0
# - Terra-Velocity-Flat-AnymalD-Play-v0
# - Terra-Velocity-Rough-AnymalD-Play-v0
```

## 5. 의존성 설치 (분석 도구용)

```bash
pip install tensorboard matplotlib pyyaml
```

## 6. 실행

### 대화형 메뉴

```bash
cd ~/isaac-lab/terra
python run.py
```

### CLI 명령어

```bash
# 학습
python run.py train rsl flat      # RSL-RL PPO (Flat)
python run.py train rsl rough     # RSL-RL PPO (Rough)
python run.py train skrl flat     # SKRL PPO (Flat)
python run.py train skrl flat --sac  # SKRL SAC (Flat)
python run.py train sb flat       # SB3 PPO (Flat)

# 평가 (GUI)
python run.py play rsl flat

# Headless 학습 (서버 환경)
python run.py train rsl flat --headless

# 환경 개수 조정 (GPU 메모리에 따라)
python run.py train rsl flat --num_envs 4096
```

### 직접 스크립트 실행

```bash
# RSL-RL
python scripts/rsl_rl/train.py --task Terra-Velocity-Flat-AnymalD-v0 --headless

# SKRL
python scripts/skrl/train.py --task Terra-Velocity-Flat-AnymalD-v0 --headless

# SB3
python scripts/sb3/train.py --task Terra-Velocity-Flat-AnymalD-v0 --headless
```

## 7. 분석 도구

```bash
# 대화형 분석 메뉴
python analyze.py

# 학습 곡선 비교
python analyze.py curves

# TensorBoard
python analyze.py tensorboard
# 브라우저에서 http://localhost:6006 접속

# 하이퍼파라미터 표
python analyze.py params --format all

# 전체 리포트
python analyze.py all
```

## 8. 서버 환경 (Headless) 실행

GUI 없는 서버에서 실행하는 경우:

```bash
# DISPLAY 환경변수 설정 불필요 (headless 모드)
python run.py train rsl flat --headless

# 또는 직접 실행
python scripts/rsl_rl/train.py \
    --task Terra-Velocity-Flat-AnymalD-v0 \
    --headless \
    --num_envs 4096
```

### Screen/tmux 사용 (장시간 학습)

```bash
# screen 세션 생성
screen -S terra_train

# 학습 실행
conda activate env_isaaclab
cd ~/isaac-lab/terra
python run.py train rsl flat --headless

# 세션 분리: Ctrl+A, D
# 세션 재접속: screen -r terra_train
```

## 9. GPU 설정

### 단일 GPU

```bash
# 특정 GPU 사용
CUDA_VISIBLE_DEVICES=0 python run.py train rsl flat
```

### GPU 메모리 최적화

GPU 메모리에 따른 권장 설정:

| GPU | VRAM | num_envs | mini_batches |
|-----|------|----------|--------------|
| RTX 3060 | 12GB | 2048 | 8 |
| RTX 3080 | 10GB | 2048 | 8 |
| RTX 3090 | 24GB | 4096-8192 | 4 |
| RTX 4090 | 24GB | 8192 | 4 |
| A100 | 40GB | 8192-16384 | 4 |

```bash
# 예: RTX 3090
python run.py train rsl flat --num_envs 8192
```

## 10. 문제 해결

### ImportError: No module named 'terra'

```bash
# terra 패키지 재설치
cd ~/isaac-lab/terra
pip install -e source/terra
```

### CUDA out of memory

```bash
# num_envs 줄이기
python run.py train rsl flat --num_envs 1024
```

### Display 관련 오류 (서버 환경)

```bash
# headless 모드 사용
python run.py train rsl flat --headless
```

### Isaac Sim 라이센스 오류

```bash
# Nucleus 서버 연결 확인
# Isaac Sim Launcher에서 라이센스 확인
```

### Permission denied (logs 폴더)

```bash
chmod -R 755 ~/isaac-lab/terra/logs
```

## 11. 디렉토리 구조

```
terra/
├── run.py                 # 통합 실행 스크립트
├── analyze.py             # 분석 도구
├── SETUP_UBUNTU.md        # 이 문서
├── scripts/
│   ├── rsl_rl/           # RSL-RL 스크립트
│   ├── skrl/             # SKRL 스크립트
│   └── sb3/              # SB3 스크립트
├── source/terra/         # 패키지 소스
│   └── terra/
│       └── tasks/        # 환경 정의
├── analysis/             # 분석 도구
├── logs/                 # 학습 로그 (자동 생성)
└── results/              # 분석 결과 (자동 생성)
```

## 12. Windows ↔ Ubuntu 동기화

### rsync로 로그 동기화

```bash
# Windows → Ubuntu (로그 가져오기)
rsync -avz user@windows-pc:/c/isaac-lab/terra/logs/ ~/isaac-lab/terra/logs/

# Ubuntu → Windows (로그 보내기)
rsync -avz ~/isaac-lab/terra/logs/ user@windows-pc:/c/isaac-lab/terra/logs/
```

### Git으로 코드 동기화

```bash
# Ubuntu에서
cd ~/isaac-lab/terra
git pull origin main

# 학습 후 결과 푸시 (선택)
git add logs/  # 주의: 대용량 파일
git commit -m "Add training results"
git push
```
