#!/usr/bin/env python
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
학습 곡선 비교 플롯 도구

사용법:
    python analysis/plot_learning_curves.py
    python analysis/plot_learning_curves.py --log_dir logs/rsl_rl
    python analysis/plot_learning_curves.py --experiments exp1 exp2 exp3
    python analysis/plot_learning_curves.py --save --output results/learning_curves.png
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

try:
    from tensorboard.backend.event_processing import event_accumulator
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False
    print("[Warning] tensorboard not installed. Install with: pip install tensorboard")


# 스타일 설정
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
ALGORITHM_NAMES = {
    'rsl_rl': 'RSL-RL PPO',
    'skrl': 'SKRL',
    'sb3': 'SB3 PPO',
}


def find_tfevents_files(log_dir: str) -> Dict[str, List[str]]:
    """로그 디렉토리에서 TensorBoard 이벤트 파일 찾기"""
    experiments = {}
    log_path = Path(log_dir)

    for tfevents_file in log_path.rglob("events.out.tfevents.*"):
        exp_dir = tfevents_file.parent
        exp_name = f"{exp_dir.parent.name}/{exp_dir.name}"

        if exp_name not in experiments:
            experiments[exp_name] = []
        experiments[exp_name].append(str(tfevents_file))

    return experiments


def load_tensorboard_data(tfevents_path: str, tags: List[str]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """TensorBoard 이벤트 파일에서 데이터 로드"""
    if not HAS_TENSORBOARD:
        return {}

    ea = event_accumulator.EventAccumulator(tfevents_path)
    ea.Reload()

    data = {}
    available_tags = ea.Tags().get('scalars', [])

    for tag in tags:
        # 태그 매칭 (부분 매칭 지원)
        matched_tags = [t for t in available_tags if tag.lower() in t.lower()]

        for matched_tag in matched_tags:
            try:
                events = ea.Scalars(matched_tag)
                steps = np.array([e.step for e in events])
                values = np.array([e.value for e in events])
                data[matched_tag] = (steps, values)
            except Exception as e:
                print(f"[Warning] Failed to load {matched_tag}: {e}")

    return data


def smooth_data(values: np.ndarray, window: int = 10) -> np.ndarray:
    """이동 평균으로 데이터 스무딩"""
    if len(values) < window:
        return values
    return np.convolve(values, np.ones(window)/window, mode='valid')


def plot_learning_curves(
    experiments: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]],
    metrics: List[str] = None,
    smooth_window: int = 10,
    figsize: Tuple[int, int] = (14, 10),
    title: str = "Learning Curves Comparison",
    save_path: Optional[str] = None
):
    """학습 곡선 비교 플롯"""

    if metrics is None:
        metrics = ['reward', 'episode_length', 'loss', 'fps']

    # 사용 가능한 메트릭 수집
    all_metrics = set()
    for exp_data in experiments.values():
        all_metrics.update(exp_data.keys())

    # 메트릭별 그룹핑
    metric_groups = {
        'Reward': [m for m in all_metrics if 'reward' in m.lower()],
        'Episode Length': [m for m in all_metrics if 'length' in m.lower() or 'episode' in m.lower()],
        'Loss': [m for m in all_metrics if 'loss' in m.lower()],
        'Performance': [m for m in all_metrics if 'fps' in m.lower() or 'time' in m.lower()],
    }

    # 비어있지 않은 그룹만 선택
    active_groups = {k: v for k, v in metric_groups.items() if v}
    n_groups = len(active_groups)

    if n_groups == 0:
        print("[Warning] No metrics found to plot")
        return

    fig, axes = plt.subplots(n_groups, 1, figsize=figsize, squeeze=False)
    fig.suptitle(title, fontsize=14, fontweight='bold')

    for idx, (group_name, group_metrics) in enumerate(active_groups.items()):
        ax = axes[idx, 0]

        for exp_idx, (exp_name, exp_data) in enumerate(experiments.items()):
            color = COLORS[exp_idx % len(COLORS)]

            # 해당 그룹의 첫 번째 메트릭 사용
            for metric in group_metrics:
                if metric in exp_data:
                    steps, values = exp_data[metric]

                    # 스무딩
                    if smooth_window > 1 and len(values) > smooth_window:
                        smoothed_values = smooth_data(values, smooth_window)
                        smoothed_steps = steps[:len(smoothed_values)]

                        # 원본 (투명하게)
                        ax.plot(steps, values, color=color, alpha=0.2, linewidth=0.5)
                        # 스무딩된 곡선
                        ax.plot(smoothed_steps, smoothed_values, color=color,
                               label=f"{exp_name}", linewidth=2)
                    else:
                        ax.plot(steps, values, color=color, label=f"{exp_name}", linewidth=2)
                    break

        ax.set_xlabel('Iteration')
        ax.set_ylabel(group_name)
        ax.set_title(group_name)
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[저장됨] {save_path}")

    plt.show()


def compare_experiments(
    log_dir: str = "logs",
    experiment_names: List[str] = None,
    smooth_window: int = 10,
    save_path: Optional[str] = None
):
    """실험들 비교"""

    print(f"\n{'='*60}")
    print("학습 곡선 비교 분석")
    print(f"{'='*60}\n")

    # 실험 찾기
    all_experiments = find_tfevents_files(log_dir)

    if not all_experiments:
        print(f"[Error] No experiments found in {log_dir}")
        return

    print(f"발견된 실험 ({len(all_experiments)}개):")
    for exp_name in all_experiments:
        print(f"  - {exp_name}")
    print()

    # 필터링
    if experiment_names:
        filtered = {}
        for exp_name, files in all_experiments.items():
            if any(name in exp_name for name in experiment_names):
                filtered[exp_name] = files
        all_experiments = filtered

    if not all_experiments:
        print("[Error] No matching experiments found")
        return

    # 데이터 로드
    tags = ['reward', 'length', 'loss', 'fps', 'Episode', 'Loss', 'Perf']
    experiments_data = {}

    for exp_name, tfevents_files in all_experiments.items():
        for tfevents_file in tfevents_files:
            data = load_tensorboard_data(tfevents_file, tags)
            if data:
                experiments_data[exp_name] = data
                break

    if not experiments_data:
        print("[Error] No data loaded from experiments")
        return

    print(f"로드된 실험 ({len(experiments_data)}개):")
    for exp_name, data in experiments_data.items():
        print(f"  - {exp_name}: {len(data)} metrics")
    print()

    # 플롯
    plot_learning_curves(
        experiments_data,
        smooth_window=smooth_window,
        title="ANYmal D Locomotion - RL Algorithm Comparison",
        save_path=save_path
    )


def main():
    parser = argparse.ArgumentParser(description="학습 곡선 비교 플롯")
    parser.add_argument("--log_dir", default="logs", help="로그 디렉토리")
    parser.add_argument("--experiments", nargs="+", help="비교할 실험 이름 (부분 매칭)")
    parser.add_argument("--smooth", type=int, default=10, help="스무딩 윈도우 크기")
    parser.add_argument("--save", action="store_true", help="플롯 저장")
    parser.add_argument("--output", default="results/learning_curves.png", help="저장 경로")

    args = parser.parse_args()

    save_path = args.output if args.save else None

    compare_experiments(
        log_dir=args.log_dir,
        experiment_names=args.experiments,
        smooth_window=args.smooth,
        save_path=save_path
    )


if __name__ == "__main__":
    main()
