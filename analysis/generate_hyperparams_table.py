#!/usr/bin/env python
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
하이퍼파라미터 표 자동 생성 도구

논문/리포트용 하이퍼파라미터 비교 표를 자동 생성합니다.

출력 형식:
- Markdown 표
- LaTeX 표
- CSV

사용법:
    python analysis/generate_hyperparams_table.py
    python analysis/generate_hyperparams_table.py --log_dir logs
    python analysis/generate_hyperparams_table.py --format latex --output results/hyperparams.tex
"""

import argparse
import os
import yaml
from pathlib import Path
from typing import Dict, List, Optional, Any
from collections import OrderedDict


def load_yaml_config(yaml_path: str) -> Dict:
    """YAML 설정 파일 로드"""
    try:
        with open(yaml_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except Exception as e:
        print(f"[Warning] Failed to load {yaml_path}: {e}")
        return {}


def find_experiment_configs(log_dir: str) -> Dict[str, Dict[str, str]]:
    """실험 설정 파일 찾기"""
    experiments = {}
    log_path = Path(log_dir)

    for params_dir in log_path.rglob("params"):
        if params_dir.is_dir():
            exp_dir = params_dir.parent
            exp_name = f"{exp_dir.parent.name}/{exp_dir.name}"

            agent_yaml = params_dir / "agent.yaml"
            env_yaml = params_dir / "env.yaml"

            if agent_yaml.exists() and env_yaml.exists():
                experiments[exp_name] = {
                    'agent': str(agent_yaml),
                    'env': str(env_yaml),
                    'dir': str(exp_dir),
                }

    return experiments


def extract_key_hyperparams(agent_config: Dict, env_config: Dict) -> OrderedDict:
    """핵심 하이퍼파라미터 추출"""

    params = OrderedDict()

    # 기본 설정
    params['Algorithm'] = agent_config.get('algorithm', {}).get('class_name', 'N/A')
    params['Seed'] = agent_config.get('seed', 'N/A')

    # 환경 설정
    params['Num Envs'] = env_config.get('scene', {}).get('num_envs', 'N/A')
    params['Episode Length (s)'] = env_config.get('episode_length_s', 'N/A')
    params['Decimation'] = env_config.get('decimation', 'N/A')
    params['Sim dt'] = env_config.get('sim', {}).get('dt', 'N/A')

    # 학습 설정
    params['Num Steps/Env'] = agent_config.get('num_steps_per_env', 'N/A')
    params['Max Iterations'] = agent_config.get('max_iterations', 'N/A')

    # 정책 네트워크
    policy = agent_config.get('policy', {})
    actor_dims = policy.get('actor_hidden_dims', [])
    critic_dims = policy.get('critic_hidden_dims', [])
    params['Actor Network'] = str(actor_dims) if actor_dims else 'N/A'
    params['Critic Network'] = str(critic_dims) if critic_dims else 'N/A'
    params['Activation'] = policy.get('activation', 'N/A')
    params['Init Noise Std'] = policy.get('init_noise_std', 'N/A')

    # 알고리즘 설정
    algorithm = agent_config.get('algorithm', {})
    params['Learning Rate'] = algorithm.get('learning_rate', 'N/A')
    params['Gamma'] = algorithm.get('gamma', 'N/A')
    params['Lambda (GAE)'] = algorithm.get('lam', 'N/A')
    params['Entropy Coef'] = algorithm.get('entropy_coef', 'N/A')
    params['Clip Param'] = algorithm.get('clip_param', 'N/A')
    params['Num Epochs'] = algorithm.get('num_learning_epochs', 'N/A')
    params['Num Mini-batches'] = algorithm.get('num_mini_batches', 'N/A')
    params['Max Grad Norm'] = algorithm.get('max_grad_norm', 'N/A')
    params['Value Loss Coef'] = algorithm.get('value_loss_coef', 'N/A')
    params['Desired KL'] = algorithm.get('desired_kl', 'N/A')
    params['LR Schedule'] = algorithm.get('schedule', 'N/A')

    # 보상 가중치
    rewards = env_config.get('rewards', {})
    for reward_name, reward_config in rewards.items():
        if isinstance(reward_config, dict) and 'weight' in reward_config:
            weight = reward_config['weight']
            if weight != 0:
                params[f'Reward: {reward_name}'] = weight

    return params


def format_value(value: Any) -> str:
    """값 포맷팅"""
    if isinstance(value, float):
        if abs(value) < 0.001 and value != 0:
            return f"{value:.2e}"
        elif abs(value) < 1:
            return f"{value:.4f}"
        else:
            return f"{value:.2f}"
    elif isinstance(value, list):
        return str(value)
    else:
        return str(value)


def generate_markdown_table(experiments: Dict[str, OrderedDict], output_path: Optional[str] = None) -> str:
    """Markdown 표 생성"""

    if not experiments:
        return "No experiments found."

    # 모든 파라미터 키 수집
    all_keys = set()
    for params in experiments.values():
        all_keys.update(params.keys())

    # 정렬
    sorted_keys = sorted(all_keys)

    # 표 생성
    exp_names = list(experiments.keys())

    lines = []
    lines.append("# Hyperparameters Comparison\n")

    # 헤더
    header = "| Parameter | " + " | ".join([name.split('/')[-1] for name in exp_names]) + " |"
    separator = "|" + "---|" * (len(exp_names) + 1)

    lines.append(header)
    lines.append(separator)

    # 데이터
    for key in sorted_keys:
        row = f"| {key} |"
        for exp_name in exp_names:
            value = experiments[exp_name].get(key, 'N/A')
            row += f" {format_value(value)} |"
        lines.append(row)

    table = "\n".join(lines)

    if output_path:
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(table)
        print(f"[저장됨] {output_path}")

    return table


def generate_latex_table(experiments: Dict[str, OrderedDict], output_path: Optional[str] = None) -> str:
    """LaTeX 표 생성"""

    if not experiments:
        return "% No experiments found."

    # 핵심 파라미터만 선택
    key_params = [
        'Algorithm', 'Num Envs', 'Num Steps/Env', 'Max Iterations',
        'Actor Network', 'Learning Rate', 'Gamma', 'Lambda (GAE)',
        'Entropy Coef', 'Clip Param', 'Num Epochs', 'Num Mini-batches'
    ]

    exp_names = list(experiments.keys())
    short_names = [name.split('/')[-1][:15] for name in exp_names]

    lines = []
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    lines.append("\\caption{Hyperparameters Comparison}")
    lines.append("\\label{tab:hyperparams}")
    lines.append("\\begin{tabular}{l" + "c" * len(exp_names) + "}")
    lines.append("\\toprule")

    # 헤더
    header = "Parameter & " + " & ".join(short_names) + " \\\\"
    lines.append(header)
    lines.append("\\midrule")

    # 데이터
    for key in key_params:
        row = key.replace('_', '\\_') + " & "
        values = []
        for exp_name in exp_names:
            value = experiments[exp_name].get(key, 'N/A')
            formatted = format_value(value).replace('_', '\\_')
            values.append(formatted)
        row += " & ".join(values) + " \\\\"
        lines.append(row)

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    table = "\n".join(lines)

    if output_path:
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(table)
        print(f"[저장됨] {output_path}")

    return table


def generate_csv_table(experiments: Dict[str, OrderedDict], output_path: Optional[str] = None) -> str:
    """CSV 표 생성"""

    if not experiments:
        return ""

    all_keys = set()
    for params in experiments.values():
        all_keys.update(params.keys())
    sorted_keys = sorted(all_keys)

    exp_names = list(experiments.keys())

    lines = []

    # 헤더
    header = "Parameter," + ",".join([name.split('/')[-1] for name in exp_names])
    lines.append(header)

    # 데이터
    for key in sorted_keys:
        row = f'"{key}",'
        values = []
        for exp_name in exp_names:
            value = experiments[exp_name].get(key, 'N/A')
            values.append(f'"{format_value(value)}"')
        row += ",".join(values)
        lines.append(row)

    table = "\n".join(lines)

    if output_path:
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(table)
        print(f"[저장됨] {output_path}")

    return table


def main():
    parser = argparse.ArgumentParser(description="하이퍼파라미터 표 생성")
    parser.add_argument("--log_dir", default="logs", help="로그 디렉토리")
    parser.add_argument("--format", choices=["markdown", "latex", "csv", "all"], default="markdown", help="출력 형식")
    parser.add_argument("--output", help="출력 파일 경로")
    parser.add_argument("--experiments", nargs="+", help="특정 실험만 포함")

    args = parser.parse_args()

    print(f"\n{'='*60}")
    print("하이퍼파라미터 표 생성")
    print(f"{'='*60}\n")

    # 실험 찾기
    exp_configs = find_experiment_configs(args.log_dir)

    if not exp_configs:
        print(f"[Error] No experiments found in {args.log_dir}")
        return

    print(f"발견된 실험 ({len(exp_configs)}개):")
    for exp_name in exp_configs:
        print(f"  - {exp_name}")
    print()

    # 필터링
    if args.experiments:
        filtered = {}
        for exp_name, config in exp_configs.items():
            if any(name in exp_name for name in args.experiments):
                filtered[exp_name] = config
        exp_configs = filtered

    # 하이퍼파라미터 추출
    experiments = {}
    for exp_name, config_paths in exp_configs.items():
        agent_config = load_yaml_config(config_paths['agent'])
        env_config = load_yaml_config(config_paths['env'])

        if agent_config and env_config:
            experiments[exp_name] = extract_key_hyperparams(agent_config, env_config)

    if not experiments:
        print("[Error] No valid configurations found")
        return

    # 표 생성
    if args.format == "markdown" or args.format == "all":
        output = args.output or "results/hyperparams.md"
        table = generate_markdown_table(experiments, output if args.format != "all" else output)
        if args.format == "all":
            generate_markdown_table(experiments, output)
        print("\n[Markdown Table]")
        print(table)

    if args.format == "latex" or args.format == "all":
        output = args.output or "results/hyperparams.tex"
        if args.format == "all":
            output = "results/hyperparams.tex"
        table = generate_latex_table(experiments, output)
        if args.format == "latex":
            print("\n[LaTeX Table]")
            print(table)

    if args.format == "csv" or args.format == "all":
        output = args.output or "results/hyperparams.csv"
        if args.format == "all":
            output = "results/hyperparams.csv"
        table = generate_csv_table(experiments, output)
        if args.format == "csv":
            print("\n[CSV Table]")
            print(table)


if __name__ == "__main__":
    main()
