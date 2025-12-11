#!/usr/bin/env python
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Terra Project Runner - 연구용 실행 스크립트

사용법:
    python run.py                    # 대화형 메뉴
    python run.py train rsl flat     # 직접 실행
    python run.py train skrl rough --sac
    python run.py play rsl flat
    python run.py test flat
"""

import subprocess
import sys
import argparse
from pathlib import Path

# 프로젝트 루트 경로
PROJECT_ROOT = Path(__file__).parent

# 라이브러리 별칭
LIBRARY_ALIASES = {
    "rsl": "rsl_rl",
    "rsl_rl": "rsl_rl",
    "skrl": "skrl",
    "sb": "sb3",
    "sb3": "sb3",
}

# 환경 설정
ENVS = {
    "flat": {
        "train": "Terra-Velocity-Flat-AnymalD-v0",
        "play": "Terra-Velocity-Flat-AnymalD-Play-v0",
    },
    "rough": {
        "train": "Terra-Velocity-Rough-AnymalD-v0",
        "play": "Terra-Velocity-Rough-AnymalD-Play-v0",
    },
}

# 기본 설정
DEFAULT_NUM_ENVS_TRAIN = 4096
DEFAULT_NUM_ENVS_PLAY = 50
DEFAULT_NUM_ENVS_TEST = 16


def run_command(cmd: list, description: str = ""):
    """명령어 실행"""
    print(f"\n{'='*60}")
    print(f"[실행] {description}")
    print(f"{'='*60}")
    print(f"$ {' '.join(cmd)}\n")

    try:
        subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    except subprocess.CalledProcessError as e:
        print(f"\n[에러] 명령 실행 실패: {e}")
        return False
    except KeyboardInterrupt:
        print("\n[중단] 사용자에 의해 중단됨")
        return False
    return True


def train(library: str, terrain: str, algorithm: str = "ppo", headless: bool = True, num_envs: int = None):
    """학습 실행"""
    env_id = ENVS[terrain]["train"]
    num_envs = num_envs or DEFAULT_NUM_ENVS_TRAIN

    cmd = ["python", f"scripts/{library}/train.py", "--task", env_id, "--num_envs", str(num_envs)]

    if headless:
        cmd.append("--headless")

    # SAC의 경우 agent 설정 추가 (skrl만 지원)
    if algorithm == "sac" and library == "skrl":
        cmd.extend(["--agent", f"skrl_{terrain}_sac_cfg"])

    description = f"{library.upper()} {algorithm.upper()} - {terrain.upper()} 학습"
    return run_command(cmd, description)


def play(library: str, terrain: str, checkpoint: str = None, num_envs: int = None):
    """평가 실행"""
    env_id = ENVS[terrain]["play"]
    num_envs = num_envs or DEFAULT_NUM_ENVS_PLAY

    cmd = ["python", f"scripts/{library}/play.py", "--task", env_id, "--num_envs", str(num_envs)]

    if checkpoint:
        cmd.extend(["--checkpoint", checkpoint])

    description = f"{library.upper()} - {terrain.upper()} 평가"
    return run_command(cmd, description)


def test_env(terrain: str, agent_type: str = "zero", num_envs: int = None):
    """환경 테스트"""
    env_id = ENVS[terrain]["train"]
    num_envs = num_envs or DEFAULT_NUM_ENVS_TEST

    script = "zero_agent.py" if agent_type == "zero" else "random_agent.py"
    cmd = ["python", f"scripts/{script}", "--task", env_id, "--num_envs", str(num_envs)]

    description = f"{terrain.upper()} 환경 테스트 ({agent_type} agent)"
    return run_command(cmd, description)


def list_envs():
    """환경 목록 출력"""
    cmd = ["python", "scripts/list_envs.py"]
    return run_command(cmd, "등록된 환경 목록")


def print_menu():
    """메뉴 출력"""
    print("""
╔══════════════════════════════════════════════════════════════╗
║            Terra Project - ANYmal D Locomotion               ║
║                  RL Algorithm Comparison                     ║
╠══════════════════════════════════════════════════════════════╣
║  [학습 - Train]                                              ║
║    1. RSL-RL PPO  - Flat                                     ║
║    2. RSL-RL PPO  - Rough                                    ║
║    3. SKRL PPO    - Flat                                     ║
║    4. SKRL PPO    - Rough                                    ║
║    5. SKRL SAC    - Flat                                     ║
║    6. SKRL SAC    - Rough                                    ║
║    7. SB3 PPO     - Flat                                     ║
║    8. SB3 PPO     - Rough                                    ║
║                                                              ║
║  [평가 - Play]                                               ║
║    11. RSL-RL     - Flat                                     ║
║    12. RSL-RL     - Rough                                    ║
║    13. SKRL       - Flat                                     ║
║    14. SKRL       - Rough                                    ║
║    15. SB3        - Flat                                     ║
║    16. SB3        - Rough                                    ║
║                                                              ║
║  [테스트 - Test]                                             ║
║    21. Zero Agent  - Flat                                    ║
║    22. Zero Agent  - Rough                                   ║
║    23. Random Agent - Flat                                   ║
║    24. Random Agent - Rough                                  ║
║                                                              ║
║  [기타]                                                      ║
║    30. 환경 목록 보기                                        ║
║    0.  종료                                                  ║
╚══════════════════════════════════════════════════════════════╝
""")


def interactive_mode():
    """대화형 모드"""
    while True:
        print_menu()
        choice = input("선택 (번호 입력): ").strip()

        # 학습
        if choice == "1":
            train("rsl_rl", "flat")
        elif choice == "2":
            train("rsl_rl", "rough")
        elif choice == "3":
            train("skrl", "flat")
        elif choice == "4":
            train("skrl", "rough")
        elif choice == "5":
            train("skrl", "flat", "sac")
        elif choice == "6":
            train("skrl", "rough", "sac")
        elif choice == "7":
            train("sb3", "flat")
        elif choice == "8":
            train("sb3", "rough")

        # 평가
        elif choice == "11":
            play("rsl_rl", "flat")
        elif choice == "12":
            play("rsl_rl", "rough")
        elif choice == "13":
            play("skrl", "flat")
        elif choice == "14":
            play("skrl", "rough")
        elif choice == "15":
            play("sb3", "flat")
        elif choice == "16":
            play("sb3", "rough")

        # 테스트
        elif choice == "21":
            test_env("flat", "zero")
        elif choice == "22":
            test_env("rough", "zero")
        elif choice == "23":
            test_env("flat", "random")
        elif choice == "24":
            test_env("rough", "random")

        # 기타
        elif choice == "30":
            list_envs()
        elif choice == "0":
            print("종료합니다.")
            break
        else:
            print("[!] 잘못된 선택입니다.")

        input("\n[Enter] 계속...")


def main():
    parser = argparse.ArgumentParser(
        description="Terra Project Runner - ANYmal D Locomotion RL 비교 연구",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
예시:
  python run.py                              # 대화형 메뉴
  python run.py train rsl_rl flat            # RSL-RL PPO flat 학습
  python run.py train skrl rough             # SKRL PPO rough 학습
  python run.py train skrl flat --sac        # SKRL SAC flat 학습
  python run.py play rsl_rl flat             # RSL-RL flat 평가
  python run.py test flat                    # Flat 환경 테스트
  python run.py test rough --random          # Rough 환경 랜덤 에이전트 테스트
  python run.py list                         # 환경 목록
        """
    )

    subparsers = parser.add_subparsers(dest="command")

    # train 명령
    train_parser = subparsers.add_parser("train", help="학습 실행")
    train_parser.add_argument("library", choices=["rsl", "rsl_rl", "skrl", "sb", "sb3"], help="RL 라이브러리 (rsl, skrl, sb)")
    train_parser.add_argument("terrain", choices=["flat", "rough"], help="지형 타입")
    train_parser.add_argument("--sac", action="store_true", help="SAC 알고리즘 사용 (skrl만)")
    train_parser.add_argument("--gui", action="store_true", help="GUI 모드 (headless 비활성화)")
    train_parser.add_argument("--num_envs", type=int, help="환경 개수")

    # play 명령
    play_parser = subparsers.add_parser("play", help="평가 실행")
    play_parser.add_argument("library", choices=["rsl", "rsl_rl", "skrl", "sb", "sb3"], help="RL 라이브러리 (rsl, skrl, sb)")
    play_parser.add_argument("terrain", choices=["flat", "rough"], help="지형 타입")
    play_parser.add_argument("--checkpoint", "-c", help="체크포인트 경로")
    play_parser.add_argument("--num_envs", type=int, help="환경 개수")

    # test 명령
    test_parser = subparsers.add_parser("test", help="환경 테스트")
    test_parser.add_argument("terrain", choices=["flat", "rough"], help="지형 타입")
    test_parser.add_argument("--random", action="store_true", help="랜덤 에이전트 사용")
    test_parser.add_argument("--num_envs", type=int, help="환경 개수")

    # list 명령
    subparsers.add_parser("list", help="환경 목록 보기")

    args = parser.parse_args()

    if args.command is None:
        interactive_mode()
    elif args.command == "train":
        library = LIBRARY_ALIASES.get(args.library, args.library)
        algorithm = "sac" if args.sac else "ppo"
        train(library, args.terrain, algorithm, not args.gui, args.num_envs)
    elif args.command == "play":
        library = LIBRARY_ALIASES.get(args.library, args.library)
        play(library, args.terrain, args.checkpoint, args.num_envs)
    elif args.command == "test":
        agent_type = "random" if args.random else "zero"
        test_env(args.terrain, agent_type, args.num_envs)
    elif args.command == "list":
        list_envs()


if __name__ == "__main__":
    main()
