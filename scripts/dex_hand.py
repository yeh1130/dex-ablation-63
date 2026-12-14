"""Train, play, or evaluate Dex hand checkpoints from the combined checkout."""

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "play", "benchmark", "wm-eval"))
    if len(sys.argv) <= 1 or sys.argv[1] in ("-h", "--help"):
        parser.print_help()
        return
    args = parser.parse_args(sys.argv[1:2])
    dex = Path(__file__).resolve().parents[1] / "dex_hand"
    sys.path[:0] = [str(dex / "src"), str(dex / "packages/wuji-description/src")]
    del sys.argv[1]
    if args.command == "benchmark":
        from dex_supermimic.rl.dex_supermimic.benchmark import main as evaluate_policies

        evaluate_policies()
        return
    if args.command == "wm-eval":
        from dex_supermimic.rl.dex_supermimic.world_model_eval import main as evaluate_world_models

        evaluate_world_models()
        return
    from dex_supermimic.rl.dex_supermimic import cli

    if args.command == "train":
        cli.train()
    else:
        cli.play()


if __name__ == "__main__":
    main()
