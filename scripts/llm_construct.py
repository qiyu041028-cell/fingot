from __future__ import annotations

import argparse
from pathlib import Path

from fingot.llm_ops import request_program
from fingot.utils import load_config, read_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--round", type=int, choices=[1, 2], required=True)
    parser.add_argument("--feedback", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    stats = read_json(Path(config["paths"]["processed_dir"]) / "train_stats.json")
    feedback = read_json(args.feedback) if args.feedback else None
    output = (
        Path(args.output)
        if args.output
        else Path(config["paths"]["llm_dir"]) / f"program_round{args.round}.json"
    )
    program = request_program(config, stats, output, feedback=feedback)
    print(program.sha256)
    print(program.hypothesis)


if __name__ == "__main__":
    main()

