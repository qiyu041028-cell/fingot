from __future__ import annotations

import argparse
from pathlib import Path

from fingot.r2_llm import construct_r2_program
from fingot.utils import load_config, read_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/r2.yaml")
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--feedback", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    feedback = read_json(args.feedback) if args.feedback else None
    output = Path(config["paths"]["llm_dir"]) / f"program_round{args.round}.json"
    program = construct_r2_program(config, output, feedback=feedback)
    print(program.sha256)
    print(program.hypothesis)


if __name__ == "__main__":
    main()

