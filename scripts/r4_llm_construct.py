from __future__ import annotations

import argparse
from pathlib import Path

from fingot.r4_llm import construct
from fingot.utils import load_config, read_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/r2.yaml")
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--feedback", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    feedback = read_json(args.feedback) if args.feedback else None
    output = Path("artifacts/r4/llm") / f"operator_round{args.round}.json"
    program = construct(config, output, feedback=feedback)
    print(program.sha256)
    print(program.description)
    print(program.source)


if __name__ == "__main__":
    main()

