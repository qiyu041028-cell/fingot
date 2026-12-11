from __future__ import annotations

import argparse
from pathlib import Path

from fingot.backtest import run_backtest
from fingot.utils import load_config, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    final = Path(config["paths"]["final_dir"])
    output = (
        Path(args.output)
        if args.output
        else final / f"{args.split}_backtest"
    )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Backtest output is immutable and already exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    metrics = run_backtest(config, final, args.split, output)
    write_json(output / "COMPLETED.json", metrics)
    print(metrics)


if __name__ == "__main__":
    main()

