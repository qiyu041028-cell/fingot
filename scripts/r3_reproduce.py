from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from fingot.utils import PROJECT_ROOT, load_config, read_json


def run(script: str, *arguments: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")}
    command = [sys.executable, str(PROJECT_ROOT / "scripts" / script), *arguments]
    print("RUN", " ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()
    config = load_config("configs/r2.yaml")
    if not args.skip_tests:
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=PROJECT_ROOT,
            env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")},
            check=True,
        )
    increment = PROJECT_ROOT / "data" / "okx_r3_increment"
    if not (increment / "manifest.json").exists():
        run(
            "r3_collect_okx.py",
            "--start",
            "2026-09-01",
            "--end",
            "2026-12-09",
            "--workers",
            "3",
            "--output",
            "data/okx_r3_increment",
        )
    if not (PROJECT_ROOT / "artifacts/r3/independent/INDEPENDENT_AUDIT.json").exists():
        run("r3_prepare_independent.py")
    if not (PROJECT_ROOT / "artifacts/r3/llm/operator_round1.json").exists():
        run("r3_llm_construct.py", "--round", "1")
    if not (PROJECT_ROOT / "artifacts/r3/runs/round1/model.pt").exists():
        run(
            "r3_train.py",
            "--program",
            "artifacts/r3/llm/operator_round1.json",
            "--run-name",
            "round1",
        )
    if not (PROJECT_ROOT / "artifacts/r3/backtests/holdout_round1/holdout_metrics.json").exists():
        run(
            "r3_backtest.py",
            "--run",
            "artifacts/r3/runs/round1",
            "--split",
            "holdout",
            "--output",
            "artifacts/r3/backtests/holdout_round1",
        )
    final = PROJECT_ROOT / "artifacts/r3/final"
    if not (final / "FROZEN.json").exists():
        run("r3_freeze.py")
    frozen = read_json(final / "FROZEN.json")
    if not frozen.get("independent_test_executed"):
        run("r3_independent_backtest.py")
    run("r3_generate_report.py")
    print("FinGOT R3 verification complete", flush=True)


if __name__ == "__main__":
    main()

