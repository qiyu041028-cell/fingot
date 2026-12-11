from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from fingot.utils import PROJECT_ROOT, load_config


def run(script: str, *arguments: str) -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    command = [sys.executable, str(PROJECT_ROOT / "scripts" / script), *arguments]
    print("RUN", " ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, env=environment, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()
    config = load_config("configs/r2.yaml")
    processed = Path(config["paths"]["processed_dir"])
    llm = Path(config["paths"]["llm_dir"])
    runs = Path(config["paths"]["runs_dir"])
    final = Path(config["paths"]["final_dir"])
    if not args.skip_tests:
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=PROJECT_ROOT,
            env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")},
            check=True,
        )
    if not (processed / "stats.json").exists():
        run("r2_prepare.py")
    if not (llm / "program_round4.json").exists():
        run("r2_llm_construct.py", "--round", "1")
        run(
            "r2_llm_construct.py",
            "--round",
            "2",
            "--feedback",
            "artifacts/r2/feedback_round1.json",
        )
        run(
            "r2_llm_construct.py",
            "--round",
            "3",
            "--feedback",
            "artifacts/r2/feedback_round2.json",
        )
        run(
            "r2_llm_construct.py",
            "--round",
            "4",
            "--feedback",
            "artifacts/r2/feedback_round3.json",
        )
    if not (runs / "round4_proxy" / "model.pt").exists():
        run(
            "r2_train.py",
            "--program",
            str(llm / "program_round4.json"),
            "--run-name",
            "round4_proxy",
        )
    if not (final / "FROZEN.json").exists():
        run("r2_freeze.py")
    if not (final / "holdout_backtest" / "holdout_metrics.json").exists():
        run(
            "r2_backtest.py",
            "--run",
            str(final),
            "--split",
            "holdout",
            "--selected-score",
            "prior_only",
            "--output",
            str(final / "holdout_backtest"),
        )
    run("r2_generate_report.py")
    print("FinGOT R2 reproduction/verification complete", flush=True)


if __name__ == "__main__":
    main()

