from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from fingot.utils import PROJECT_ROOT, load_config, read_json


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
    config = load_config()
    processed = Path(config["paths"]["processed_dir"])
    final = Path(config["paths"]["final_dir"])
    llm = Path(config["paths"]["llm_dir"])
    runs = Path(config["paths"]["runs_dir"])
    if not args.skip_tests:
        run_tests = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=PROJECT_ROOT,
            env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")},
        )
        if run_tests.returncode:
            raise SystemExit(run_tests.returncode)
    if not (processed / "train.npz").exists():
        run("prepare_data.py")
    if not (llm / "program_round1.json").exists():
        run("llm_construct.py", "--round", "1")
    if not (runs / "round1_relative3").exists():
        run(
            "train.py",
            "--program",
            str(llm / "program_round1.json"),
            "--run-name",
            "round1_relative3",
        )
    feedback = runs / "round1_relative3" / "validation_feedback.json"
    if feedback.exists() and not (llm / "program_round2.json").exists():
        run("llm_construct.py", "--round", "2", "--feedback", str(feedback))
    if (llm / "program_round2.json").exists() and not (runs / "round2_full").exists():
        run(
            "train.py",
            "--program",
            str(llm / "program_round2.json"),
            "--run-name",
            "round2_full",
        )
    if not (final / "FROZEN.json").exists():
        candidates = [(runs / "round1_relative3", llm / "program_round1.json", "Round 1")]
        if (runs / "round2_full").exists() and (llm / "program_round2.json").exists():
            candidates.append((runs / "round2_full", llm / "program_round2.json", "Round 2"))
        ranked = []
        for run_dir, program_path, name in candidates:
            value = read_json(run_dir / "validation_feedback.json")
            ranked.append((value["mean_ic"], run_dir, program_path, name))
        _, selected_run, selected_program, selected_name = max(ranked, key=lambda row: row[0])
        run(
            "freeze.py",
            "--run",
            str(selected_run),
            "--program",
            str(selected_program),
            "--selected-reason",
            f"{selected_name} selected by validation mean IC; test not used.",
        )
    frozen = read_json(final / "FROZEN.json")
    if not frozen.get("test_predictions_run"):
        run("run_backtest.py", "--split", "test")
    run("generate_report.py")
    print("FinGOT reproduction/verification complete", flush=True)


if __name__ == "__main__":
    main()

