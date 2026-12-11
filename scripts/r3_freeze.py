from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from fingot.utils import load_config, read_json, sha256_file, utc_now, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="artifacts/r3/runs/round1")
    parser.add_argument("--program", default="artifacts/r3/llm/operator_round1.json")
    args = parser.parse_args()
    config = load_config("configs/r2.yaml")
    run_dir = Path(args.run)
    program = Path(args.program)
    processed = Path(config["paths"]["processed_dir"])
    final = Path("artifacts/r3/final")
    final.mkdir(parents=True, exist_ok=True)
    if (final / "FROZEN.json").exists():
        raise FileExistsError("R3 model is already frozen")
    sources = [
        (run_dir / "model.pt", final / "model.pt"),
        (program, final / "operator_program.json"),
        (processed / "tokenizer.json", final / "tokenizer.json"),
        (processed / "stats.json", final / "train_stats.json"),
        (Path("configs/r2.yaml"), final / "FROZEN_CONFIG.yaml"),
    ]
    for source, target in sources:
        shutil.copy2(source, target)
    round1 = read_json(run_dir / "metadata.json")
    round1_validation = read_json(run_dir / "validation_economics.json")
    round1_operator = read_json(run_dir / "validation_operator_economics.json")
    round1_holdout = read_json(
        "artifacts/r3/backtests/holdout_round1/holdout_metrics.json"
    )
    round2 = read_json("artifacts/r3/runs/round2/metadata.json")
    rule = {
        "selected": "round1",
        "reason": (
            "Round 1 is frozen by the pre-registered validation economic rule: "
            "validation total return 0.071337, Sharpe 1.3375, all three months positive. "
            "Round 2 validation return 0.017406 and Sharpe 0.4656 was rejected. "
            "The development holdout was positive but was not allowed to overturn validation selection."
        ),
        "primary_horizon_hours": 24,
        "rebalance": "daily after 23:55 UTC completed bar; entry next 00:00 open",
        "universe": "top 30 by trailing 5-day USDT turnover",
        "long_short_quantile": 0.20,
        "gross_exposure": 1.0,
        "net_exposure_target": 0.0,
        "max_asset_weight": 0.10,
        "turnover_buffer": 0.03,
        "fee_bps": 5.0,
        "half_spread_bps": 2.0,
        "impact_bps": 5.0,
        "funding": "actual realizedRate with mark price at settlement",
        "operator_token_transformer_used": True,
        "transformer_residual_scale": round1["residual_scale"],
        "independent_test_start": "2026-10-01",
        "independent_test_end": "2026-12-08",
    }
    write_json(final / "RULE.json", rule)
    write_json(
        final / "FROZEN.json",
        {
            "frozen_at": utc_now(),
            "version": "FinGOT-R3",
            "source_run": str(run_dir),
            "source_program": str(program),
            "architecture": round1["architecture"],
            "validation": round1_validation,
            "validation_operator_only": round1_operator,
            "development_holdout": round1_holdout,
            "round2_validation": round2["validation_economics"],
            "selection_rule": rule,
            "files": {
                name: {
                    "sha256": sha256_file(final / name),
                    "bytes": (final / name).stat().st_size,
                }
                for name in [
                    "model.pt",
                    "operator_program.json",
                    "tokenizer.json",
                    "train_stats.json",
                    "FROZEN_CONFIG.yaml",
                    "RULE.json",
                ]
            },
            "independent_test_executed": False,
            "r2_artifacts_preserved": True,
        },
    )
    print(final / "FROZEN.json")


if __name__ == "__main__":
    main()

