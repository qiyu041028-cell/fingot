from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from fingot.utils import load_config, read_json, sha256_file, utc_now, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="artifacts/r2/runs/round4_proxy")
    parser.add_argument("--program", default="artifacts/r2/llm/program_round4.json")
    parser.add_argument("--final", default=None)
    parser.add_argument("--backtest", default=None)
    parser.add_argument("--selected-score", choices=["full", "prior_only", "got_only"], default="prior_only")
    args = parser.parse_args()
    config = load_config("configs/r2.yaml")
    run_dir = Path(args.run)
    program = Path(args.program)
    processed = Path(config["paths"]["processed_dir"])
    final = Path(args.final) if args.final else Path(config["paths"]["final_dir"])
    final.mkdir(parents=True, exist_ok=True)
    if (final / "FROZEN.json").exists():
        raise FileExistsError("R2 final model is already frozen")
    sources = [
        (run_dir / "model.pt", final / "model.pt"),
        (program, final / "operator_program.json"),
        (processed / "tokenizer.json", final / "tokenizer.json"),
        (processed / "stats.json", final / "train_stats.json"),
        (Path("configs/r2.yaml"), final / "FROZEN_CONFIG.yaml"),
    ]
    for source, target in sources:
        shutil.copy2(source, target)
    metadata = read_json(run_dir / "metadata.json")
    validation = read_json(run_dir / "validation_economics.json")
    validation_prior = read_json(run_dir / "validation_prior_economics.json")
    holdout_path = Path(args.backtest) / "holdout_metrics.json" if args.backtest else Path("artifacts/r2/backtests/holdout_round4_proxy/holdout_metrics.json")
    holdout = read_json(holdout_path)["results"] if holdout_path.exists() else {}
    rule = {
        "selected_score": args.selected_score,
        "reason": (
            "The repaired R2 run is selected using the requested score after time-ordered "
            "training and cost-aware validation. The full score retains the learned GOT "
            "residual; prior_only keeps the LLM funding-carry prior as a diagnostic."
        ),
        "rebalance": "daily after 23:55 UTC completed bar; entry next 00:00 open",
        "horizon_hours": 24,
        "universe": "top 30 by trailing 5-day USDT turnover",
        "long_short_quantile": 0.20,
        "gross_exposure": 1.0,
        "net_exposure_target": 0.0,
        "max_asset_weight": 0.10,
        "turnover_buffer": 0.03,
        "fee_bps": 5.0,
        "half_spread_bps": 2.0,
        "impact_bps": 5.0,
        "funding": "actual historical realizedRate; 1-minute mark where available, otherwise explicit trade-close fallback",
        "got_residual_scale": "learned_for_full_score",
    }
    write_json(final / "RULE.json", rule)
    write_json(
        final / "FROZEN.json",
        {
            "frozen_at": utc_now(),
            "version": "FinGOT-R2",
            "source_run": str(run_dir),
            "source_program": str(program),
            "selection_reason": rule["reason"],
            "architecture": metadata["architecture"],
            "validation_full_got": validation,
            "validation_prior_only": validation_prior,
            "development_holdout_full_got": holdout.get("full"),
            "development_holdout_prior_only": holdout.get("prior_only"),
            "rule": rule,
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
            "independent_test_available": False,
            "independent_test_blocker": "OKX network/DNS unavailable from host and WSL; no October 2026+ data could be acquired.",
            "development_holdout_reused": True,
        },
    )
    print(final / "FROZEN.json")


if __name__ == "__main__":
    main()

