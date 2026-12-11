from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from fingot.utils import utc_now, write_json


CODE_FILES = [
    "src/fingot/r2_model.py",
    "src/fingot/r2_data.py",
    "src/fingot/r2_training.py",
    "src/fingot/backtest.py",
    "src/fingot/portfolio_optimizer.py",
    "src/fingot/spo.py",
    "scripts/r2_prepare.py",
    "scripts/r2_train.py",
    "scripts/r2_backtest.py",
    "scripts/r2_optimizer_backtest.py",
]


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash_tree(path: Path, relative_to: Path | None = None) -> dict:
    result = {}
    root = relative_to or path
    for file in sorted(path.rglob("*")):
        if file.is_file():
            key = str(file.relative_to(root))
            result[key] = _hash(file)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--processed", required=True)
    parser.add_argument("--backtests", nargs="*", default=[])
    parser.add_argument("--increment", default="data/okx_r3_increment")
    args = parser.parse_args()
    root = Path.cwd()
    config_path = root / args.config
    run = root / args.run
    processed = root / args.processed
    contract_dir = root / "artifacts/r2/contracts" / args.name
    contract_dir.mkdir(parents=True, exist_ok=True)
    for name in ("model.pt", "best_model.pt", "final_model.pt", "metadata.json", "operator_program.json", "training_history.csv", "gradient_history.csv", "parameter_history.csv"):
        source = run / name
        if source.exists():
            shutil.copy2(source, contract_dir / name)
    for name in ("stats.json", "tokenizer.json", "train_indices.npy", "validation_indices.npy", "holdout_indices.npy", "anchor_time.npy"):
        source = processed / name
        if source.exists():
            shutil.copy2(source, contract_dir / name)
    shutil.copy2(config_path, contract_dir / Path(args.config).name)
    payload = {
        "created_at": utc_now(),
        "name": args.name,
        "run": args.run,
        "processed": args.processed,
        "config_sha256": _hash(config_path),
        "code_sha256": {name: _hash(root / name) for name in CODE_FILES if (root / name).exists()},
        "run_sha256": _hash_tree(run),
        "processed_sha256": _hash_tree(processed),
        "increment_sha256": _hash_tree(root / args.increment) if (root / args.increment).exists() else {},
        "backtest_sha256": {str(root / path): _hash_tree(root / path) for path in args.backtests if (root / path).exists()},
        "copies": sorted(path.name for path in contract_dir.iterdir()),
        "policy": {
            "windows_are_development_only": True,
            "independent_test_claimed": False,
            "last_frozen": True,
        },
    }
    write_json(contract_dir / "CONTRACT.json", payload)
    write_json(contract_dir / "CONTRACT_SHA256.sha256", {"contract_sha256": _hash(contract_dir / "CONTRACT.json")})
    print(contract_dir)
    print(_hash(contract_dir / "CONTRACT.json"))


if __name__ == "__main__":
    main()
