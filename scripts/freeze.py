from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from fingot.utils import load_config, read_json, sha256_file, utc_now, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--program", required=True)
    parser.add_argument("--selected-reason", required=True)
    args = parser.parse_args()
    config = load_config()
    source_run = Path(args.run).resolve()
    program_path = Path(args.program).resolve()
    final = Path(config["paths"]["final_dir"])
    final.mkdir(parents=True, exist_ok=True)
    if (final / "FROZEN.json").exists():
        raise FileExistsError("Final model is already frozen")
    for source, target in [
        (source_run / "model.pt", final / "model.pt"),
        (program_path, final / "operator_program.json"),
        (Path(config["paths"]["processed_dir"]) / "tokenizer.json", final / "tokenizer.json"),
        (Path(config["paths"]["processed_dir"]) / "train_stats.json", final / "train_stats.json"),
        (Path("configs/base.yaml").resolve(), final / "FROZEN_CONFIG.yaml"),
    ]:
        shutil.copy2(source, target)
    metadata = read_json(source_run / "metadata.json")
    feedback = read_json(source_run / "validation_feedback.json")
    write_json(
        final / "FROZEN.json",
        {
            "frozen_at": utc_now(),
            "source_run": str(source_run),
            "program_source": str(program_path),
            "selection_reason": args.selected_reason,
            "validation_feedback": feedback,
            "architecture": metadata["architecture"],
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
                ]
            },
            "test_predictions_run": False,
            "test_labels_accessed_during_selection": False,
        },
    )
    print(final / "FROZEN.json")


if __name__ == "__main__":
    main()

