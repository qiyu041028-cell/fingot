from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fingot.utils import load_config


def test_split_boundaries_are_chronological_and_purged() -> None:
    config = load_config()
    processed = Path(config["paths"]["processed_dir"])
    with np.load(processed / "panel.npz", allow_pickle=False) as panel:
        timestamps = panel["timestamps"].astype(np.int64)
    train = np.load(processed / "train.npz", allow_pickle=False)
    validation = np.load(processed / "validation.npz", allow_pickle=False)
    test = np.load(processed / "test.npz", allow_pickle=False)
    train_end = int(pd.Timestamp(config["data"]["splits"]["train"][1], tz="UTC").timestamp() * 1000)
    validation_end = int(pd.Timestamp(config["data"]["splits"]["validation"][1], tz="UTC").timestamp() * 1000)
    test_end = int(pd.Timestamp(config["data"]["splits"]["test"][1], tz="UTC").timestamp() * 1000)
    assert timestamps[train["exit_index"]].max() < train_end
    assert timestamps[validation["exit_index"]].max() < validation_end
    assert timestamps[test["exit_index"]].max() < test_end
    assert train["timestamps"].max() < validation["timestamps"].min()
    assert validation["timestamps"].max() < test["timestamps"].min()
    for split in (train, validation, test):
        assert np.all(split["anchor_index"] >= config["data"]["context_bars"])
        assert np.all(split["exit_index"] > split["entry_index"])


def test_audit_has_no_synthetic_or_invalid_rows() -> None:
    import json

    audit = json.loads((Path("docs") / "DATA_AUDIT.json").read_text(encoding="utf-8"))
    assert audit["synthetic_rows"] == 0
    for row in audit["assets"].values():
        quality = row["price"]
        assert quality["nonfinite_rows"] == 0
        assert quality["invalid_range_rows"] == 0
        assert quality["duplicate_timestamps"] == 0
        assert quality["nonpositive_ohlc_rows"] == 0

