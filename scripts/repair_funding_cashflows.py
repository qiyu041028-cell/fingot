from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fingot.r2_data import ENTRY_OFFSET
from fingot.utils import load_config, sha256_file, utc_now


SOURCE_ROOT = "."


def funding_events(symbol: str, config: dict) -> tuple[np.ndarray, np.ndarray]:
    source = SOURCE_ROOT
    risk_dir = f"{source}/{config['source']['risk_dir']}"
    frame = pd.read_csv(f"{risk_dir}/{symbol}_funding.csv")
    time_col = next(c for c in frame.columns if c.lower() in {"fundingtime", "timestamp", "time"})
    rate_col = next(c for c in frame.columns if c.lower().replace("_", "") in {"realizedrate", "fundingrate", "rate"})
    times = frame[time_col].to_numpy(np.int64)
    rates = frame[rate_col].to_numpy(float)
    increment = config["source"].get("increment_dir")
    if increment:
        path = f"{increment}/{symbol}/funding.npz"
        if Path(path).exists():
            with np.load(path, allow_pickle=False) as value:
                new = value["events"].astype(float)
            new = new[new[:, 0].astype(np.int64) > int(times[-1])]
            times = np.concatenate([times, new[:, 0].astype(np.int64)])
            rates = np.concatenate([rates, new[:, 1]])
        order = np.argsort(times)
        times, rates = times[order], rates[order]
        keep = np.concatenate(([True], np.diff(times) > 0))
        times, rates = times[keep], rates[keep]
    return times, rates


def repair(processed: Path, config_path: str) -> dict:
    config = load_config(config_path)
    config["source"]["root"] = SOURCE_ROOT
    stats = json.loads((processed / "stats.json").read_text())
    symbols = stats["symbols"]
    timestamps = np.load(processed / "timestamps.npy", mmap_mode="r")
    bars = np.load(processed / "bars.npy", mmap_mode="r")
    anchor_bar = np.load(processed / "anchor_bar.npy", mmap_mode="r")
    marks = np.load(processed / "marks.npy", mmap_mode="r")
    horizon_bars = int(config["data"]["horizons_hours"][stats["primary_horizon_index"]]) * 12
    funding = np.zeros((len(anchor_bar), len(symbols)), dtype=np.float64)
    entry = anchor_bar + ENTRY_OFFSET
    valid = entry + horizon_bars < len(timestamps)
    start = entry[valid]
    end = start + horizon_bars
    fallbacks = mark_events = 0
    for column, symbol in enumerate(symbols):
        times, rates = funding_events(symbol, config)
        use = (times >= timestamps[0]) & (times <= timestamps[-1])
        times, rates = times[use], rates[use]
        rows = np.searchsorted(timestamps, times)
        if not np.array_equal(timestamps[rows], times) or np.any(rows % 12):
            raise ValueError(f"Unexpected funding timestamp for {symbol}")
        # Positive cost for longs. The bar opening at settlement is a proxy,
        # never use its close, which is not available yet.
        mark = marks[rows, column, 0].astype(float)
        mark_events += int(np.isfinite(mark).sum())
        trade = bars[rows, column, 0]
        fallbacks += int((~np.isfinite(mark) & np.isfinite(trade)).sum())
        price = np.where(np.isfinite(mark), mark, trade)
        left = np.searchsorted(rows, start, side="right")
        right = np.searchsorted(rows, end, side="right")
        cumulative = np.r_[0., np.cumsum(rates * np.nan_to_num(price))]
        missing = np.r_[0, np.cumsum(~np.isfinite(price))]
        cost = (cumulative[right] - cumulative[left]) / bars[start, column, 0]
        cost[missing[right] != missing[left]] = np.nan
        funding[valid, column] = cost
    np.save(processed / "funding_cashflows.npy", funding)
    if not (processed / "cumulative_funding_labels.npy").exists():
        np.save(
            processed / "cumulative_funding_labels.npy",
            np.load(processed / "funding_cumulative.npy", mmap_mode="r"),
        )
    payload = {
        "created_at": utc_now(),
        "processed": str(processed),
        "anchors": int(len(anchor_bar)),
        "horizon_bars": horizon_bars,
        "mark_funding_events": mark_events,
        "trade_open_fallback_events": int(fallbacks),
        "funding_cashflow_sha256": sha256_file(processed / "funding_cashflows.npy"),
    }
    (processed / "funding_cashflow_audit.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", action="append", required=True)
    parser.add_argument("--config", action="append", required=True)
    parser.add_argument("--source-root", default=".")
    args = parser.parse_args()
    global SOURCE_ROOT
    SOURCE_ROOT = args.source_root
    if len(args.processed) != len(args.config):
        raise SystemExit("Each --processed requires one matching --config")
    outputs = [repair(Path(path), config) for path, config in zip(args.processed, args.config)]
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
