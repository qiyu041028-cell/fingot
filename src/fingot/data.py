from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .utils import sha256_file, write_json


BAR_COLUMNS = [
    "timestamp_ms",
    "open",
    "high",
    "low",
    "close",
    "volume_base",
    "amount_usdt",
]


@dataclass(frozen=True)
class DateSplit:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp


def parse_splits(config: dict[str, Any]) -> dict[str, DateSplit]:
    result = {}
    for name, (start, end) in config["data"]["splits"].items():
        result[name] = DateSplit(
            name,
            pd.Timestamp(start, tz="UTC"),
            pd.Timestamp(end, tz="UTC"),
        )
    return result


def load_bars(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        if "bars" not in archive:
            raise ValueError(f"{path} does not contain bars")
        bars = np.asarray(archive["bars"], dtype=np.float64)
    if bars.ndim != 2 or bars.shape[1] != len(BAR_COLUMNS):
        raise ValueError(f"{path} has shape {bars.shape}, expected [T,7]")
    return bars


def audit_bars(bars: np.ndarray) -> dict[str, Any]:
    timestamp = bars[:, 0].astype(np.int64)
    ohlc = bars[:, 1:5]
    volume = bars[:, 5]
    amount = bars[:, 6]
    return {
        "rows": int(len(bars)),
        "first": pd.Timestamp(int(timestamp[0]), unit="ms", tz="UTC").isoformat(),
        "last": pd.Timestamp(int(timestamp[-1]), unit="ms", tz="UTC").isoformat(),
        "timestamp_sorted": bool(np.all(np.diff(timestamp) > 0)),
        "duplicate_timestamps": int(len(timestamp) - len(np.unique(timestamp))),
        "step_seconds": float(np.median(np.diff(timestamp)) / 1000) if len(timestamp) > 1 else None,
        "nonfinite_rows": int((~np.isfinite(bars)).any(axis=1).sum()),
        "nonpositive_ohlc_rows": int((ohlc <= 0).any(axis=1).sum()),
        "invalid_range_rows": int(((bars[:, 2] < np.maximum(bars[:, 1], bars[:, 4])) |
                                   (bars[:, 3] > np.minimum(bars[:, 1], bars[:, 4]))).sum()),
        "negative_volume_rows": int((volume < 0).sum()),
        "negative_amount_rows": int((amount < 0).sum()),
    }


def load_funding(path: Path) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    time_col = next((c for c in frame.columns if c.lower() in {"fundingtime", "timestamp", "time"}), None)
    rate_col = next((c for c in frame.columns if c.lower().replace("_", "") in {"realizedrate", "fundingrate", "rate"}), None)
    if time_col is None or rate_col is None:
        raise ValueError(f"Unrecognized funding schema: {list(frame.columns)}")
    times = frame[time_col].astype("int64").to_numpy()
    rates = frame[rate_col].astype(float).to_numpy()
    order = np.argsort(times)
    times, rates = times[order], rates[order]
    keep = np.concatenate(([True], np.diff(times) > 0))
    times, rates = times[keep], rates[keep]
    if not np.isfinite(rates).all():
        raise ValueError(f"Nonfinite realized funding in {path}")
    return times, rates


def build_market_panel(
    source_root: Path,
    price_dir: str,
    risk_dir: str,
    symbols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    bars_by_symbol: dict[str, np.ndarray] = {}
    funding_by_symbol: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    audits = {}
    for symbol in symbols:
        bars_path = source_root / price_dir / f"{symbol}.npz"
        funding_path = source_root / risk_dir / f"{symbol}_funding.csv"
        bars = load_bars(bars_path)
        audits[symbol] = {
            "bars_path": str(bars_path),
            "bars_sha256": sha256_file(bars_path),
            "price": audit_bars(bars),
            "funding_path": str(funding_path),
            "funding_sha256": sha256_file(funding_path),
        }
        bars_by_symbol[symbol] = bars
        funding_by_symbol[symbol] = load_funding(funding_path)

    common = None
    for bars in bars_by_symbol.values():
        values = set(bars[:, 0].astype(np.int64).tolist())
        common = values if common is None else common.intersection(values)
    if not common:
        raise ValueError("Selected symbols have no common timestamps")
    timestamps = np.asarray(sorted(common), dtype=np.int64)
    n_assets = len(symbols)
    panel = np.empty((len(timestamps), n_assets, 6), dtype=np.float32)
    funding_rates = np.zeros((len(timestamps), n_assets), dtype=np.float32)
    funding_records = 0
    for j, symbol in enumerate(symbols):
        bars = bars_by_symbol[symbol]
        by_time = {int(ts): row for ts, row in zip(bars[:, 0], bars)}
        panel[:, j, :] = np.asarray([by_time[int(ts)][1:] for ts in timestamps], dtype=np.float32)
        ftime, frate = funding_by_symbol[symbol]
        positions = np.searchsorted(ftime, timestamps, side="right") - 1
        held = positions >= 0
        funding_rates[held, j] = frate[positions[held]]
        funding_records += len(ftime)
        audits[symbol]["funding"] = {
            "records": int(len(ftime)),
            "first": pd.Timestamp(int(ftime[0]), unit="ms", tz="UTC").isoformat(),
            "last": pd.Timestamp(int(ftime[-1]), unit="ms", tz="UTC").isoformat(),
            "coverage_before_first_anchor": float(np.mean(positions >= 0)),
        }
        audits[symbol]["aligned_rows"] = int(len(timestamps))
    for j, symbol in enumerate(symbols):
        funding_rates[:, j] *= 1e4
    summary = {
        "symbols": symbols,
        "rows": int(len(timestamps)),
        "common_first": pd.Timestamp(int(timestamps[0]), unit="ms", tz="UTC").isoformat(),
        "common_last": pd.Timestamp(int(timestamps[-1]), unit="ms", tz="UTC").isoformat(),
        "step_seconds": float(np.median(np.diff(timestamps)) / 1000),
        "funding_records": int(funding_records),
        "synthetic_rows": 0,
        "assets": audits,
    }
    return timestamps, np.asarray(symbols, dtype=object), panel, funding_rates, summary


def split_indices(
    timestamps: np.ndarray,
    split: DateSplit,
    context_bars: int,
    horizon_bars: int,
    anchor_bars: int,
) -> np.ndarray:
    start_ms = int(split.start.timestamp() * 1000)
    end_ms = int(split.end.timestamp() * 1000)
    candidates = np.arange(len(timestamps), dtype=np.int64)
    candidates = candidates[(candidates % anchor_bars) == (anchor_bars - 1)]
    candidates = candidates[
        (timestamps[candidates] >= start_ms)
        & (timestamps[candidates] < end_ms)
        & (candidates + 1 + horizon_bars < len(timestamps))
    ]
    candidates = candidates[timestamps[candidates + 1 + horizon_bars] < end_ms]
    candidates = candidates[candidates >= context_bars]
    return candidates


def save_data_audit(path: Path, audit: dict[str, Any], config: dict[str, Any]) -> None:
    audit["split_protocol"] = config["data"]["splits"]
    audit["context_bars"] = int(config["data"]["context_bars"])
    audit["horizon_bars"] = int(config["data"]["horizon_bars"])
    audit["anchor_bars"] = int(config["data"]["anchor_bars"])
    write_json(path, audit)

