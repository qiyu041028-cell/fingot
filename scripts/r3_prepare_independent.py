from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from fingot.data import load_funding
from fingot.r2_data import build_anchor_features, build_local_features
from fingot.tokenizer import ResidualBehaviorTokenizer
from fingot.utils import load_config, read_json, to_local_path, utc_now, write_json


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/r2.yaml")
    parser.add_argument("--increment", default="data/okx_r3_increment")
    parser.add_argument("--output", default="artifacts/r3/independent")
    parser.add_argument("--test-start", default="2026-10-01")
    parser.add_argument("--test-end", default="2026-12-08")
    args = parser.parse_args()
    config = load_config(args.config)
    r2_processed = Path(config["paths"]["processed_dir"])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    stats = read_json(r2_processed / "stats.json")
    tokenizer_payload = read_json(Path("artifacts/r2/final/tokenizer.json"))
    tokenizer = ResidualBehaviorTokenizer.from_dict(tokenizer_payload)
    symbols = stats["symbols"]
    n_assets = len(symbols)
    increment = Path(args.increment)

    old_timestamps = np.load(r2_processed / "timestamps.npy", mmap_mode="r")
    old_bars = np.load(r2_processed / "bars.npy", mmap_mode="r")
    new_bars_by_symbol = {}
    new_funding_by_symbol = {}
    new_mark_by_symbol = {}
    new_times = set()
    for symbol in symbols:
        folder = increment / symbol
        with np.load(folder / "trade_5m.npz", allow_pickle=False) as value:
            bars = value["bars"].astype(np.float64)
        with np.load(folder / "funding.npz", allow_pickle=False) as value:
            funding = value["events"].astype(np.float64)
        with np.load(folder / "mark_5m.npz", allow_pickle=False) as value:
            mark = value["bars"].astype(np.float64)
        timestamps = bars[:, 0].astype(np.int64)
        new_times.update(timestamps.tolist())
        new_bars_by_symbol[symbol] = bars
        new_funding_by_symbol[symbol] = funding
        new_mark_by_symbol[symbol] = mark
    new_timestamps = np.asarray(sorted(new_times), dtype=np.int64)
    if len(new_timestamps) < 20_000:
        raise ValueError("Increment panel is incomplete")
    first_new, last_new = new_timestamps[0], new_timestamps[-1]
    old_mask = (
        old_timestamps
        >= int(pd.Timestamp("2026-08-01", tz="UTC").timestamp() * 1000)
    ) & (old_timestamps < first_new)
    combined_timestamps = np.concatenate(
        [old_timestamps[old_mask].astype(np.int64), new_timestamps]
    )
    bars = np.full((len(combined_timestamps), n_assets, 6), np.nan, dtype=np.float32)
    present = np.zeros((len(combined_timestamps), n_assets), dtype=bool)
    marks = np.full((len(combined_timestamps), n_assets, 4), np.nan, dtype=np.float32)
    funding_cumulative = np.zeros((len(combined_timestamps), n_assets), dtype=np.float32)
    funding_events = {}
    old_count = int(old_mask.sum())
    for j, symbol in enumerate(symbols):
        bars[:old_count, j] = old_bars[old_mask, j]
        present[:old_count, j] = np.isfinite(bars[:old_count, j]).all(axis=-1)
        new_bars = new_bars_by_symbol[symbol]
        index = np.searchsorted(new_timestamps, new_bars[:, 0].astype(np.int64))
        valid = (index < len(new_timestamps)) & (
            new_timestamps[np.minimum(index, len(new_timestamps) - 1)]
            == new_bars[:, 0].astype(np.int64)
        )
        bars[old_count + index[valid], j] = new_bars[valid, 1:]
        present[old_count + index[valid], j] = True
        new_mark = new_mark_by_symbol[symbol]
        mark_index = np.searchsorted(new_timestamps, new_mark[:, 0].astype(np.int64))
        mark_valid = (mark_index < len(new_timestamps)) & (
            new_timestamps[np.minimum(mark_index, len(new_timestamps) - 1)]
            == new_mark[:, 0].astype(np.int64)
        )
        marks[old_count + mark_index[mark_valid], j] = new_mark[mark_valid, 1:]
        source = to_local_path(config["source"]["root"])
        old_time, old_rate = load_funding(
            source / config["source"]["risk_dir"] / f"{symbol}_funding.csv"
        )
        new_funding = new_funding_by_symbol[symbol]
        all_time = np.concatenate([old_time, new_funding[:, 0].astype(np.int64)])
        all_rate = np.concatenate([old_rate, new_funding[:, 1]])
        order = np.argsort(all_time)
        all_time = all_time[order]
        all_rate = all_rate[order]
        keep = np.concatenate(([True], np.diff(all_time) > 0))
        all_time = all_time[keep]
        all_rate = all_rate[keep]
        cumulative = np.concatenate([[0.0], np.cumsum(all_rate)])
        positions = np.searchsorted(all_time, combined_timestamps, side="right")
        funding_cumulative[:, j] = cumulative[positions]
        funding_events[symbol] = (
            all_time,
            all_rate,
        )
    panel = {
        "timestamps": combined_timestamps,
        "symbols": symbols,
        "bars": bars,
        "present": present,
        "funding_cumulative": funding_cumulative,
    }
    local = build_local_features(panel)
    start_ms = int(pd.Timestamp(args.test_start, tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp(args.test_end, tz="UTC").timestamp() * 1000)
    dates = pd.to_datetime(combined_timestamps, unit="ms", utc=True)
    candidate = np.flatnonzero(
        (dates.hour == 23)
        & (dates.minute == 55)
        & (combined_timestamps >= start_ms)
        & (combined_timestamps < end_ms)
    )
    candidate = candidate[candidate + 1 + 24 * 12 < len(combined_timestamps)]
    context = int(config["data"]["context_bars"])
    candidate = candidate[candidate >= context - 1]
    context_offsets = np.arange(-context + 1, 1, dtype=np.int64)
    context_windows = candidate[:, None] + context_offsets[None, :]
    context_ready = np.all(present[context_windows], axis=1)
    state, funding_7d, liquidity_5d, anchor_time = build_anchor_features(
        panel,
        config,
        candidate,
    )
    entry = candidate + 1
    exit_ = entry + 24 * 12
    asset_return = (
        bars[exit_, :, 0].astype(np.float64)
        / bars[entry, :, 0].astype(np.float64)
        - 1.0
    )
    target_mask = (
        context_ready
        & present[entry]
        & present[exit_]
        & np.isfinite(asset_return)
        & np.isfinite(state).all(axis=-1)
    )
    local_seq = local[context_windows].transpose(0, 2, 1, 3).astype(np.float32)
    state_mean = np.asarray(stats["state_mean"], dtype=np.float64)
    state_scale = np.asarray(stats["state_scale"], dtype=np.float64)
    state_norm = np.nan_to_num(
        (state - state_mean) / state_scale,
        nan=0.0,
        posinf=8.0,
        neginf=-8.0,
    ).clip(-8.0, 8.0)
    tokenized = tokenizer.transform(state_norm.astype(np.float32))
    np.savez_compressed(
        output / "test_daily.npz",
        local_seq=local_seq,
        state_raw=state.astype(np.float32),
        code1=tokenized.code1.astype(np.int64),
        code2=tokenized.code2.astype(np.int64),
        residual=tokenized.residual.astype(np.float32),
        target=asset_return.astype(np.float32),
        target_mask=target_mask,
        anchor_time=anchor_time.astype(np.int64),
        anchor_bar=candidate.astype(np.int64),
        liquidity=liquidity_5d.astype(np.float32),
        funding_7d=funding_7d.astype(np.float32),
        entry_bar=entry.astype(np.int64),
        exit_bar=exit_.astype(np.int64),
    )
    np.savez_compressed(
        output / "market_test.npz",
        timestamps=combined_timestamps,
        bars=bars,
        marks=marks,
        present=present,
        funding_cumulative=funding_cumulative,
    )
    write_json(
        output / "INDEPENDENT_AUDIT.json",
        {
            "created_at": utc_now(),
            "increment": str(increment),
            "symbols": symbols,
            "assets": n_assets,
            "test_start": args.test_start,
            "test_end": args.test_end,
            "anchors": len(candidate),
            "first_anchor": pd.Timestamp(int(anchor_time[0]), unit="ms", tz="UTC").isoformat(),
            "last_anchor": pd.Timestamp(int(anchor_time[-1]), unit="ms", tz="UTC").isoformat(),
            "first_new_timestamp": pd.Timestamp(int(first_new), unit="ms", tz="UTC").isoformat(),
            "last_new_timestamp": pd.Timestamp(int(last_new), unit="ms", tz="UTC").isoformat(),
            "trade_rows": int(len(new_timestamps)),
            "synthetic_rows": 0,
            "labels_are_not_used_before_freeze": True,
            "hashes": {
                "test_daily.npz": _hash(output / "test_daily.npz"),
                "market_test.npz": _hash(output / "market_test.npz"),
            },
        },
    )
    print(
        {
            "anchors": len(candidate),
            "first": pd.Timestamp(int(anchor_time[0]), unit="ms", tz="UTC"),
            "last": pd.Timestamp(int(anchor_time[-1]), unit="ms", tz="UTC"),
            "output": str(output),
        },
        flush=True,
    )


if __name__ == "__main__":
    main()

