from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from fingot.utils import load_config, sha256_file, utc_now, write_json


HOST = "www.okx.com"


class PublicOKXClient:
    def __init__(self, request_log: Path, min_interval: float = 0.14) -> None:
        self.min_interval = min_interval
        self.last_request = 0.0
        self.lock = threading.Lock()
        self.request_log = request_log
        self.request_log.parent.mkdir(parents=True, exist_ok=True)
        self.request_count = 0
        self.failure_count = 0
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "FinGOT-public-data/1.0"})

    def _throttle(self) -> None:
        while True:
            with self.lock:
                wait = self.min_interval - (time.time() - self.last_request)
                if wait <= 0:
                    self.last_request = time.time()
                    return
            time.sleep(min(wait, 0.05))

    def get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        error: str | None = None
        for attempt in range(6):
            self._throttle()
            try:
                response = self.session.get(
                    f"https://{HOST}/api/v5/{path}",
                    params=params,
                    timeout=45,
                )
                body = response.json()
                if response.status_code == 200 and body.get("code") == "0":
                    with self.lock:
                        self.request_count += 1
                    return body
                error = f"HTTP {response.status_code}: {response.text[:300]}"
                if response.status_code in {401, 403, 451}:
                    break
            except Exception as exc:
                error = repr(exc)
            time.sleep(min(30, 2**attempt))
        with self.lock:
            self.failure_count += 1
            with self.request_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"path": path, "params": params, "error": error}) + "\n")
        raise RuntimeError(f"OKX public request failed: {path} {params}: {error}")


def utc_ms(value: str) -> int:
    return int(pd.Timestamp(value, tz="UTC").timestamp() * 1000)


def fetch_candles(
    client: PublicOKXClient,
    symbol: str,
    start_ms: int,
    end_ms: int,
    endpoint: str,
    bar: str,
) -> np.ndarray:
    rows: dict[int, list[float]] = {}
    cursor = end_ms
    while cursor > start_ms:
        body = client.get(
            endpoint,
            {"instId": symbol, "bar": bar, "after": cursor, "limit": 300},
        )
        batch = body.get("data", [])
        if not batch:
            break
        for row in batch:
            timestamp = int(row[0])
            confirmed = row[-1] == "1"
            if start_ms <= timestamp < end_ms and confirmed:
                close_only = endpoint.endswith("mark-price-candles")
                if close_only:
                    rows[timestamp] = [
                        timestamp,
                        float(row[1]),
                        float(row[2]),
                        float(row[3]),
                        float(row[4]),
                        0.0,
                        0.0,
                        0.0,
                        1.0,
                    ]
                else:
                    rows[timestamp] = [
                        timestamp,
                        float(row[1]),
                        float(row[2]),
                        float(row[3]),
                        float(row[4]),
                        float(row[5]),
                        float(row[7]),
                        1.0,
                    ]
        oldest = min(int(row[0]) for row in batch)
        if oldest >= cursor:
            raise RuntimeError(f"Non-advancing candle cursor for {symbol} {bar}")
        cursor = oldest
        if len(batch) < 300:
            break
    result = np.asarray([rows[key] for key in sorted(rows)], dtype=np.float64)
    if len(result) and result.shape[1] != 8:
        raise ValueError(f"Unexpected candle width {result.shape} for {symbol}")
    return result


def fetch_funding(
    client: PublicOKXClient,
    symbol: str,
    start_ms: int,
    end_ms: int,
) -> np.ndarray:
    rows: dict[int, list[float]] = {}
    cursor = end_ms
    while cursor > start_ms:
        body = client.get(
            "finance/funding-rate-history",
            {"instId": symbol, "after": cursor, "limit": 100},
        )
        batch = body.get("data", [])
        if not batch:
            break
        for row in batch:
            timestamp = int(row["fundingTime"])
            if start_ms <= timestamp < end_ms:
                rows[timestamp] = [timestamp, float(row["realizedRate"]), float(row["fundingRate"])]
        oldest = min(int(row["fundingTime"]) for row in batch)
        if oldest >= cursor:
            raise RuntimeError(f"Non-advancing funding cursor for {symbol}")
        cursor = oldest
        if len(batch) < 100:
            break
    return np.asarray([rows[key] for key in sorted(rows)], dtype=np.float64)


def download_symbol(
    client: PublicOKXClient,
    root: Path,
    symbol: str,
    start_ms: int,
    end_ms: int,
    mark_bar: str,
) -> dict[str, Any]:
    price_dir = root / "data/okx_swap/price_50_24m_risk_complete"
    risk_dir = root / "data/okx_swap/risk_50_24m"
    price_dir.mkdir(parents=True, exist_ok=True)
    risk_dir.mkdir(parents=True, exist_ok=True)
    bars = fetch_candles(
        client,
        symbol,
        start_ms,
        end_ms,
        "market/history-candles",
        "5m",
    )
    marks = fetch_candles(
        client,
        symbol,
        start_ms,
        end_ms,
        "market/history-mark-price-candles",
        mark_bar,
    )
    funding = fetch_funding(client, symbol, start_ms, end_ms)
    price_path = price_dir / f"{symbol}.npz"
    mark_path = risk_dir / f"{symbol}_mark-price_{mark_bar}.npz"
    legacy_mark_path = risk_dir / f"{symbol}_mark-price_1m.npz"
    funding_path = risk_dir / f"{symbol}_funding.csv"
    np.savez_compressed(price_path, bars=bars[:, :7])
    np.savez_compressed(mark_path, bars=marks)
    # The research loader expects the audited 1m filename. A 5m download is a
    # lighter reproduction and must be requested explicitly.
    legacy_mark_path.write_bytes(mark_path.read_bytes())
    pd.DataFrame(
        {
            "fundingTime": funding[:, 0].astype(np.int64),
            "realizedRate": funding[:, 1],
            "fundingRate": funding[:, 2],
        }
    ).to_csv(funding_path, index=False)
    metadata = {
        "symbol": symbol,
        "start": pd.Timestamp(start_ms, unit="ms", tz="UTC").isoformat(),
        "end": pd.Timestamp(end_ms, unit="ms", tz="UTC").isoformat(),
        "mark_bar": mark_bar,
        "bars": int(len(bars)),
        "bars_sha256": sha256_file(price_path),
        "marks": int(len(marks)),
        "marks_sha256": sha256_file(mark_path),
        "funding": int(len(funding)),
        "funding_sha256": sha256_file(funding_path),
        "files": {
            "price": str(price_path),
            "marks": str(mark_path),
            "funding": str(funding_path),
        },
    }
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public OKX history for the FinGOT R2 panel")
    parser.add_argument("--config", default="configs/r2_round10_spo.yaml")
    parser.add_argument("--start", default="2024-11-01")
    parser.add_argument("--end", default="2026-12-09")
    parser.add_argument("--symbols", default="", help="comma-separated override; defaults to all configured symbols")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--mark-bar",
        choices=["1m", "5m"],
        default="1m",
        help="1m matches the research audit; 5m is a lighter reproduction and may change mark fallbacks",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    root = Path(config["source"]["root"]).resolve()
    symbols = (
        [item.strip() for item in args.symbols.split(",") if item.strip()]
        if args.symbols
        else list(config["source"]["symbols"])
    )
    start_ms, end_ms = utc_ms(args.start), utc_ms(args.end)
    client = PublicOKXClient(root / "data/okx_download_requests.jsonl")
    metadata: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(download_symbol, client, root, symbol, start_ms, end_ms, args.mark_bar): symbol
            for symbol in symbols
        }
        for future in as_completed(futures):
            symbol = futures[future]
            try:
                metadata[symbol] = future.result()
                print(symbol, metadata[symbol]["bars"], metadata[symbol]["funding"], flush=True)
            except Exception as exc:
                metadata[symbol] = {"symbol": symbol, "error": repr(exc)}
                print("FAILED", symbol, repr(exc), flush=True)
    manifest = {
        "created_at": utc_now(),
        "start": args.start,
        "end": args.end,
        "mark_bar": args.mark_bar,
        "symbols": len(symbols),
        "completed": sum("error" not in row for row in metadata.values()),
        "failed": sum("error" in row for row in metadata.values()),
        "public_requests": client.request_count,
        "request_failures": client.failure_count,
        "metadata": metadata,
    }
    write_json(root / "data/okx_download_manifest.json", manifest)
    if manifest["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
