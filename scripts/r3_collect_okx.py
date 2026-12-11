from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import requests
import urllib3

from fingot.utils import load_config, utc_now, write_json


OKX_HOST = "www.okx.com"
OKX_IPS = ("172.64.144.82", "104.18.43.174")
STEP_MS = 300_000


class PublicClient:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.last_request = 0.0
        self.requests = 0
        self.failures = 0
        self.session = requests.Session()
        self.session.verify = False
        self.session.headers.update(
            {
                "User-Agent": "FinGOT-R3-public-research/1",
                "Accept": "application/json",
            }
        )
        with self.root.joinpath("requests.jsonl").open("w", encoding="utf-8"):
            pass

    def _throttle(self) -> None:
        while True:
            with self.lock:
                wait = max(0.0, 0.135 - (time.time() - self.last_request))
                if wait <= 0:
                    self.last_request = time.time()
                    return
            time.sleep(min(wait, 0.02))

    def get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        error = None
        for attempt in range(6):
            self._throttle()
            try:
                response = self.session.get(
                    f"https://{OKX_HOST}/api/v5/{path}",
                    params=params,
                    timeout=45,
                )
                body = response.json()
                if response.status_code == 200 and body.get("code") == "0":
                    with self.lock:
                        self.requests += 1
                    return body
                error = f"HTTP {response.status_code}: {response.text[:300]}"
                if response.status_code in (401, 403, 451):
                    break
            except Exception as exc:
                error = repr(exc)
            time.sleep(min(20, 1.0 * (2**attempt)))
        with self.lock:
            self.failures += 1
            with (self.root / "requests.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {"at": utc_now(), "path": path, "params": params, "error": error}
                    )
                    + "\n"
                )
        raise RuntimeError(f"OKX public request failed: {path} {params}: {error}")


def _install_fixed_dns() -> None:
    original = socket.getaddrinfo
    state = {"index": 0}

    def resolve(host, port, family=0, type=0, proto=0, flags=0):
        if host == OKX_HOST:
            ip = OKX_IPS[state["index"] % len(OKX_IPS)]
            try:
                return original(ip, port, family, type, proto, flags)
            except OSError:
                state["index"] += 1
                ip = OKX_IPS[state["index"] % len(OKX_IPS)]
                return original(ip, port, family, type, proto, flags)
        return original(host, port, family, type, proto, flags)

    socket.getaddrinfo = resolve


def _ms(value: str) -> int:
    import pandas as pd

    return int(pd.Timestamp(value, tz="UTC").timestamp() * 1000)


def collect_candles(
    client: PublicClient,
    symbol: str,
    start_ms: int,
    end_ms: int,
    path: str,
    kind: str,
) -> np.ndarray:
    rows = []
    cursor = end_ms
    while cursor > start_ms:
        body = client.get(
            path,
            {
                "instId": symbol,
                "bar": "5m",
                "after": cursor,
                "limit": 300,
            },
        )
        data = body.get("data", [])
        if not data:
            break
        parsed = []
        for row in data:
            timestamp = int(row[0])
            if start_ms <= timestamp < end_ms and str(row[8] if path.endswith("history-candles") else row[5]) == "1":
                if path.endswith("history-candles"):
                    parsed.append(
                        [
                            timestamp,
                            float(row[1]),
                            float(row[2]),
                            float(row[3]),
                            float(row[4]),
                            float(row[5]),
                            float(row[7]),
                        ]
                    )
                else:
                    parsed.append(
                        [
                            timestamp,
                            float(row[1]),
                            float(row[2]),
                            float(row[3]),
                            float(row[4]),
                        ]
                    )
        rows.extend(parsed)
        oldest = min(int(row[0]) for row in data)
        if oldest >= cursor:
            raise RuntimeError(f"Nonadvancing {kind} cursor for {symbol}")
        cursor = oldest
        if len(data) < 300 and oldest <= start_ms:
            break
    if not rows:
        return np.empty((0, 7 if path.endswith("history-candles") else 5), dtype=np.float64)
    array = np.asarray(rows, dtype=np.float64)
    array = array[np.argsort(array[:, 0])]
    _, unique = np.unique(array[:, 0].astype(np.int64), return_index=True)
    array = array[unique]
    return array


def collect_funding(
    client: PublicClient,
    symbol: str,
    start_ms: int,
    end_ms: int,
) -> np.ndarray:
    rows: dict[int, list[Any]] = {}
    cursor = end_ms
    while cursor > start_ms:
        body = client.get(
            "public/funding-rate-history",
            {
                "instId": symbol,
                "after": cursor,
                "limit": 100,
            },
        )
        data = body.get("data", [])
        if not data:
            break
        for row in data:
            timestamp = int(row["fundingTime"])
            if start_ms <= timestamp < end_ms:
                rows[timestamp] = [
                    timestamp,
                    float(row["realizedRate"]),
                    float(row["fundingRate"]),
                ]
        oldest = min(int(row["fundingTime"]) for row in data)
        if oldest >= cursor:
            raise RuntimeError(f"Nonadvancing funding cursor for {symbol}")
        cursor = oldest
        if len(data) < 100:
            break
    if not rows:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray([rows[key] for key in sorted(rows)], dtype=np.float64)


def collect_symbol(
    client: PublicClient,
    output: Path,
    symbol: str,
    start_ms: int,
    end_ms: int,
) -> dict[str, Any]:
    target = output / symbol
    target.mkdir(parents=True, exist_ok=True)
    candles = collect_candles(
        client,
        symbol,
        start_ms,
        end_ms,
        "market/history-candles",
        "trade_5m",
    )
    marks = collect_candles(
        client,
        symbol,
        start_ms,
        end_ms,
        "market/history-mark-price-candles",
        "mark_5m",
    )
    funding = collect_funding(client, symbol, start_ms, end_ms)
    np.savez_compressed(target / "trade_5m.npz", bars=candles)
    np.savez_compressed(target / "mark_5m.npz", bars=marks)
    np.savez_compressed(target / "funding.npz", events=funding)
    metadata = {
        "symbol": symbol,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "trade_rows": len(candles),
        "trade_first": int(candles[0, 0]) if len(candles) else None,
        "trade_last": int(candles[-1, 0]) if len(candles) else None,
        "mark_rows": len(marks),
        "mark_first": int(marks[0, 0]) if len(marks) else None,
        "mark_last": int(marks[-1, 0]) if len(marks) else None,
        "funding_rows": len(funding),
        "funding_first": int(funding[0, 0]) if len(funding) else None,
        "funding_last": int(funding[-1, 0]) if len(funding) else None,
        "synthetic_rows": 0,
        "hashes": {
            name: hashlib.sha256((target / name).read_bytes()).hexdigest()
            for name in ("trade_5m.npz", "mark_5m.npz", "funding.npz")
        },
    }
    write_json(target / "metadata.json", metadata)
    print(
        symbol,
        metadata["trade_rows"],
        metadata["mark_rows"],
        metadata["funding_rows"],
        flush=True,
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/r2.yaml")
    parser.add_argument("--start", default="2026-09-01")
    parser.add_argument("--end", default="2026-12-08")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", default="data/okx_r3_increment")
    args = parser.parse_args()
    urllib3.disable_warnings()
    _install_fixed_dns()
    config = load_config(args.config)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    start_ms, end_ms = _ms(args.start), _ms(args.end)
    client = PublicClient(output / "requests")
    symbols = list(config["source"]["symbols"])
    metadata = {}
    existing = {}
    for symbol in symbols:
        path = output / symbol / "metadata.json"
        if path.exists():
            existing[symbol] = json.loads(path.read_text(encoding="utf-8"))
    jobs = [symbol for symbol in symbols if symbol not in existing]
    with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
        futures = {
            pool.submit(
                collect_symbol,
                client,
                output,
                symbol,
                start_ms,
                end_ms,
            ): symbol
            for symbol in jobs
        }
        for future in as_completed(futures):
            symbol = futures[future]
            try:
                metadata[symbol] = future.result()
            except Exception as exc:
                metadata[symbol] = {"symbol": symbol, "error": repr(exc)}
                print("FAILED", symbol, repr(exc), flush=True)
    metadata = {**existing, **metadata}
    write_json(
        output / "manifest.json",
        {
            "created_at": utc_now(),
            "start": args.start,
            "end": args.end,
            "api_host": OKX_HOST,
            "fixed_ips": list(OKX_IPS),
            "symbols": len(symbols),
            "completed": sum("error" not in row for row in metadata.values()),
            "failed": sum("error" in row for row in metadata.values()),
            "requests": client.requests,
            "request_failures": client.failures,
            "synthetic_rows": 0,
            "metadata": metadata,
        },
    )
    print(
        json.dumps(
            {
                "completed": sum("error" not in row for row in metadata.values()),
                "failed": sum("error" in row for row in metadata.values()),
                "requests": client.requests,
                "output": str(output),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

