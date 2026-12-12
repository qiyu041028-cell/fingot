"""Small timing and funding regressions that do not require exchange files."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fingot.r2_data import build_targets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import repair_funding_cashflows as funding
from r10_rolling_walkforward import select_splits


def test_delayed_entry_and_exit():
    bars = np.ones((292, 1, 6))
    bars[1, 0, 0] = 500
    bars[2, 0, 0] = 100
    bars[290, 0, 0] = 105
    panel = dict(bars=bars, timestamps=np.arange(292), symbols=["A"],
                 present=np.ones((292, 1), dtype=bool))
    y, mask = build_targets(panel, np.array([0, 2]), [24])
    np.testing.assert_allclose(y[0, 0, 0], .05)
    assert not mask[1, 0, 0]


def test_funding_cost_uses_event_open_and_signed_rate(tmp_path, monkeypatch):
    times = np.arange(300) * 300000
    bars = np.full((300, 2, 6), 100.)
    marks = np.full((300, 2, 4), np.nan)
    marks[12, 0, 0] = 110.
    marks[12, 0, 3] = 10000.
    bars[12, 1, 0] = 90.
    bars[12, 1, 3] = 10000.
    for name, value in dict(timestamps=times, bars=bars, marks=marks, funding_cumulative=np.zeros((300, 2)), anchor_bar=[0]).items():
        np.save(tmp_path / (name + ".npy"), value)
    (tmp_path / "stats.json").write_text('{"symbols":["A","B"],"primary_horizon_index":2}')
    def events(symbol, config):
        rate = .001 if symbol == "A" else -.001
        return times[[0, 12]], np.array([.99, rate])
    monkeypatch.setattr(funding, "funding_events", events)
    funding.repair(tmp_path, str(ROOT / "configs/v16_r2.yaml"))
    costs = np.load(tmp_path / "funding_cashflows.npy")[0]
    np.testing.assert_allclose(costs, [.0011, -.0009])
    np.testing.assert_allclose(-np.array([.5, -.5]) @ costs, -.001)


def test_maturity_includes_execution_delay(tmp_path):
    start = pd.Timestamp("2026-01-01", tz="UTC")
    times = start.value // 10**6 + np.arange(100 * 288) * 300000
    anchors = np.arange(287, len(times), 288)
    for name, values in dict(timestamps=times, anchor_time=times[anchors], anchor_bar=anchors,
                             train_indices=np.arange(len(anchors)), validation_indices=np.array([], dtype=int),
                             holdout_indices=np.array([], dtype=int)).items():
        np.save(tmp_path / (name + ".npy"), values)
    cutoff = int(times[anchors[95]])
    train, valid = select_splits(tmp_path, cutoff, 90, 40, 72, 12)
    assert train[-1] == 51 and valid[-1] == 91
    assert times[anchors[valid[-1]] + 866] <= cutoff < times[anchors[92] + 866]


def test_future_market_shock_cannot_change_features(tmp_path):
    from fingot.r2_data import build_anchor_features, build_graphs, build_local_features

    rng = np.random.default_rng(18)
    n = 9500
    bars = rng.lognormal(size=(n, 5, 6))
    panel = dict(symbols=list("ABCDE"), bars=bars, timestamps=np.arange(n) * 300000,
                 funding_cumulative=rng.normal(size=(n, 5)).cumsum(axis=0),
                 present=np.ones((n, 5), bool))
    anchors = np.arange(8700, 9400, 12)
    def compute():
        local = build_local_features(panel)
        state, _, liquidity, _ = build_anchor_features(panel, {}, anchors)
        build_graphs(panel, anchors, state, tmp_path / "edges.npy", 168)
        return local[:anchors[-1]+1], state, liquidity, np.load(tmp_path / "edges.npy")

    expected = compute()
    future = slice(anchors[-1] + 1, None)
    bars[future] *= 100
    panel["funding_cumulative"][future] += 200
    panel["present"][future] = False
    for before, after in zip(expected, compute()):
        np.testing.assert_array_equal(before, after)
