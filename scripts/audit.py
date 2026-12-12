"""Audit the delayed execution run. Run from the repository root with PYTHONPATH=src."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fingot.r2_training import R2Dataset
from fingot.utils import load_config
from r10_rolling_walkforward import build_model, predict_row, lp_decide, select_splits


PANEL = Path("artifacts/r2/processed_v15")
RUN = Path("artifacts/r2/rolling/v16_r2")
CONFIG = load_config("configs/v16_r2.yaml")
PROGRAM = "artifacts/r2/final_repaired/operator_program.json"


def array(name):
    return np.load(PANEL / (name + ".npy"), mmap_mode="r")


def verify_transforms():
    ids = array("fit_indices")
    stats = json.loads((PANEL / "stats.json").read_text())
    tok = json.loads((PANEL / "tokenizer.json").read_text())
    mask = array("causal_node_mask")
    for name, data in [("local", "local_seq"), ("edge", "graph_raw"), ("state", "state_raw")]:
        source = array(data)
        n = 0
        total = squares = 0
        for start in range(0, len(ids), 64):
            rows = ids[start:start+64]
            valid = mask[rows]
            if name == "edge":
                valid = valid[:, :, None] & valid[:, None, :]
            x = source[rows][valid].reshape(-1, source.shape[-1]).astype(float)
            x = x[np.isfinite(x).all(1)]
            n += len(x)
            total = total + x.sum(0)
            squares = squares + (x*x).sum(0)
        mean = total/n
        scale = np.maximum(squares/n - mean**2, 1e-12)**.5
        for suffix, value in [("mean", mean), ("scale", scale)]:
            np.testing.assert_allclose(stats[name+"_"+suffix], value, atol=1e-7, rtol=1e-6)
    x = array("state_raw")[ids][mask[ids]]
    x = x[np.isfinite(x).all(1)]
    z = ((x - np.array(stats["state_mean"], np.float32)) / np.array(stats["state_scale"], np.float32)).astype(float)
    np.testing.assert_allclose(z.mean(0), tok["mean"], atol=1e-7)
    np.testing.assert_allclose(z.std(0).clip(min=1e-6), tok["scale"], atol=1e-7)
    from scipy.cluster.vq import vq
    normalized = (z-tok["mean"])/tok["scale"]
    c = np.asarray(tok["level1_centers"])
    resid = normalized - c[vq(normalized, c)[0]]
    np.testing.assert_allclose(resid.std(0).clip(min=1e-6), tok["residual_scale"], atol=1e-7)
    for folder in sorted(RUN.glob("*/model.pt")):
        for file in ("stats.json","tokenizer.json"):
            saved = json.loads((folder.parent/file).read_text())
            current = json.loads((PANEL/file).read_text())
            for obj in (saved,current):
                obj.pop("created_at", None)
            assert saved == current, file
    print("Checked frozen transforms and 24 snapshots")


def check_windows():
    anchors = array("anchor_time")
    bars = array("anchor_bar")
    times = array("timestamps")
    assert np.all(np.diff(times) == 300000)
    np.testing.assert_array_equal(anchors, times[bars])
    np.testing.assert_array_equal(array("causal_trade_mask"), array("present")[bars])
    history = np.logical_and.reduce([array("present")[bars - i] for i in range(24)])
    np.testing.assert_array_equal(history, array("causal_node_mask"))
    dates = [pd.Timestamp("2026-06-30 23:55", tz="UTC"), *pd.date_range(
        "2026-07-03", "2026-12-04", freq="W-FRI", tz="UTC")]
    for number, date in enumerate(dates):
        cutoff = date.value // 10**6
        days = 40 if number else 60
        train, valid = select_splits(PANEL, cutoff, 365, days, 72, 12)
        # Independently compute wall-clock exits, including both five-minute offsets.
        exits = anchors + (72 * 60 + 10) * 60000
        assert exits[train].max() < cutoff - days * 86400000 <= anchors[valid].min()
        assert exits[valid].max() <= cutoff
        folder = RUN / (date.strftime("update_%Y%m%d_%H%M") if number else "initial_model")
        if (folder / "model.pt").exists():
            daily = train[pd.to_datetime(anchors[train], unit="ms", utc=True).hour == 23]
            np.testing.assert_array_equal(daily, np.load(folder / "economic_train_indices.npy"))
            h = pd.read_csv(folder / "training_history.csv")
            assert np.isfinite(h[["train_loss", "selection_score", "spo_loss"]]).all().all()
            assert (h.loc[h.stage == "economic_finetune", "economic_rebalance_rows"] == len(daily)).all()
        if not number:
            np.testing.assert_array_equal(train, array("fit_indices"))
            stats = json.loads((PANEL / "stats.json").read_text())
            values = array("targets")[train][history[train]]
            np.testing.assert_array_equal(values[np.isfinite(values).all(1)].std(0), stats["target_scale"])
            last = pd.Timestamp(int(exits[train].max()), unit="ms", tz="UTC").isoformat()
    return last


def raw_prices(path):
    with np.load(path) as f:
        bars = f["bars"]
    return pd.Series(bars[:, 1].astype(np.float32).astype(float), index=bars[:, 0].astype(np.int64))


def independent_panel(root):
    """Use timestamp joins on the original files, without the training panel builder."""
    source = CONFIG["source"]
    risk = root / source["risk_dir"]
    t = array("anchor_time")
    ix = np.flatnonzero((t >= pd.Timestamp("2026-07-01", tz="UTC").value // 10**6)
                        & (t < pd.Timestamp("2026-12-07", tz="UTC").value // 10**6)
                        & (t % 86400000 == 86100000))
    entry = t[ix] + 600000
    assert len(ix) == 159 and np.all(np.diff(entry) == 86400000)
    end = entry + 86400000
    prices, marked, cost = [np.zeros((len(ix), len(source["symbols"]))) for _ in range(3)]
    mark_count = fallback_count = 0
    for j, symbol in enumerate(source["symbols"]):
        inc = Path(source["increment_dir"]) / symbol
        base = raw_prices(root / source["price_dir"] / (symbol + ".npz"))
        extra = raw_prices(inc / "trade_5m.npz")
        opens = pd.concat([base, extra.loc[extra.index > base.index[-1]]])
        start = opens.reindex(entry).to_numpy()
        prices[:, j] = opens.reindex(end).to_numpy() / start - 1
        marked[:, j] = opens.reindex(end - 300000).to_numpy() / start - 1
        original = pd.read_csv(risk / (symbol + "_funding.csv")).set_index("fundingTime").realizedRate
        with np.load(inc / "funding.npz") as f:
            events = f["events"]
        rates = pd.concat([original, pd.Series(events[:, 1], index=events[:, 0].astype(np.int64))])
        rates = rates[~rates.index.duplicated()].sort_index()
        rates = rates.loc[(rates.index > entry[0]) & (rates.index <= end[-1])]
        assert (rates.index % 3600000 == 0).all()
        path = risk / (symbol + "_mark-price_1m.npz")
        old = raw_prices(path) if path.exists() else pd.Series(dtype=float)
        more = raw_prices(inc / "mark_5m.npz")
        marks = pd.concat([old, more.loc[more.index > pd.Timestamp("2026-09-30 23:55", tz="UTC").value // 10**6]])
        quotes = marks[~marks.index.duplicated()].reindex(rates.index)
        mark_count += int(quotes.notna().sum())
        fallback_count += int(quotes.isna().sum())
        quotes = quotes.fillna(opens.reindex(rates.index))
        # A positive rate debits a long. Index each event to the position holding it.
        day = np.searchsorted(end, rates.index)
        assert (rates.index <= end[day] - 300000).all()
        np.add.at(cost[:, j], day, rates.to_numpy() * quotes.to_numpy() / start[day])
    for observed, expected in [(array("targets")[ix, :, 2], prices),
                               (array("pretrade_returns")[ix], marked),
                               (array("funding_cashflows")[ix], cost)]:
        available = array("causal_trade_mask")[ix]
        np.testing.assert_allclose(observed[available], expected[available], atol=1e-8, rtol=1e-6)
    print(f"Raw event checks: {mark_count} mark opens, {fallback_count} trade opens")
    return ix, prices, marked, cost, mark_count, fallback_count


def audit(root):
    from fingot.utils import sha256_file
    for name, digest in json.loads(Path("results/INPUTS.json").read_text()).items():
        path = Path(name) if name.startswith("data/okx_r3_increment/") else root / name
        assert sha256_file(path) == digest, name
    latest = check_windows()
    verify_transforms()
    ix, prices, marked, cost, marks, fallbacks = independent_panel(root)
    summary = json.loads((RUN / "rolling_summary.json").read_text())
    ledger = pd.read_parquet(RUN / "continuous_ledger.parquet")
    holdings = pd.read_parquet(RUN / "positions.parquet")
    assert list(holdings.columns) == CONFIG["source"]["symbols"]
    assert holdings.index.tolist() == ledger.anchor_timestamp.tolist()
    assert ledger.lp_solved.all()
    np.testing.assert_array_equal(ledger.anchor_index, ix)
    assert (ledger.entry_timestamp == ledger.anchor_timestamp + pd.Timedelta(minutes=10)).all()
    updates = summary["updates"]
    assert len(updates) == 23 and all(u["success"] for u in updates)
    cutoffs = pd.date_range("2026-07-03", "2026-12-04", freq="W-FRI", tz="UTC")
    assert [pd.Timestamp(u["cutoff"]) for u in updates] == list(cutoffs)
    device = torch.device(args.device or json.loads((RUN / "initial_summary.json").read_text())["device"])
    model = build_model(CONFIG, PANEL, PROGRAM, device)
    dataset = R2Dataset(PANEL, ix, 2, False)
    scale = json.loads((PANEL / "stats.json").read_text())["target_scale"][2]
    saved = RUN / "forecast_diagnostics.npz"
    frozen = dict(np.load(saved)) if saved.exists() else None
    assert sum(p.numel() for p in model.parameters()) == 453906
    errors = np.zeros(3)
    raw_rows = []
    previous = np.zeros(50)
    replay_previous = previous.copy()
    execution = np.zeros(50)
    capital = [100000.]
    last = None
    weights = None
    nets = []
    for k, row in enumerate(ledger.itertuples()):
        active = cutoffs[cutoffs <= row.anchor_timestamp]
        folder = RUN / (active[-1].strftime("update_%Y%m%d_%H%M") if len(active) else "initial_model")
        if folder != last:
            if last is not None:
                start = torch.load(folder / "initial_model.pt", map_location="cpu", weights_only=True)["state_dict"]
                assert all(torch.equal(start[key], value) for key, value in weights.items())
            weights = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)["state_dict"]
            if last is not None:
                assert any(not torch.equal(start[key], value) for key, value in weights.items())
            model.load_state_dict(weights)
            last = folder
        i = row.anchor_index
        prediction = predict_row(model, dataset, i, device)
        if frozen:
            observed = (prediction["mu"][0], prediction["prior"][0]*model.prior_gate.detach().cpu().numpy(), prediction["funding_prediction"][0])
            for j, (name, obs) in enumerate(zip(("mu","prior","fund"),observed)):
                errors[j] = max(errors[j], abs(obs-frozen[name][k]).max())
                np.testing.assert_allclose(obs, frozen[name][k], atol=(.0005, .00001, .000002)[j])
        # Deliberately remove all label fields before replaying this decision.
        signals = {key: prediction[key] for key in ("mu", "funding_prediction", "trade_mask")}
        w, _, status = lp_decide(signals, dataset.liquidity[i], replay_previous, CONFIG, scale)
        assert status["solved"]
        actual = holdings.iloc[k].to_numpy()
        np.testing.assert_allclose(w, actual, atol=1e-7)
        assert abs(actual.sum()) < 1e-6 and abs(actual).sum() <= 1.000001 and abs(actual).max() <= .100001
        assert abs(actual - previous).sum() <= CONFIG["optimizer"]["lp_max_turnover"] + 1e-6 + status["forced_turnover"]
        held = abs(actual) > 1e-10
        assert np.isfinite(np.stack([prices[k], cost[k], marked[k]])[:, held]).all()
        # Recompute settlement from original quotes and signed rates, not from model labels.
        ret = np.nan_to_num(prices[k])
        quote = np.nan_to_num(marked[k])
        pnl = float(actual @ ret)
        funding = float(-actual @ np.nan_to_num(cost[k]))
        traded = abs(actual - execution).sum()
        fees = traded * np.array([5., 2., 5.]) / 1e4
        net = pnl + funding - fees.sum()
        np.testing.assert_allclose(
            [pnl, funding, traded, *fees, net, abs(actual).sum(), actual.sum(), abs(actual - previous).sum()],
            [row.price_return, row.funding_return, row.turnover, row.fee, row.spread, row.impact,
             row.net_return, row.gross_exposure, row.net_exposure, row.planned_turnover], atol=2e-7)
        capital.append(capital[-1] * (1 + net))
        raw_rows.append([pnl, funding, traded, *fees, net])
        nets.append(net)
        execution = actual * (1 + ret) / (1 + net)
        previous = actual * (1 + quote) / (1 + actual @ quote + funding - fees.sum())
        # Use stored feature precision only for deterministic checkpoint replay.
        rounded = quote.astype(np.float32)
        replay_previous = actual * (1 + rounded) / (1 + (actual @ rounded + row.funding_return - row.fee - row.spread - row.impact))
    np.testing.assert_allclose(capital[1:], ledger.equity, rtol=0, atol=.05)
    np.testing.assert_allclose(capital[:-1], ledger.previous_equity, rtol=0, atol=.05)
    dd = min(np.array(capital) / np.maximum.accumulate(capital) - 1)
    sharpe = np.mean(nets) / np.std(nets) * np.sqrt(365)
    np.testing.assert_allclose([dd, sharpe, capital[-1] / capital[0] - 1],
                               [summary["max_drawdown"], summary["sharpe"], summary["total_return"]], atol=1e-5)
    result = dict(last_fit_exit=latest, windows=24, weekly_updates=len(updates), days=len(ix),
                  mark_open_events=marks, trade_open_events=fallbacks, raw_equity=capital[-1],
                  max_equity_error_usdt=max(abs(ledger.equity - capital[1:])),
                  max_drawdown=dd, sharpe=sharpe, checks="passed")
    daily = pd.DataFrame(raw_rows, columns=["price","funding","turn","fee","spread","impact","net"])
    daily["equity"] = capital[:-1]
    daily["month"] = ledger.anchor_timestamp.dt.strftime("%Y-%m").values
    rolling = daily.net.rolling(30)
    rolling_sr = rolling.mean() / rolling.std() * np.sqrt(365)
    other = dict(daily_mean_bp=daily.net.mean()*1e4, daily_vol_annual=daily.net.std(ddof=0)*np.sqrt(365),
                 average_turnover=daily.turn.mean(), trade_coverage=(daily.turn>1e-10).mean(),
                 lp_solved_fraction=1., rolling_30d_sharpe_min=rolling_sr.min(),
                 rolling_30d_sharpe_mean=rolling_sr.mean(), rolling_30d_sharpe_max=rolling_sr.max())
    for key, value in other.items():
        np.testing.assert_allclose(value,summary[key],atol=.0001,err_msg=key)
    for key in ["funding","fee","spread","impact"]:
        np.testing.assert_allclose(daily[key] @ daily.equity,summary["total_"+key],atol=.01)
    for month, g in daily.groupby("month"):
        rec = summary["monthly"][month]
        np.testing.assert_allclose([(1+g.net).prod()-1,g.price.sum(),g.funding.sum(),g.turn.mean()],
                                   [rec[k] for k in ("net","price","funding","turnover")],atol=1e-6)
        np.testing.assert_allclose((g.fee+g.spread+g.impact) @ g.equity,rec["cost"],atol=.01)
    print("Maximum deviations for price, gated prior and funding", errors)

    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", default=".", type=Path)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--config", default="configs/v16_r2.yaml")
    parser.add_argument("--program", default=PROGRAM)
    parser.add_argument("--device", choices=["cuda", "cpu"])
    parser.add_argument("--panel", type=Path, default=PANEL)
    args = parser.parse_args()
    PANEL = args.panel
    RUN, CONFIG, PROGRAM = args.run, load_config(args.config), args.program
    audit(args.source_root)
