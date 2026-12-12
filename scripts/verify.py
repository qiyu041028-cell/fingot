"""Offline verification. Run from the release root."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fingot.llm_ops import load_program
from fingot.utils import load_config
from r10_rolling_walkforward import build_model


def verify():
    for name, digest in json.loads(Path("results/MANIFEST.json").read_text()).items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    run = Path("artifacts/r2/rolling/v16_r2")
    op = Path("artifacts/r2/final_repaired/operator_program.json")
    assert load_program(op).sha256 == json.loads(op.read_text())["program"]["sha256"]
    cfg = load_config("configs/v16_r2.yaml")
    assert cfg["training"]["economic_cost"] == cfg["portfolio"]["lp_turnover_cost"] == .006
    assert cfg["optimizer"]["lp_max_turnover"] == cfg["training"]["spo_max_turnover"] == .30
    assert [cfg["portfolio"][key] for key in ("fee_bps","half_spread_bps","impact_bps")] == [5,2,5]
    model = build_model(cfg, run/"initial_model", str(op), torch.device("cpu"))
    assert sum(p.numel() for p in model.parameters()) == 453906
    folders = [run/"initial_model", *sorted(run.glob("update_*"))]
    assert len(folders) == 24
    prior = None
    for folder in folders:
        start = torch.load(folder/"initial_model.pt", map_location="cpu", weights_only=True)["state_dict"]
        if prior is not None:
            assert all(torch.equal(start[k],t) for k,t in prior.items())
        model.load_state_dict(start)
        ck = torch.load(folder/"model.pt", map_location="cpu", weights_only=True)
        prior = ck["state_dict"]
        model.load_state_dict(prior)
        assert all(torch.isfinite(t).all() for t in prior.values())
        assert any(not torch.equal(start[k],t) for k,t in prior.items())
        meta = json.loads((folder/"rolling_metadata.json").read_text())
        assert meta["training_lp_retries"] == 0 and ck["best_epoch"] == meta["best_epoch"]
        h = pd.read_csv(folder/"training_history.csv")
        assert len(h) == meta["epochs_ran"] and np.isfinite(h.train_loss).all()
    d = pd.read_parquet(run/"continuous_ledger.parquet")
    p = pd.read_parquet(run/"positions.parquet")
    assert p.index.equals(pd.DatetimeIndex(d.anchor_timestamp)) and list(p.columns) == cfg["source"]["symbols"]
    assert len(d) == 159 and d.lp_solved.all() and (d.planned_turnover-d.forced_turnover <= .300001).all()
    assert (p.sum(axis=1).abs()<1e-6).all() and p.abs().values.max() <= .100001
    assert p.abs().sum(axis=1).max() <= 1.000001
    for key, rate in [("fee",5),("spread",2),("impact",5)]:
        np.testing.assert_allclose(d[key],d.turnover*rate/10000)
    net = d.price_return + d.funding_return - d.turnover*.0012
    capital = np.r_[100000., 100000.*(1+net).cumprod()]
    np.testing.assert_allclose(capital[1:], d.equity, atol=1e-7, rtol=0)
    ratios = [capital[-1]/capital[0]-1,net.mean()/net.std(ddof=0)*365**.5,
              (capital/np.maximum.accumulate(capital)-1).min()]
    np.testing.assert_allclose(ratios,[.21669172274480486,2.1103541728073414,-.08000102579997348])
    month = pd.read_csv("results/monthly.csv")
    np.testing.assert_allclose(month.net,(1+net).groupby(d.anchor_timestamp.dt.strftime("%Y-%m")).prod()-1)
    print("Verified v16_r2, 24 model snapshots, 159 settlements",ratios)


if __name__ == "__main__":
    verify()
