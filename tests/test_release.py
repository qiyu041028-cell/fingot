from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "artifacts/r2/rolling/round10_weekly_causal_walk_v10"
INITIAL_DIR = ROOT / "artifacts/r2/rolling/round10_weekly_causal_v17/initial_model"


def test_release_config_is_portable_and_offline() -> None:
    config = yaml.safe_load((ROOT / "configs/r2_round10_spo.yaml").read_text())
    assert config["source"]["root"] == "."
    assert config["llm"]["enabled"] is False
    assert "auth_file" not in config["llm"]


def test_release_operator_provenance() -> None:
    payload = json.loads((ROOT / "artifacts/r2/llm/program_round8_insession.json").read_text())
    program = payload["program"]
    assert program["parameter_count"] == 4756
    assert program["provenance"]["constructor"] == "Codex in-session LLM construction"
    assert program["provenance"]["external_provider_status"] == 401
    assert program["provenance"]["deterministic_fallback"] is False
    assert payload["contract"]["status"] == "PASS"


def test_frozen_initial_model_contract() -> None:
    assert (INITIAL_DIR / "model.pt").stat().st_size > 1_000_000
    stats = json.loads((INITIAL_DIR / "stats.json").read_text())
    tokenizer = json.loads((INITIAL_DIR / "tokenizer.json").read_text())
    history = pd.read_csv(INITIAL_DIR / "training_history.csv")
    assert stats["primary_horizon_hours"] == 24
    assert stats["split_summary"]["train"]["last_anchor"].startswith("2026-06-30")
    assert tokenizer["fit_split"] == "train_only"
    assert not history.empty


def test_rolling_v10_account_and_updates() -> None:
    summary = json.loads((RESULT_DIR / "rolling_summary.json").read_text())
    ledger = pd.read_parquet(RESULT_DIR / "continuous_ledger.parquet")
    assert len(summary["updates"]) == 23
    assert all(row["success"] for row in summary["updates"])
    assert summary["ledger_rows"] == 159
    assert bool(ledger["lp_solved"].all())
    assert np.allclose(
        ledger["previous_equity"] * (1 + ledger["net_return"]),
        ledger["equity"],
        rtol=1e-12,
        atol=1e-8,
    )
    dollar_cost = (
        ledger["fee"] * ledger["previous_equity"]
        + ledger["spread"] * ledger["previous_equity"]
        + ledger["impact"] * ledger["previous_equity"]
    ).sum()
    reported_cost = summary["total_fee"] + summary["total_spread"] + summary["total_impact"]
    assert np.isclose(dollar_cost, reported_cost, rtol=1e-10)
    assert np.isclose(ledger["equity"].iloc[-1], summary["final_equity"])
    assert len(list(RESULT_DIR.glob("update_*/model.pt"))) == 23


def test_release_manifest_files_exist_and_match() -> None:
    manifest_path = ROOT / "results/MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["release"] == "v1.0.1"
    assert manifest["variant"] == "round10_weekly_causal_walk_v10"
    assert len(manifest["files"]) >= 80
    for item in manifest["files"]:
        path = ROOT / item["path"]
        assert path.exists(), item["path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == item["sha256"]


def test_release_figures_and_notebook_are_valid() -> None:
    for path in (
        ROOT / "results/figures/architecture.png",
        ROOT / "results/figures/architecture.svg",
        ROOT / "results/figures/rolling_dashboard.png",
        ROOT / "notebooks/fingot_walkthrough.ipynb",
    ):
        assert path.exists()
    notebook = json.loads((ROOT / "notebooks/fingot_walkthrough.ipynb").read_text())
    assert len(notebook["cells"]) >= 20
    errors = [
        output
        for cell in notebook["cells"]
        for output in cell.get("outputs", [])
        if output.get("output_type") == "error"
    ]
    assert not errors


def test_release_documents_do_not_contain_local_secrets_or_paths() -> None:
    paths = [
        ROOT / "README.md",
        ROOT / "README.zh-CN.md",
        ROOT / "docs/ARCHITECTURE.md",
        ROOT / "docs/RESULTS.md",
        ROOT / "docs/REPRODUCE.md",
        ROOT / "docs/RELEASE.md",
        ROOT / "configs/r2_round10_spo.yaml",
    ]
    forbidden = ("C:/Users/Administrator", "D:/codex_project", "auth.json", "gho_", "sk-")
    for path in paths:
        text = path.read_text(encoding="utf-8").lower()
        for token in forbidden:
            assert token.lower() not in text, f"{path}: {token}"


@pytest.mark.parametrize("path", [
    ROOT / "README.md",
    ROOT / "README.zh-CN.md",
    ROOT / "docs/RESULTS.md",
])
def test_release_boundary_is_stated(path: Path) -> None:
    text = path.read_text(encoding="utf-8").lower()
    if path.name == "README.zh-CN.md":
        assert "回顾性" in text
        assert "独立盲测" in text
    else:
        assert "retrospective" in text
        assert "independent blind test" in text
