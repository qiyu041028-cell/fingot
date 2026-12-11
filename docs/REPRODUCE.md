# Reproducing FinGOT v1.0

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[gpu,data,dev]"
export PYTHONPATH=src
python -m pytest -q
```

The release-artifact check is independent of raw data:

```bash
python scripts/make_release_assets.py --verify-only
```

It verifies 23 successful updates, 161 ledger rows, LP success, account
compounding, dollar costs, final equity, and the operator provenance.

## Public data download

The research panel is not redistributed. The downloader calls public OKX
endpoints and writes the historical layout expected by `r2_data.py`.

```bash
python scripts/download_okx_panel.py \
  --config configs/r2_round10_spo.yaml \
  --start 2024-11-01 \
  --end 2026-12-09 \
  --mark-bar 1m \
  --workers 2
```

Outputs:

```text
data/okx_swap/price_50_24m_risk_complete/<symbol>.npz
data/okx_swap/risk_50_24m/<symbol>_funding.csv
data/okx_swap/risk_50_24m/<symbol>_mark-price_1m.npz
data/okx_download_manifest.json
```

The 1-minute mark series matches the audited research input and is large. The
optional `--mark-bar 5m` reduces download time but can change mark fallbacks and
therefore is not an exact reproduction.

## Prepare the causal panel

```bash
python scripts/r2_prepare.py --config configs/r2_round10_spo.yaml
```

This fits normalization and RVQ only on the training boundary, builds local
features, causal graph features, 4/12/24/72-hour labels, split indices, and the
processed memmap panel.

## Train the initial cutoff

```bash
python scripts/r10_rolling_walkforward.py \
  --config configs/r2_round10_spo.yaml \
  --program artifacts/r2/llm/program_round8_insession.json \
  --processed artifacts/r2/processed_extended \
  --initial \
  --output artifacts/r2/rolling/v1.0_initial
```

This uses the fixed initial cutoff and writes checkpoints, tokenizer/normalization,
training history, gradient history, and `initial_model/model.pt`.

## Run weekly rolling walk-forward

```bash
python scripts/r10_rolling_walkforward.py \
  --config configs/r2_round10_spo.yaml \
  --program artifacts/r2/llm/program_round8_insession.json \
  --processed artifacts/r2/processed_extended \
  --initial-run artifacts/r2/rolling/v1.0_initial/initial_model \
  --output artifacts/r2/rolling/v1.0_walk
```

Outputs include each update's model, metadata, histories, a continuous account
ledger, and a rolling summary.

## Release artifacts

Do not regenerate figures with new data before changing the release version.
For the released v1.0 artifacts:

```bash
python scripts/make_release_assets.py
```

The manifest hashes every intentionally published result/model file. Checksums
are in `results/MANIFEST.json`.

## Offline model execution

No LLM API is required to build or run the released model. Load
`artifacts/r2/llm/program_round8_insession.json`, construct the Transformer with
the initial model's frozen `stats.json` and `tokenizer.json`, then load
`initial_model/model.pt`. The walkthrough notebook demonstrates this path.
