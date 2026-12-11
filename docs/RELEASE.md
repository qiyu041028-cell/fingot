# FinGOT v1.0.0 release

## Released variant

`Round10 Weekly Rolling v10` is the only economic acceptance variant in this
release. It is the corrected causal rerun after the release audit. The release
does not roll back to Repaired R2, Round8, Round9, or other historical
prototypes, and it does not retain the superseded positive v9 result as an
acceptance metric.

## Published engineering artifacts

- `configs/r2_round10_spo.yaml`
- `artifacts/r2/llm/program_round8_insession.json`
- `artifacts/r2/rolling/round10_weekly_causal_v17/initial_model/model.pt`
- `artifacts/r2/rolling/round10_weekly_causal_v17/initial_model/stats.json`
- `artifacts/r2/rolling/round10_weekly_causal_v17/initial_model/tokenizer.json`
- `artifacts/r2/rolling/round10_weekly_causal_walk_v10/rolling_summary.json`
- `artifacts/r2/rolling/round10_weekly_causal_walk_v10/continuous_ledger.parquet`
- `artifacts/r2/rolling/round10_weekly_causal_walk_v10/update_*/model.pt`
- `artifacts/r2/rolling/round10_weekly_causal_walk_v10/update_*/rolling_metadata.json`
- `artifacts/r2/rolling/round10_weekly_causal_walk_v10/update_*/training_history.csv`
- `scripts/r10_rolling_walkforward.py`
- `scripts/make_release_assets.py`
- `results/figures/architecture.png`
- `results/figures/rolling_dashboard.png`
- `results/MANIFEST.json`

The large original `artifacts/` tree remains local. Epoch checkpoints, duplicate
stage checkpoints, and historical experiments are not uploaded.

## Operator provenance

The release program says explicitly:

```json
{
  "constructor": "Codex in-session LLM construction",
  "external_provider_status": 401,
  "deterministic_fallback": false
}
```

This must not be described as a successful external provider call. The program
is already generated, compiled, and embedded in model construction, so offline
execution does not need an API key.

## Release checks

1. `python -m pytest -q`
2. `python scripts/make_release_assets.py --verify-only`
3. Notebook execution for frozen artifact inspection.
4. Search for absolute paths, API keys, auth files, caches, and accidental
   raw-data files.
5. Causal drift uses only the prior matured realized return; future labels and
   future-label masks cannot select the LP universe.
