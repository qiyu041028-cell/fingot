# FinGOT v1.0.0 release

## Released variant

`Round10 Weekly Rolling v9` is the only economic acceptance variant in this
release. The release does not roll back to Repaired R2, Round8, Round9, or other
historical prototypes. Historical reports and source code are retained for
provenance, but their fixed-window results are not presented as the release
headline.

## Published engineering artifacts

- `configs/r2_round10_spo.yaml`
- `artifacts/r2/llm/program_round8_insession.json`
- `artifacts/r2/rolling/round10_weekly_causal_v16/initial_model/model.pt`
- `artifacts/r2/rolling/round10_weekly_causal_v16/initial_model/stats.json`
- `artifacts/r2/rolling/round10_weekly_causal_v16/initial_model/tokenizer.json`
- `artifacts/r2/rolling/round10_weekly_causal_walk_v9/rolling_summary.json`
- `artifacts/r2/rolling/round10_weekly_causal_walk_v9/continuous_ledger.parquet`
- `artifacts/r2/rolling/round10_weekly_causal_walk_v9/update_*/model.pt`
- `artifacts/r2/rolling/round10_weekly_causal_walk_v9/update_*/rolling_metadata.json`
- `artifacts/r2/rolling/round10_weekly_causal_walk_v9/update_*/training_history.csv`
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
