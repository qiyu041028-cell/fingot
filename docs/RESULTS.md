# Round10 Weekly Rolling v10 corrected results

## Primary retrospective result

The released result is a continuous weekly walk-forward account, not a fixed
model stress test and not a fully independent blind test.

| Item | Value |
|---|---:|
| Decision interval | 2026-07-01 to 2026-12-06 |
| Initial equity | 100,000.00 USDT |
| Final equity | 82,392.19 USDT |
| Net return | -17.6078% |
| Sharpe | -1.5366 |
| Maximum drawdown | -20.4399% |
| Decisions | 159 |
| Mean turnover | 0.459931 |
| Trade coverage | 1.000000 |
| Weekly updates | 23 / 23 |
| LP solved | 161 / 161 |

## Monthly return

| Month | Compounded net return |
|---|---:|
| 2026-07 | -5.0519% |
| 2026-08 | 2.9672% |
| 2026-09 | -7.9579% |
| 2026-10 | -5.1982% |
| 2026-11 | -0.0157% |
| 2026-12 through Dec. 6 | -3.4025% |

## Dollar attribution

The accounting multiplies per-period return fractions by the pre-period equity:

| Component | USDT |
|---|---:|
| Funding | -1,345.96 |
| Fee | 3,327.42 |
| Half spread | 1,330.97 |
| Impact | 3,327.42 |
| Total trading cost | 7,985.81 |

## Source of truth

- `artifacts/r2/rolling/round10_weekly_causal_walk_v10/rolling_summary.json`
- `artifacts/r2/rolling/round10_weekly_causal_walk_v10/continuous_ledger.parquet`
- `artifacts/r2/rolling/round10_weekly_causal_walk_v10/update_*/model.pt`
- `artifacts/r2/rolling/round10_weekly_causal_walk_v10/update_*/rolling_metadata.json`

`scripts/make_release_assets.py --verify-only` checks update count, ledger
length, LP status, compounding, dollar costs, final equity, and operator
provenance.

## Required interpretation

This is the corrected causal result, not the superseded positive v9 result. The
period was observed during iterative development, so it is retrospective
development evidence rather than a fresh independent blind sample. It should not
be interpreted as proof of future profitability, live tradability, or production
readiness.
