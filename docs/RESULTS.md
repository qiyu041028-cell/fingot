# Round10 Weekly Rolling v9 results

## Primary retrospective result

The released result is a continuous weekly walk-forward account, not a fixed
model stress test and not a fully independent blind test.

| Item | Value |
|---|---:|
| Decision interval | 2026-07-01 to 2026-12-08 |
| Initial equity | 100,000.00 USDT |
| Final equity | 112,427.35 USDT |
| Net return | 12.4273% |
| Sharpe | 1.2189 |
| Maximum drawdown | -13.9123% |
| Decisions | 161 |
| Mean turnover | 0.4459 |
| Trade coverage | 0.987578 |
| Weekly updates | 23 / 23 |
| LP solved | 161 / 161 |

## Monthly return

| Month | Compounded net return |
|---|---:|
| 2026-07 | 3.6500% |
| 2026-08 | 3.1127% |
| 2026-09 | -2.2010% |
| 2026-10 | -3.1839% |
| 2026-11 | 1.2671% |
| 2026-12 through Dec. 8 | 9.7084% |

## Dollar attribution

The accounting multiplies per-period return fractions by the pre-period equity:

| Component | USDT |
|---|---:|
| Funding | -2,844.01 |
| Fee | 3,712.35 |
| Half spread | 1,484.94 |
| Impact | 3,712.35 |
| Total trading cost | 8,909.64 |

## Source of truth

- `artifacts/r2/rolling/round10_weekly_causal_walk_v9/rolling_summary.json`
- `artifacts/r2/rolling/round10_weekly_causal_walk_v9/continuous_ledger.parquet`
- `artifacts/r2/rolling/round10_weekly_causal_walk_v9/update_*/model.pt`
- `artifacts/r2/rolling/round10_weekly_causal_walk_v9/update_*/rolling_metadata.json`

`scripts/make_release_assets.py --verify-only` checks update count, ledger
length, LP status, compounding, dollar costs, final equity, and operator
provenance.

## Required interpretation

This is research evidence from historical OKX data. The period was observed
during iterative development, so it is retrospective development evidence rather
than a fresh independent blind sample. It should not be interpreted as proof of
future profitability, live tradability, or production readiness.
