# FinGOT architecture

## Market panel

The R2 pipeline aligns 50 OKX USDT-perpetual series on a 5-minute timestamp
grid. Each asset has OHLCVA, realized funding events, mark prices, and
liquidity-derived features. Missing observations remain masked; the preparation
audit does not synthesize prices. Future-label masks are never used to choose
the tradable universe. The public downloader writes:

```text
data/okx_swap/price_50_24m_risk_complete/<symbol>.npz
data/okx_swap/risk_50_24m/<symbol>_funding.csv
data/okx_swap/risk_50_24m/<symbol>_mark-price_1m.npz
```

Training-only statistics and RVQ codebooks are stored with the initial model.
They define normalization for every later decision and remain frozen during the
weekly warm-start protocol.

## Discrete-continuous tokens

For each decision state `x`, a two-level residual vector quantizer produces:

```text
c1 = Q1(x)
r1 = x - D1(c1)
c2 = Q2(r1)
r2 = r1 - D2(c2)
```

The model embeds `c1` and `c2` and projects the continuous residual into a
joint code vector. Therefore discrete regime information conditions later
matrix-valued operators without replacing the continuous state.

## Released operator program

`program_round8_insession.json` records the actual executable operator source.
For relation state `xs`, destination state `xd`, code `c`, and edge state `e`:

```text
U(c) = c U_c
A(c) = W_A + W_U U(c)
hs = A(c) xs
hd = A(c) xd
B(hs,hd) = W2(hs ⊙ hd)
```

The same family supplies a node path. The operator has 16 output channels and
4,756 learnable parameters. It is compiled through a restricted AST contract:
pure PyTorch calls only, fixed shape, finite output, bounded resource use, and
autograd connectivity. The provenance records Codex in-session construction;
the external provider returned 401, so this is not represented as a successful
external API call and not a deterministic fallback.

## Dynamic iteration

The Operator Transformer executes two internal rounds:

```text
O^k = Operator(c, x, s^k)
T^k = OperatorTokenize(c, x, O^k)
H^(k+1) = OperatorTransformer(T^k)
s^(k+1) = tanh(s^k + StateUpdate(s^k, H^(k+1)))
```

Historical market observations only enter the initial `x`; the internal loop
does not observe future prices. The state update lets global Transformer output
change the next operator computation. Attention uses edge-conditioned bias,
relation tokens correct values, and node operators update the final hidden
state before readout.

## Prediction heads

The model predicts four horizons: 4, 12, 24, and 72 hours. It also predicts
future holding funding and Gaussian log variance. The mean prediction is
`learnable_prior + bounded_residual`; this preserves known funding carry while
allowing the Transformer to learn a direction and magnitude correction.

## SPO+ and portfolio LP

For an asset return vector `rp` and funding vector `f`:

```text
c_hat = rp_hat - f_hat
c_true = rp_true - f_true
z*      = argmax c_true^T w      - cost(w-w_prev)
z_shift = argmax (2c_hat-c_true)^T w - cost(w-w_prev)
spo_gradient = 2(z* - z_shift)
```

Both LPs use the same asset mask, drifted previous weights, net exposure,
gross exposure, position cap, turnover cap, and forced-zero exits. The released
loss adds prediction likelihood, cross-sectional rank loss, funding loss, and
SPO+ subgradient. `logvar` does not enter the linear oracle; it is trained only
by likelihood.

## Rolling walk-forward

The initial cutoff is 2026-06-30 23:55 UTC. Friday cutoffs begin 2026-07-03 and
end 2026-12-04. Training and validation have no time overlap. For each cutoff:

1. Keep only anchors whose 72-hour exit time is before the cutoff.
2. Use roughly 365 days for training and 40 days for causal validation.
3. Warm-start continuous parameters from the previous weekly model.
4. Keep RVQ and normalization frozen.
5. Carry the actual post-decision LP weights and drift them with the prior
   matured realized return at the next decision.
6. Use the latest model only where the primary label is mature enough for
   economic accounting.
7. Persist equity, prior positions, drifted holdings, and costs.

The account engine charges 5 bp fee, 2 bp half-spread, and 5 bp market impact
on turnover, then applies realized funding. The release summary converts these
fractions to USDT using the pre-period equity.
