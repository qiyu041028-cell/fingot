# Reproducing FinGOT v16_r2 · 复现说明

Run from the package root. Keep this directory separate from other FinGOT checkouts. The run ID is v16_r2. The name processed_v15 refers to the corrected data backend. The original Linux environment used Python 3.10.12, PyTorch 2.13.0+cu130, NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3, scikit-learn 1.7.2 and PyArrow 18.1.0. Use compatible CUDA drivers. Other kernels, thread counts, numerical libraries or LP tie breaks may yield different floating-point values.

## 1 · Offline inspection / 离线检查

```bash
python3 -m venv .venv
source .venv/bin/activate
# Install the PyTorch build for the local hardware first.
python -m pip install -e ".[dev]"
export PYTHONPATH=src
python scripts/verify.py
python -m pytest -q
jupyter nbconvert --to notebook --execute notebooks/fingot.ipynb --output executed.ipynb
```

The [manifest](../results/MANIFEST.json) covers all distributed files except itself. Each stage directory contains the incoming state, selected model, training history, economic row indices, normalization statistics, RVQ tables and metadata. The 23 weekly incoming states duplicate the preceding selected weights to allow a direct chain check. Optimizer checkpoints and unselected epochs are excluded. The forecast archive contains normalized price forecasts, gated priors and funding predictions in return units in ledger and symbol order. Multiply each price head by its target scale before subtracting funding from the 24 h price head.

离线流程无需行情文件。Notebook 按日重建权益、回撤和月度结果，无法单独验证原始成交价。未提供面板时，两项依赖面板的测试会跳过。检查归档完整性时请在重生成图表前运行 verify.py。

## 2 · Input contract / 授权数据

Supply the exact 260 files named in [INPUTS.json](../results/INPUTS.json) under the working directory. Match SHA-256 hashes before claiming exact reproduction. The snapshot and redistribution rights are not included. The expected asset order is the YAML symbol list. Use UTC milliseconds.

- `data/okx_swap/price_50_24m_risk_complete/<symbol>.npz` contains five-minute bars under `bars` with timestamp, open, high, low, close, volume and amount. The base grid uses 210,240 bars for full-history symbols.
- `data/okx_swap/risk_50_24m/<symbol>_funding.csv` includes fundingTime and realizedRate. Supply the listed `<symbol>_mark-price_1m.npz` mark files with timestamp and OHLC under bars.
- `data/okx_r3_increment/<symbol>/` contains trade_5m.npz, mark_5m.npz and funding.npz. The first two use the same bar schemas. The events array starts with timestamp and realized rate. Existing base observations take precedence at overlaps.

## 3 · Rebuild inputs and replay / 重建面板并重放

```bash
CFG=configs/v16_r2.yaml
PANEL=artifacts/r2/processed_v15
python scripts/r2_prepare.py --config "$CFG"
python scripts/repair_funding_cashflows.py --processed "$PANEL" --config "$CFG"
python -m pytest -q
python scripts/audit.py --device cuda
```

The data steps write only to the panel directory. Audit reads the input hashes, original quotes and event rates, validates transform statistics, window maturity, all 24 states, 159 forecasts, positions and cash flows. Use `--device cpu` for a numerical cross-check. The original CUDA path is the reference. The raw audit requires the same input snapshot and frozen transform values. A snapshot mismatch should be investigated, not bypassed.

准备数据后必须单独生成有符号的资金成本。独立复算从原始行情、事件费率和实际持仓出发，并与逐日账本对照。完整命令使用包内默认配置和算子，复现不消耗 LLM 接口。

## 4 · Optional reproduction of training / 另存重训

These commands describe a future reproduction. They were not run during packaging. Use a fresh output directory and the same seed 42. The runner refuses to overwrite the frozen run.

```bash
RUN=rebuild/v16_r2
OP=artifacts/r2/final_repaired/operator_program.json
python scripts/r10_rolling_walkforward.py --config "$CFG" --program "$OP" --output "$RUN" --initial
python scripts/r10_rolling_walkforward.py --config "$CFG" --program "$OP" --output "$RUN" --initial-run "$RUN/initial_model"
python scripts/audit.py --run "$RUN" --device cuda
```

Inspect rolling_summary.json for 23 successes and 159 settled rows. The rebuilt run has no frozen forecast archive by default, so its audit replays its own weights against its own positions. Compare separately to the published metrics. The original figure script `python scripts/figures.py` redraws the frozen figures and monthly CSV in place. Run it only in a disposable copy.

初训采用 365 日窗口，验证期 60 日。每周滚动时验证期为 40 日，训练和验证均须满足最长 72 小时标签的结算边界。每周两个阶段各最多 4 轮，耐心值为 2。检查点按验证得分选取。重训产生的数值可能不同，不得用重训产物覆盖本包。
