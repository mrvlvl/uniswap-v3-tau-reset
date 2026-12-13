# A Comparative Analysis of Tau-Reset Strategies in Uniswap V3

[Whitepaper (English, PDF, 5 A4 pages)](output/pdf/tau-reset-whitepaper.pdf) · [Appendix and LaTeX build instructions](report/README.md) · [Project chat transcripts](llm_transcripts/)

## Research question and findings

Can liquidity providers improve returns by delaying range resets or adjusting range width to forecast volatility? We compare six active strategies and three passive portfolios in the Uniswap V3 WETH/USDC 0.05% pool on Ethereum.

The liquidity provider (LP) aims to maximize terminal portfolio value in USDC after gas, swap fees and slippage. For a given investment, a narrower range earns a larger share of fees while the price stays in range. Below the lower bound, the position consists entirely of WETH and remains exposed to further price declines. Waiting can save reset costs if the price recovers quickly, but the position earns no fees while out of range. We assume that the LP's trades leave the historical price path unchanged.

- **Reset rules.** The baseline signals a reset as soon as the price exits the range. On a downside exit, the price buffer allows a further decline before triggering a reset, while the timer gives the price time to recover. All three rules signal immediately on an upside exit.
- **Range width.** Each active strategy holds one position. For fixed ranges, we calibrate $\tau$ for the baseline, $(\tau,\eta)$ for the price buffer and $(\tau,T)$ for the timer. For adaptive ranges, the GARCH forecast multiplier $k$ replaces $\tau$. The price buffer $\eta$ is measured in increments of 10 USDC and the waiting time $T$ in minutes.
- **Passive benchmarks.** We compare buy and hold (100% WETH), a Uniswap V2 position and a Uniswap V3 position with equal initial allocations across 11 intervals.
- **Data and evaluation.** The archive covers 2 December 2025 through 9 December 2026 UTC. We use the first 13 days to initialize volatility estimates. The out-of-sample period runs from 13 February through 9 December 2026 in ten nonoverlapping 30-day windows. Before each window, we select the parameters that maximize terminal wealth after costs over the preceding 60 days. Each portfolio starts each test with 1 million USDC in value. Active portfolios start with equal weights in WETH and USDC.

**Main findings.** A passive portfolio earned the highest return in nine of ten windows. At fixed width, the timer beat the price buffer in four windows, trailed it in two and tied in four. For each reset rule and window, we subtracted the fixed-width return from the GARCH-based return. The median difference was +1.28 percentage points for immediate resets, −0.49 for the price buffer and −1.03 for the timer.

[Metrics for all 90 portfolios](report/figures/window_metrics.csv) · [Results by window](docs/backtesting_protocol.md#итоги-по-всем-десяти-окнам) · [Data](data/README.md) · [References](references/INDEX.md)

**September 2024 comparison.** Tables 1 and 2 compare [Fractal's built-in strategy on Ethereum swaps](#fractal-on-ethereum-swaps-in-september-2024) with the results that [Urusov et al.](https://arxiv.org/abs/2505.15338v2) published for the same month. We use the authors' inputs in separate diagnostic runs to explain the discrepancies.

## Verify the paper from saved results

Run the following commands from the repository root in Bash or Zsh. You need `uv` and Python 3.12. [uv.lock](uv.lock) pins the dependencies, including `fractal-defi` 1.4.0. Once the dependencies are installed, these checks run offline without a local Ethereum archive.

```sh
uv sync --locked --python 3.12
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python report/build_figures.py --metrics-only
.venv/bin/python report/research_tables.py --check
.venv/bin/python report/plot_whitepaper.py
```

These commands recompute metrics from daily portfolio values, check all eight tables against the English manuscript and generate the four figures in Matplotlib. The appendix provides [XeLaTeX build instructions](report/README.md#сборка) and [sources for each table and figure](report/README.md#связь-с-прогонами).

## Replay the out-of-sample tests

To verify the published portfolio paths against Ethereum events, run `tau_reset.chain` and `tau_reset.replay` as shown in the next section. If you already have `data/processed/ethereum/verified.json` and the corresponding `events.jsonl.gz`, run the following command directly from the repository root.

```sh
PYTHONPATH=src:experiments .venv/bin/python report/verify_out_of_sample.py
```

The [verification script](report/verify_out_of_sample.py) checks the SHA-256 digest of the event stream, loads the saved strategy parameters and refits GARCH before each test window. It replays all nine portfolios and checks 2,700 daily valuations and 90 terminal values within a tolerance of 0.005 USDC. It runs offline, leaves saved results intact and skips the calibration grid searches.

## Recompute all ten windows from Ethereum data

Use a separate checkout with the dependencies installed because these commands overwrite saved results. You need `curl` and an Ethereum archive RPC endpoint. The default provider is Tenderly. Set `TAU_ETH_RPC` to use another endpoint. The scripts store raw logs and reconstructed pool states locally. The `--online` flag allows them to fetch missing block data. Run the commands in order because each experiment uses earlier results.

```sh
export PYTHONPATH=src
.venv/bin/python -m tau_reset.chain
.venv/bin/python -m tau_reset.replay
.venv/bin/python experiments/compare_down_buffers_2026.py --online
.venv/bin/python experiments/compare_adaptive_width_2026.py --online
.venv/bin/python experiments/compare_exit_widths_2026.py --online
.venv/bin/python experiments/compare_fixed_width_buffers_2026.py --width garch --online
.venv/bin/python experiments/compare_garch_buffer_grid_2026.py --online
.venv/bin/python experiments/compare_garch_buffer_ablation_2026.py --online
.venv/bin/python experiments/compare_single_range_linear_2026.py --online
.venv/bin/python report/extract_buffer_resets.py
```

After the run, [verify the paper against the new results](#verify-the-paper-from-saved-results). The [backtesting protocol](docs/backtesting_protocol.md#линейная-ширина-одной-позиции-против-garch) documents the calculations. The sections below cover preliminary experiments, controls and individual runs used in the paper.

Each `results.json` records checksums of the code used for that run. Some intermediate range-width experiments used earlier versions of `adaptive.py` and `simulate.py`. Compare the daily portfolio values and final tables above to verify performance across versions.

## Preliminary experiment with 11 intervals

In the preliminary experiment, the LP allocates capital equally across 11 intervals in the Uniswap V3 WETH/USDC 0.05% pool on Ethereum. We rank strategies by terminal wealth in USDC after costs. We compare immediate resets, a downside price buffer, a downside timer and a symmetric price buffer against buy and hold and passive LP positions in Uniswap V2 and V3.

| Stage | Dates in UTC, inclusive |
|---|---|
| Market regime initialization | 2–9 December 2025 |
| Calibration | 10 December 2025 – 9 February 2026 |
| Out-of-sample test | 10 February – 9 December 2026 |

The [protocol](docs/backtesting_protocol.md) describes the September 2024 replication. We saved its [results separately](experiments/results/urusov_september_2024.json). Our historical backtest uses an independent Ethereum data extract. The [mathematical model](docs/mathematical_model.md) and [data documentation](data/README.md) describe the formulas and assumptions.

For the methodology used in the whitepaper, see [Section 4 of the protocol](docs/backtesting_protocol.md#4-начисление-комиссий-в-основном-тесте). It explains how we reconstruct the liquidity profile from an archive snapshot and event logs, split swaps into segments and calculate the LP's share of fees. It includes a worked example, validation checks and links to saved results.

## Rerun the preliminary experiment

These commands reproduce the preliminary experiment with a single out-of-sample period starting on 10 February. For the final paper, follow the [ten-window workflow](#recompute-all-ten-windows-from-ethereum-data).

You need Python 3.12, `uv`, `curl` and access to a public Ethereum archive RPC endpoint. We used Python 3.12.14, `uv` 0.13.14 and `fractal-defi` 1.4.0 ([release v1.4.0](https://github.com/Logarithm-Labs/fractal-defi/releases/tag/v1.4.0)). [uv.lock](uv.lock) pins all Python dependencies.

```sh
uv sync --locked --python 3.12
export PYTHONPATH=src
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m tau_reset.chain
.venv/bin/python -m tau_reset.replay
.venv/bin/python -m tau_reset.simulate calibrate --online
.venv/bin/python -m tau_reset.simulate test --online
.venv/bin/python -m tau_reset.simulate sensitivity --online
.venv/bin/python -m tau_reset.reporting
```

The downloader uses Tenderly by default. Set `TAU_ETH_RPC` to override the endpoint. On subsequent runs it reuses previously downloaded block ranges. The `--online` flag retrieves missing execution block headers and gas prices. Omit it if the local cache is complete. Use `test --no-traces` to regenerate the tables without writing event-level CSV files.

## Preliminary experiment outputs

- `data/raw/ethereum/manifest.json` records the SHA-256 digests of the source files and the extraction boundaries. `data/processed/ethereum/verified.json` links those inputs to the archive state checks and event stream. [data_provenance.json](experiments/results/ethereum/data_provenance.json) preserves the boundaries, checksums and event counts.
- `experiments/results/ethereum/calibration.json` stores the full grid search, selected configurations and model settings. `test.json` links the calibration to the out-of-sample metrics. `sensitivity.json` records sensitivity tests for execution, costs and initial capital.
- `daily.csv`, `monthly.csv` and `comparison.csv` contain portfolio paths and comparisons. The saved run supplies the data for `equity.png`, `risk_and_costs.png` and `range.png`.
- Compressed CSV files record portfolio states at V3 swaps and strategy actions. V2 traces also include reserve updates. Observations follow block and log index order. Strategy actions occur at the end of the corresponding block.

## Independent buffer calibration in 2026

We calibrate a downside price buffer and a two-sided timer separately from 10 February through 9 November 2026 UTC. For each strategy, we rank 45 parameter pairs by terminal wealth after costs. We test both selected pairs from 10 November through 9 December. [Protocol and parameter grids](docs/backtesting_protocol.md#независимая-калибровка-буферов-в-2026-году).

```sh
export PYTHONPATH=src
.venv/bin/python experiments/calibrate_buffers_2026.py all --online
.venv/bin/python experiments/plot_buffers_2026.py
.venv/bin/python experiments/plot_buffer_ranges_2026.py
```

The script saves the [calibration grid](experiments/results/buffers_2026/calibration.csv), [selected pairs and settings](experiments/results/buffers_2026/calibration.json), [final month results](experiments/results/buffers_2026/test.csv) and [daily portfolio values](experiments/results/buffers_2026/daily.csv). You can run `calibrate` and `test` separately. Omit `--online` if the block cache is complete.

To compare the same pairs against 100% WETH buy and hold in rising and sideways markets, run `PYTHONPATH=src .venv/bin/python experiments/compare_buffer_regimes_2026.py`. The script selects 30-day windows from the calibration period based on WETH returns. [Window selection protocol](docs/backtesting_protocol.md#проверка-на-росте-и-в-боковике) · [Results](experiments/results/buffers_2026/regimes/comparison.csv).

To hold $\tau=5$ fixed, run `PYTHONPATH=src .venv/bin/python experiments/compare_fixed_tau_2026.py`. The script selects the best buffers from the corresponding rows of the saved grid and replays the holdout month alongside 100% WETH buy and hold. [Experiment design](docs/backtesting_protocol.md#сравнение-при-фиксированном-τ5) · [Results](experiments/results/buffers_2026/tau_5/test.csv).

Run the following command to compare both downside buffers at $\tau=5$ over the same holdout month and ten consecutive 30-day windows.

```sh
PYTHONPATH=src .venv/bin/python experiments/compare_down_buffers_2026.py
```

The `--online` flag fills gaps in the block header cache. Outputs include both grids, selected parameters, terminal wealth, execution blocks and risk metrics. [Holdout month](experiments/results/buffers_2026/down_buffers/holdout.csv) · [Consecutive windows](experiments/results/buffers_2026/down_buffers/walk_forward.csv) · [Return differences](experiments/results/buffers_2026/down_buffers/walk_forward.png).

## Adaptive range width

Using the same Ethereum archive, we compare a simple volatility estimator with hourly threshold checks, the same estimator with six-hour checks and GARCH(1,1) with hourly threshold checks. All three strategies reset immediately on exit. Each uses one position with both bounds rounded outward to valid ticks. Each test starts with 1 million USDC in value, split equally between WETH and USDC. Over the preceding 60 days, we select a width multiplier for each model independently and identify the best of 101 earlier Tau-Reset configurations. [Protocol](docs/backtesting_protocol.md#адаптивная-ширина-tau-reset).

```sh
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=src .venv/bin/python experiments/compare_adaptive_width_2026.py
```

This run requires `data/processed/ethereum/events.jsonl.gz` and `verified.json` from the preliminary experiment setup. Saved block headers allow replay on the same data. Use `--online` to fetch missing block timestamps from the archive RPC endpoint and `--workers` to set the number of parallel processes.

- [Calibration grids and selected parameters](experiments/results/adaptive_width_2026/calibration.csv), [metrics for all ten windows](experiments/results/adaptive_width_2026/window_metrics.csv) and [terminal wealth decomposition](experiments/results/adaptive_width_2026/attribution.csv).
- [Reset log](experiments/results/adaptive_width_2026/moves.csv) and [GARCH diagnostics](experiments/results/adaptive_width_2026/garch_diagnostics.json).
- [Return differences by window](experiments/results/adaptive_width_2026/return_differences.png) and [price, range and resets in one window](experiments/results/adaptive_width_2026/example_range.png).

## Fixed and forecast-based widths under the same exit rule

We compare three single-position strategies that reset immediately on exit. Range width depends on a fixed parameter, a simple volatility forecast or GARCH(1,1). We calibrate the three grids independently. For the forecast models, we add $k=6$ and $k=8$ while retaining the previous width limits. [Protocol](docs/backtesting_protocol.md#фиксированная-ширина-и-прогнозы-при-одном-правиле-выхода).

```sh
PYTHONPATH=src .venv/bin/python experiments/compare_exit_widths_2026.py
```

This run requires the verified archive and the preceding experiment's results in `experiments/results/adaptive_width_2026/`. Use `--online` to fetch missing block timestamps and `--resume` to reuse completed windows with matching inputs and settings.

[Grids and selected parameters](experiments/results/exit_widths_2026/calibration.csv) · [Metrics by window](experiments/results/exit_widths_2026/window_metrics.csv) · [Performance attribution](experiments/results/exit_widths_2026/attribution.csv) · [Figure](experiments/results/exit_widths_2026/return_differences.png) · [Reset log](experiments/results/exit_widths_2026/moves.csv) · [GARCH diagnostics](experiments/results/exit_widths_2026/garch_diagnostics.json).

## Price buffer and timer at a common fixed width

We compare immediate resets, a downside price buffer and a downside timer over the same ten windows. In each window, all three rules use the width selected by the preceding 60-day fixed-range calibration. We select the price buffer and timer separately over the same 60 days. All three rules signal immediately on an upside exit. [Protocol](docs/backtesting_protocol.md#ценовой-буфер-и-таймер-при-общей-фиксированной-ширине).

```sh
PYTHONPATH=src .venv/bin/python experiments/compare_fixed_width_buffers_2026.py
```

This run requires the verified archive and the saved results in `experiments/results/exit_widths_2026/`. Use `--online` to fetch missing block timestamps and `--resume` to reuse completed windows with matching inputs and settings.

[Grids and parameters](experiments/results/fixed_width_buffers_2026/calibration.csv) · [Metrics by window](experiments/results/fixed_width_buffers_2026/window_metrics.csv) · [Performance attribution](experiments/results/fixed_width_buffers_2026/attribution.csv) · [Figure](experiments/results/fixed_width_buffers_2026/return_differences.png) · [Reset log](experiments/results/fixed_width_buffers_2026/moves.csv).

## Price buffer and timer with GARCH-based width

We compare immediate resets, a downside price buffer and a downside timer over the same ten windows. GARCH(1,1) determines the initial range width and the width at each reset. Within each window, all three rules use the multiplier $k$ selected for immediate resets over the preceding 60 days. We calibrate the price buffer and timer separately over those same 60 days. [Protocol](docs/backtesting_protocol.md#ценовой-буфер-и-таймер-при-ширине-по-garch).

```sh
PYTHONPATH=src .venv/bin/python experiments/compare_fixed_width_buffers_2026.py --width garch
```

This run requires the verified archive and saved results in `experiments/results/exit_widths_2026/`. The `--online` and `--resume` flags work as in the fixed-width experiment.

[Grids and parameters](experiments/results/garch_width_buffers_2026/calibration.csv) · [Metrics by window](experiments/results/garch_width_buffers_2026/window_metrics.csv) · [Performance attribution](experiments/results/garch_width_buffers_2026/attribution.csv) · [Figure](experiments/results/garch_width_buffers_2026/return_differences.png) · [Reset log](experiments/results/garch_width_buffers_2026/moves.csv) · [GARCH diagnostics](experiments/results/garch_width_buffers_2026/garch_diagnostics.json).

The [combined comparison](docs/backtesting_protocol.md#сводное-сравнение-ширины-и-правил-переноса) reports wealth by window, drawdowns, costs, within-window return differences and additional benchmarks.

## Joint calibration of GARCH width and downside buffers

For each of ten 30-day windows, we calibrate $(k,\eta)$ for the price buffer and $(k,T)$ for the timer separately. We evaluate 72 pairs per model over the preceding 60 days, reusing earlier grid results for exact parameter matches. We hold each selected pair fixed during the test and compare it with the previously calibrated GARCH strategy with immediate resets. [Protocol](docs/backtesting_protocol.md#совместная-калибровка-ширины-garch-и-нижних-буферов).

```sh
PYTHONPATH=src .venv/bin/python experiments/compare_garch_buffer_grid_2026.py
```

This run requires the verified archive and saved results in `experiments/results/exit_widths_2026/` and `experiments/results/garch_width_buffers_2026/`. Use `--resume` to reuse completed parts of the grid with matching inputs and `--online` to fetch missing block timestamps.

[Full grid](experiments/results/garch_buffer_joint_grid_2026/calibration.csv) · [Test metrics](experiments/results/garch_buffer_joint_grid_2026/window_metrics.csv) · [Performance attribution](experiments/results/garch_buffer_joint_grid_2026/attribution.csv) · [Figure](experiments/results/garch_buffer_joint_grid_2026/return_differences.png).

## Separating the effects of the width multiplier and the delay

For each selected pair, we rerun the same ten tests with immediate resets at that pair's $k$. Comparing the two immediate-reset strategies isolates the effect of changing $k$. Comparing the selected pair with its immediate-reset control isolates the effect of waiting at that $k$. [Protocol](docs/backtesting_protocol.md#вклад-k-и-задержки-после-совместного-подбора).

```sh
PYTHONPATH=src .venv/bin/python experiments/compare_garch_buffer_ablation_2026.py
```

This run requires the saved joint calibration results and the verified archive. Use `--online` to fetch missing block timestamps. [Attribution table](experiments/results/garch_buffer_ablation_2026/comparison.csv) · [Control run metrics](experiments/results/garch_buffer_ablation_2026/results.json).

## Fixed versus GARCH-based width for a single position

We test a single position on a grid with 10 USDC increments over ten 30-day windows. Before tick rounding, the full range spans $10(2\tau+1)$ USDC. We calibrate $\tau$ for immediate resets and separately select $(\tau,\eta)$ for the downside price buffer and $(\tau,T)$ for the downside timer. The GARCH benchmarks come from the joint calibration over the same windows. [Protocol](docs/backtesting_protocol.md#линейная-ширина-одной-позиции-против-garch).

```sh
PYTHONPATH=src .venv/bin/python experiments/compare_single_range_linear_2026.py
```

This run requires the archive and earlier results, including `garch_buffer_joint_grid_2026`, `exit_widths_2026` and `buffers_2026/down_buffers`. Use `--calibrate-only` to evaluate the fixed-width grid while GARCH tests are still running. On the next run, `--resume` loads completed parts of the grid with matching inputs. Use `--online` to fetch missing block timestamps.

[Wealth by window including 100% WETH and passive LPs](experiments/results/single_range_linear_2026/capital_by_window.csv) · [Calibration grids](experiments/results/single_range_linear_2026/calibration.csv) · [Metrics by window](experiments/results/single_range_linear_2026/window_metrics.csv) · [Performance attribution](experiments/results/single_range_linear_2026/attribution.csv) · [Figure](experiments/results/single_range_linear_2026/return_differences.png).

## September 2024 replication and diagnostics

### Uniform allocations in Table 2

Table 2 reports LP fees for uniform allocations in the WETH/USDC 0.05% pool at $\tau=2,5,10$. We reconstruct terminal wealth from the authors' spreadsheets by adding cumulative fees to the final working capital. We use the paper's exact 10 USDC grid and keep fees in a separate balance without reinvesting them. Follow the [download instructions](docs/backtesting_protocol.md#как-повторить-сверку-источника) to obtain the p7 CSV and check out the specified revision of the authors' repository. [Wealth and fee comparison](experiments/results/urusov_tables/table2_uniform.csv).

```sh
uv sync --locked --extra paper --python 3.12
PYTHONPATH=src .venv/bin/python experiments/compare_uniform_table2.py /tmp/urusov-source /tmp/data_1st_05_p7.csv
```

To decompose the LP fee discrepancy, use the same sample and the saved output of the preceding command. [Decomposition method](docs/backtesting_protocol.md#расхождение-lp-комиссий-в-таблице-2).

```sh
PYTHONPATH=src .venv/bin/python experiments/decompose_uniform_fees.py /tmp/urusov-source /tmp/data_1st_05_p7.csv
```

### TauResetStrategy with the downside buffer from Table 4

`LowerBufferTauResetStrategy` extends Fractal's strategy class. It opens one position at the exact grid boundaries used in the paper and delays the reset when the price falls into the buffer below the position. Fractal opens and closes positions, marks inventory to market and credits LP fees. For all nine buffers, we checked the opening times against the price series segmented according to the paper's rules. [Method](docs/backtesting_protocol.md#tau-reset-с-нижним-буфером-из-таблицы-4) · [Table 4 comparison](experiments/results/urusov_tables/table4_lower_buffer.csv).

Follow the [download instructions](docs/backtesting_protocol.md#как-повторить-сверку-источника) to obtain the p7 CSV and the specified revision of the authors' repository.

```sh
uv sync --locked --extra paper --python 3.12
PYTHONPATH=src .venv/bin/python experiments/reproduce_urusov_tables.py /tmp/urusov-source /tmp/data_1st_05_p7.csv --compare-lower-buffer
```

For a buffer of 35, we separately estimate the effects of allocation weights, the fee model and skipped inventory revaluations. This script also requires minute-level ETH and BTC prices and the Table 4 comparison files in this repository. [Decomposition](docs/backtesting_protocol.md#почему-различается-капитал-при-буфере-35) · [Results](experiments/results/urusov_tables/buffer35_attribution.csv).

```sh
uv sync --locked --extra paper --extra author-models --python 3.12
PYTHONPATH=src .venv/bin/python experiments/decompose_buffer35.py /tmp/urusov-source /tmp/data_1st_05_p7.csv
```

### Fractal's built-in TauResetStrategy versus Tables 3 and 4

Fractal's built-in `TauResetStrategy` makes the decisions and executes trades on the same September price series. For Table 3, we match the initial position width. For Table 4, we use a symmetric range spanning the full width of the authors' no-reset region. We use the paper's gas assumptions and charge no swap fees on the strategy's own trades. [Method](docs/backtesting_protocol.md#сравнение-штатной-tau-reset-с-таблицами-3-и-4) · [Table 4](experiments/results/urusov_tables/table4_builtin.csv) · [Table 3](experiments/results/urusov_tables/table3_builtin.csv).

Follow the [download instructions](docs/backtesting_protocol.md#как-повторить-сверку-источника) to obtain the p7 CSV and the specified revision of the authors' repository.

```sh
uv sync --locked --extra paper --python 3.12
PYTHONPATH=src .venv/bin/python experiments/reproduce_urusov_tables.py /tmp/urusov-source /tmp/data_1st_05_p7.csv --compare-builtin
```

### Fractal on Ethereum swaps in September 2024

`UniswapV3SwapsLoader` decodes raw Ethereum logs. The built-in `TauResetStrategy` receives active liquidity $L$ and the spot price after each swap. We compare the results with the uniform allocations in Table 2 at $\tau=2,5,10$. Accrued LP fees remain separate from working capital. This run requires the Ethereum log archive in `data/raw/september_2024`. [Method](docs/backtesting_protocol.md#штатный-fractal-на-ончейн-свопах-сентября-2024-года) · [Table 2 comparison](experiments/results/fractal_onchain_september_2024/table2_builtin.csv).

```sh
uv sync --locked --extra paper --python 3.12
export PYTHONPATH=src
.venv/bin/python -m tau_reset.chain --out data/raw/september_2024 --dates 2024-08-24 2024-09-01 2024-09-15 2024-10-01
.venv/bin/python experiments/compare_fractal_onchain.py
```

To explain the discrepancy, obtain the [September CSV and the authors' code](docs/backtesting_protocol.md#как-повторить-сверку-источника). Replaying the archive provides a reference calculation of fees for each swap segment. [LP fee decomposition](docs/backtesting_protocol.md#расхождение-с-таблицей-2-на-ончейн-ликвидности).

```sh
.venv/bin/python -m tau_reset.replay --raw data/raw/september_2024 --out data/processed/september_2024
.venv/bin/python experiments/explain_fractal_table2.py /tmp/urusov-source /tmp/data_1st_05_p7.csv
```

### Reproducing Table 4 of Urusov et al. in Fractal

The script reproduces all nine downside buffers and buy and hold using the same data and the authors' saved models. Under their rules, terminal wealth matches the published values to within 53 USDC after aligning the treatment of fees in the final epoch. When we mark inventory to market after every swap and hold liquidity constant between resets, none of the buffers beats buy and hold. [Analysis](docs/backtesting_protocol.md#воспроизведение-таблиц-3-и-4-во-fractal) · [Table 4](experiments/results/urusov_tables/table4.csv) · [Table 3 for available models](experiments/results/urusov_tables/table3.csv).

Follow the [download instructions](docs/backtesting_protocol.md#как-повторить-сверку-источника) to obtain the p7 CSV and the specified revision of the authors' repository. Only two of their files are needed for the minute-level series.

```sh
uv sync --locked --extra paper --extra author-models --python 3.12
mkdir -p data/raw/author_port
curl -fL 'https://drive.usercontent.google.com/download?id=1HIUSYc_9h2qqCl9rvjLFCt9ymjctZ8FV&export=download&confirm=t' -o data/raw/author_port/eth_usdc_23_24_1m_F.csv
curl -fL 'https://drive.usercontent.google.com/download?id=1NUK7OPXNk0K_1Iyw8GQx4p9JcN2gY1no&export=download&confirm=t' -o data/raw/author_port/btc_usdc_23_24_1m_F.csv
PYTHONPATH=src .venv/bin/python experiments/reproduce_urusov_tables.py /tmp/urusov-source /tmp/data_1st_05_p7.csv
```

The same command also runs Fractal's built-in `TauResetStrategy` as a control. Add `--builtin-only` to run just this control. It requires only the p7 CSV, the specified checkout and the `--extra paper` dependencies. The built-in strategy executes its own resets on the same September price series. The script writes the results to [fractal_builtin_tau_reset.json](experiments/results/urusov_tables/fractal_builtin_tau_reset.json).

### Ethereum archive inputs versus the authors' inputs

We hold the main experiment's parameters fixed and run Fractal twice for the same month. The first run replays Ethereum swaps in their original order with historical ticks and fees. The second uses the authors' trade prices, their row order for identical timestamps and their saved Gaussian profiles for fee estimation. The Ethereum archive supplies block numbers and V2 data. Both runs use the same execution delay, costs and portfolio settings.

```sh
uv sync --locked --extra paper --python 3.12
export PYTHONPATH=src
.venv/bin/python -m tau_reset.chain --out data/raw/september_2024 --dates 2024-08-24 2024-09-01 2024-09-15 2024-10-01
.venv/bin/python -m tau_reset.replay --raw data/raw/september_2024 --out data/processed/september_2024
.venv/bin/python experiments/compare_september_2024.py /tmp/urusov-source /tmp/data_1st_05_p7.csv --online
```

The [protocol](docs/backtesting_protocol.md#как-повторить-сверку-источника) links to the authors' data and code revision. The [September comparison](experiments/results/september_2024/comparison.csv) reports returns for every configuration alongside published benchmarks. The [detailed results](experiments/results/september_2024/results.json) include source checksums, portfolio composition and profit and loss attribution. We also evaluate 50/50 WETH/USDC and 100% WETH buy-and-hold portfolios separately.

## Applying the published methodology to 2026 data

We apply the published algorithm with $\tau=5$ from 10 February through 9 December 2026 UTC. We use trade prices from raw Ethereum swaps, the authors' price jump filter, their 10 USDC grid, their LRF liquidity estimator and their saved neural network, CatBoost and LSTM models, scalers and ensemble weights. The Binance archive supplies one-minute ETH/USDC and BTC/USDC prices. Both pairs and their minute-open timestamps matched the authors' files for all 43,200 minutes of September 2024. We fit the profiles using 1,500 candidate variances. We inferred this grid from the authors' saved results because the notebook contains the expression `100#1500`.

```sh
uv sync --locked --extra paper --extra author-models --python 3.12
export PYTHONPATH=src
.venv/bin/python experiments/fetch_author_market_data.py
.venv/bin/python experiments/run_author_2026.py /tmp/urusov-source /tmp/data_1st_05_p7.csv
.venv/bin/python experiments/run_author_buffers.py /tmp/urusov-source /tmp/data_1st_05_p7.csv
```

The commands run the original notebook specification with fees held separately and two downside buffers from Table 4 with reinvestment. In the September validation, all 134,380 Gaussian profile selections matched. With the published models and initial capital of 1 million USDC, the maximum discrepancy in working capital was 64.94 USDC across models and 21.33 USDC for the ensemble. For both buffers, the number of epochs and terminal ensemble wealth matched the paper at the reported precision.

The replication retains the notebook's nearest-minute candle selection. The candle's closing price may still have been unknown at the time of the signal. The original implementation continues after working capital runs out. We record the first time working capital becomes nonpositive. [September validation](experiments/results/author_port/september_2024.json) · [2026 notebook run](experiments/results/author_port/2026.json) · [Downside buffers](experiments/results/author_port/table4_buffers.json) · [Binance archive](https://github.com/binance/binance-public-data).

### Inventory accounting for a buffer of 35

```sh
PYTHONPATH=src .venv/bin/python experiments/compare_buffer_accounting.py
```

This diagnostic holds the authors' trade prices, profile fits, uniform initial weights, reset times and fee formula fixed. We vary two accounting rules. First, we either reallocate capital across the 11 intervals before each price transition or hold each interval's liquidity constant until the next reset. Second, we either include or skip inventory revaluation when no profile fits a transition. Fees remain zero on these transitions in every scenario.

| Inventory accounting | Return under the authors' methodology on 2026 data |
|---|---:|
| Reallocate and skip revaluation when no profile fits | +31.16% |
| Reallocate and revalue at every transition | −71.29% |
| Hold liquidity constant and skip revaluation when no profile fits | −86.31% |
| Hold liquidity constant and revalue at every transition | −71.94% |

The positive return under the authors' specification depends on combining reallocation with skipped revaluations. When we account for every transition, the two allocation methods differ by less than 0.65 percentage points. The constant-liquidity case with skipped revaluations serves as a diagnostic. In practice, the value of an LP position changes even when fee estimates are unavailable. These results depend on the authors' trade prices and execution times. [Diagnostic results](experiments/results/author_port/buffer_accounting.json).
