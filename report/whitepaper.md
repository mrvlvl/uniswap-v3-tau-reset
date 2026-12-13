<!--
Typesetting notes. Each PAGE block occupies one A4 page. Use a single 10 pt column with 20 mm side margins and 17 mm top and bottom margins. Set the title, headings, body text and links in black. Keep captions, tables and references on their assigned pages. Do not add a title page or a contents page.
For XeLaTeX, use the four vector PDFs in preview/ with the same base names as the Markdown images. The PNG files are for Markdown readers. Captions are already numbered. SOURCE comments give paths relative to the project root and should not appear in print. Reference 6 uses local paths because the project has no confirmed public URL.
-->

<!-- PAGE 1 -->

# A Comparative Analysis of Tau-Reset Strategies in Uniswap V3

**Liquidity Range Management in the WETH/USDC 0.05% Pool on Ethereum**

**Abstract.** We test whether delaying range resets or adapting range width to volatility improves returns for liquidity providers. We reconcile Fractal’s fee estimates with those of Urusov et al. for September 2024, then compare six Tau-Reset strategies and three passive portfolios across ten 30-day windows in 2026. At fixed width, a timer beat a price buffer in four windows, trailed it in two and tied in four. For each window, we subtract the fixed-width return from the return under GARCH-based sizing. The median difference was +1.28 percentage points for immediate resets, −0.49 for the price buffer and −1.03 for the timer. Passive portfolios ranked first in nine windows.

## 1. Position valuation and experimental design

**Concentrated liquidity.** Let $P$ be the price of WETH in USDC, $[a,b]$ the range and $L$ the position’s liquidity. Set $z=\sqrt{\min\{b,\max\{a,P\}\}}$. The Uniswap V3 balances $x$ (WETH) and $y$ (USDC), invariant and value $V$ [1] satisfy

$$
\begin{aligned}
x(P)&=L(1/z-1/\sqrt b), & y(P)&=L(z-\sqrt a),\\
(x+L/\sqrt b)(y+L\sqrt a)&=L^2, & V(P)&=Px(P)+y(P).
\end{aligned}
$$

We obtain $L$ by dividing invested capital by the value of one unit of liquidity, $V(P;L=1)$. Below $a$ the position holds only WETH, and above $b$ it holds only USDC. The liquidity provider (LP) earns fees only on the part of a swap that trades within the range. Resetting after a downward exit requires selling some WETH. Waiting can avoid that trade if the price recovers, but prolongs exposure if the decline continues.

**Tau-Reset.** On a grid with step $d=10$ USDC, define $j(P)=\lceil P/d\rceil-1$ and let $c=j(P_{\rm open})$ index the central interval. We round the bounds $d(c-\tau)$ and $d(c+\tau+1)$ to the nearest valid ticks. For $\tau\in\{2,5,10,20,40\}$, the width $d(2\tau+1)$ before rounding is 50, 110, 210, 410 or 810 USDC. The baseline signals a reset on the first swap ending outside the range. At execution, we close the position and use the execution price to select the new central interval.

![Position composition and an immediate range reset](preview/markdown/01_position.png)

*Figure 1. (a) Asset weights over the 1,950–2,050 USDC range. (b) An immediate reset with $\tau=5$ on 10 November 2026.*

**Data and liquidity reconstruction.** The Ethereum archive [4] covers 2 December 2025 through 9 December 2026 (UTC). We use the first 13 days to initialize GARCH. We removed duplicate events and checked log order and checksums. Pool state and fee counters matched the archive at 13 checkpoints. Each `Swap` event reports active liquidity at the final price. To recover liquidity within a swap, we replay `Mint` and `Burn` events from an initial snapshot and apply `liquidityNet` at each initialized tick crossing, with the sign determined by the direction of travel [6].

**Fees and execution.** Each active strategy holds one position through `UniswapV3LPEntity` in `fractal-defi` 1.4.0 [3]. On swap segment $h$, we credit $\Delta A_h=F_h L^{\rm LP}_h/(L^{\rm hist}_h+L^{\rm LP}_h)$ in the input token. Here $F_h$ is the fee net of the protocol share and $L^{\rm hist}_h$ is the reconstructed active liquidity before adding the position.

We check signals after crediting fees, execute at the end of the next block and reinvest fees at each reset. Closing, opening and swapping consume 215,000, 430,000 and 120,000 gas units, respectively. We multiply gas use by 20 gwei per unit ($2\cdot10^{-8}$ ETH) and charge 5 basis points for swaps plus 2 for slippage. At the end of each window, we value the position, wallet and uncollected fees without closing the position.

**Out-of-sample tests.** We use ten nonoverlapping 30-day windows from 13 February through 9 December 2026. Each portfolio starts with $W_0=1$ million USDC in value. Active portfolios split that value equally between WETH and USDC. For each rule, we select $\theta^*=\arg\max_\theta W_{\rm cal}(\theta)$ over the preceding 60 days, breaking ties by fewer resets and then smaller parameter values. We hold the selection fixed for 30 days. Net profit is $W_{\rm end}-W_0$ and return is $R=W_{\rm end}/W_0-1$.

**Passive benchmarks.** Buy and hold (B&H) invests entirely in WETH. We value the V2 position by its share of pool reserves using the outstanding LP token supply. Passive V3 retains 11 initially equal-weighted intervals ($\tau=5$).

<!-- SOURCE Fig. 1: report/inputs/november_episodes.csv, experiments/results/buffers_2026/down_buffers/holdout.json. Illustrative example. Protocol: data/README.md, src/tau_reset/simulate.py, src/tau_reset/strategy.py. -->

<!-- PAGE 2 -->

## 2. Reconciling September 2024 fee estimates with Urusov et al.

The uniform strategy of Urusov et al. [2, Table 2] allocates 1 million USDC equally across $2\tau+1$ intervals of 10 USDC each. For the same pool and period, 1–30 September, we loaded 134,394 Ethereum `Swap` events with `UniswapV3SwapsLoader` and verified block numbers, log indices and active liquidity. Fractal’s built-in `TauResetStrategy` opens one symmetric position. We matched initial range widths across methods. Both strategies signal immediately on exit and hold fees separately.

**Table 1.** Each pair reports Urusov et al. first and Fractal on Ethereum second. Width is in USDC. Fees and gas costs are in thousands of USDC. The final column measures the increase in Fractal’s LP fees relative to the published estimate.

| $\tau$ | Width | Epochs | LP fees | Gas | Fee increase, % |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2 | 50 | 241 / 250 | 204.8 / 262.3 | 37.4 / 38.8 | 28.08 |
| 5 | 110 | 55 / 53 | 113.4 / 162.7 | 18.7 / 18.1 | 43.45 |
| 10 | 210 | 16 / 14 | 65.2 / 98.4 | 10.5 / 9.1 | 50.94 |

*The first epoch starts when the position opens. In this comparison only, the LP pays no swap costs. We multiply opening and closing gas use by the number of intervals in the paper and price gas at 20 gwei per unit.*

At $\tau=5$, Fractal credited 162,670.22 USDC in fees, exceeding the published 113,400 USDC by 49,270.22 USDC (+43.45%) despite recording 53 epochs versus 55 in the paper. Table 2 changes one assumption or group of assumptions at a time. Each contribution depends on the preceding steps and their order. Only the intermediate calculations use the authors’ data. The Fractal results in Table 1 use Ethereum events throughout.

**Table 2.** Incremental changes in LP fees from the published estimates to Fractal, in USDC. Totals use unrounded values.

| Change in assumptions | $\tau=2$ | $\tau=5$ | $\tau=10$ |
| :--- | ---: | ---: | ---: |
| Use unrounded fees from the authors’ data | 20.30 | 46.33 | −37.80 |
| Mark inventory to market after each swap | −3,164.49 | −2,023.23 | −1,281.89 |
| Hold LP liquidity constant between resets | −147.70 | 109.84 | 334.09 |
| Include the new position in total liquidity | −29,743.33 | −9,604.58 | −3,311.52 |
| Use observed swap fees | 2,387.15 | 1,470.24 | 898.33 |
| Allocate fees at the final swap price | −1,500.58 | −180.87 | −37.26 |
| Use observed active liquidity | 30,941.12 | 18,173.47 | 10,658.05 |
| Remove exclusions based on the fitted profile | 65,608.47 | 38,855.17 | 23,185.47 |
| Use all swaps, spot prices and input-token fees | −464.83 | −2,014.40 | −3,580.25 |
| Use one position on the USDC grid and charge gas at entry | 23.32 | 116.54 | −35.92 |
| Apply Fractal’s range and reset rules | −6,447.74 | 4,321.70 | 6,424.78 |
| Total | 57,511.68 | 49,270.22 | 33,216.07 |

**LP share.** The authors treat the position as part of historical liquidity and use $\min(1,L_{\rm LP}/L_{\rm hist})$. Fractal adds the position to the pool, giving a share of $L_{\rm LP}/(L_{\rm hist}+L_{\rm LP})$. For a given investment, a narrower range implies a larger $L_{\rm LP}$, so the added liquidity has a greater effect on the denominator. This change reduced fees by 29,743 USDC at a width of 50 USDC and by 3,312 USDC at 210 USDC.

**Active liquidity.** Assuming a pool value of 140 million USDC, the authors fit a Gaussian liquidity profile to fees implied by swap volume. We replaced the fitted liquidity with $L_{\rm hist}$ from `Swap` events while holding trades, positions and the authors’ filter fixed. At $\tau=5$, the LP’s average share, weighted by swap fees, increased. Fees rose from 103,217.73 to 121,391.20 USDC.

**Liquidity-rule form (LRF) filter.** To avoid overstating LP shares and earnings in narrow ranges, Urusov et al. [2] assign zero LP fees to a price transition when the fitted parameter reaches its lower bound, $\mu=-3$. Pool liquidity remains unchanged. This rule affected 81,213 of 134,380 transitions. A further 805 had no admissible fit. Together these exclusions covered 61.03% of transitions. Observed liquidity removes the need to fit a profile. Including those swaps for the same positions raised fees to 160,246.37 USDC. The increase of 38,855.17 USDC accounts for 78.86% of the gap at $\tau=5$.

**Range boundaries and timing.** In the paper, the spot price selects the central 10 USDC interval and may lie near either edge. At $\tau=5$, replacing 11 intervals with one position on the same grid and adjusting entry gas added 116.54 USDC. Fractal sets its bounds an equal number of ticks on either side of the current price. Even at equal initial widths, this changes exit times and which swaps earn fees. Fractal’s range and reset rules added a further 4,321.70 USDC.

**Fees and ending wealth.** At $\tau=5$, the authors’ unrounded fees were 113,446.33 USDC. Fractal earned 49,223.88 USDC more in fees, but its position was worth 29,915.47 USDC less after gas. The resulting wealth difference was 19,308.41 USDC (870,892.79 versus 851,584.38). Both portfolios ended below their initial 1 million USDC.

**Within-swap allocation.** When a swap starts inside the range and ends outside, Fractal’s `aggregate` mode assigns the LP a zero share at the final price. Our 2026 tests credit the portion traded up to the boundary. For $\tau=5$, applying this method to the same September positions and pool fees added 1,379.78 USDC. This separate check falls outside Table 2.

<!-- SOURCE Table 1: references/papers/2505.15338v2.pdf, Table 2, USDC/ETH 0.05%, first LP Fees entry. experiments/results/fractal_onchain_september_2024/table2_builtin.csv, table2_builtin.json. Table 2: experiments/results/fractal_onchain_september_2024/table2_fee_bridge.csv, table2_fee_bridge.json, experiments/results/urusov_tables/table2_fee_attribution.csv, experiments/results/urusov_september_2024.json. -->

<!-- PAGE 3 -->

## 3. Price and time buffers

**Price buffer.** After a downward exit, the LP waits for a further decline of $10\eta$ USDC below the lower bound. If the price reenters the range first, the LP resumes earning fees without trading. At $\tau=5$ with reinvestment, raising $\eta$ from 0 to 20 increased the ensemble’s ending wealth from 809,800 to 1,054,400 USDC in Urusov et al. [2, Table 4].

**Time buffer.** We propose measuring the duration of a downward exit. The timer starts when the price falls below the range. The first swap after $T$ uninterrupted minutes below the range triggers a reset signal. Reentry clears the timer. Both rules signal immediately on an upward exit.

**Parameter selection.** The baseline varies only $\tau$. We combine each of the five widths with nine price buffers $\eta\in\{0,5,\ldots,40\}$ and, separately, nine timers $T\in\{0,5,15,30,60,120,240,480,1440\}$ minutes. Within each grid of 45 pairs, we select the $(\tau,\eta)$ or $(\tau,T)$ that maximizes wealth at the end of the 60-day calibration period.

**Table 3.** Fixed-width parameters selected before each 2026 test window. Each unit of $\eta$ represents 10 USDC. $T$ is in minutes.

| Test start | 13 Feb | 15 Mar | 14 Apr | 14 May | 13 Jun | 13 Jul | 12 Aug | 11 Sep | 11 Oct | 10 Nov |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $\tau$ | 40 | 40 | 40 | 40 | 20 | 10 | 20 | 20 | 20 | 40 |
| $\tau$ / $\eta$ | 40/0 | 40/5 | 10/30 | 40/0 | 10/5 | 40/5 | 10/20 | 10/5 | 10/25 | 40/10 |
| $\tau$ / $T$ | 40/0 | 40/5 | 40/0 | 40/0 | 10/480 | 40/30 | 10/480 | 10/60 | 20/0 | 40/1440 |

**Table 4.** Calibration (13 July–10 September 2026) and test (11 September–10 October 2026). Amounts in thousands of USDC. Only active portfolios undergo calibration. All rows below the calibration return refer to the test window.

| Metric | Baseline | Price buffer | Timer | B&H | V2 | V3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parameters | 20 | (10, 5) | (10, 60) | 100% WETH | — | $\tau=5$ |
| 60-day calibration return, % | 14.26 | 19.53 | 19.53 | — | — | — |
| Resets | 5 | 10 | 10 | 0 | 0 | 0 |
| Turnover (swap volume / $W_0$) | 2.19 | 4.77 | 4.39 | 0.00 | 0.00 | 0.02 |
| LP fees | 41.52 | 69.89 | 72.39 | 0.00 | In reserves | 25.71 |
| Costs | 1.76 | 3.76 | 3.49 | 0.00 | 0.02 | 0.25 |
| Net P&L | −30.03 | −56.91 | −38.91 | 27.85 | 15.85 | 31.03 |
| Ending wealth | 969.97 | 943.09 | 961.09 | 1,027.85 | 1,015.85 | 1,031.03 |
| 30-day test return, % | −3.00 | −5.69 | −3.89 | 2.78 | 1.59 | 3.10 |
| MDD, % | 6.07 | 7.57 | 7.87 | 10.95 | 5.53 | 1.05 |
| Sharpe ratio | −1.41 | −2.49 | −1.67 | 0.96 | 0.96 | 5.17 |

At $\tau=10$, eight price buffers (50–400 USDC) and five timers (60–1,440 minutes) tied at 19.53% with six resets each. We selected the smallest price buffer (50 USDC) and shortest timer (60 minutes) among the tied configurations.

![ETH price, range boundaries, executed resets and returns relative to the baseline](preview/markdown/03_buffers.png)

*Figure 2. (a, b) Resets at a common width of 210 USDC. (c) Each buffer’s 30-day return minus the baseline return by window.*

**Results.** Both strategies reset ten times. The timer spent 6.04 hours out of range versus 44.07 for the price buffer. The timer reduced the loss by about 18,000 USDC through inventory revaluation (15,230), higher fees (2,500) and lower costs (270). It trailed the baseline by 0.89 percentage points and passive V3 by 6.99 points.

<!-- SOURCE Tables 3, 4 and Fig. 2: experiments/results/single_range_linear_2026/{calibration,capital_by_window,window_metrics}.csv, report/figures/window_metrics.csv, report/inputs/september_2026_prices.csv, report/inputs/september_2026_resets.csv. -->

<!-- PAGE 4 -->

## 4. Selecting range width with GARCH volatility forecasts

We test whether widening the range as volatility rises reduces reset frequency. We fit a zero-mean generalized autoregressive conditional heteroskedasticity model, GARCH(1,1) [5], to five-minute log returns $r_t$. From the conditional variance $h_t$, we compute a six-hour volatility forecast over 72 intervals and set the log half-width $w_t$.

$$
\begin{aligned}
h_{t+1}&=\omega+\alpha r_t^2+\beta h_t,\qquad \sigma_{6h,t}=\sqrt{\sum_{j=1}^{72}\mathbb E_t[h_{t+j}]},\\
w_t&=\min\{\ln(1.25),\max\{\ln(1.01),k\sigma_{6h,t}\}\}.
\end{aligned}
$$

During calibration, we estimate $\omega,\alpha,\beta$ daily by Gaussian quasi-maximum likelihood. Before each test, we refit them using the last 17,280 returns and hold them fixed for 30 days. We update the variance every five minutes. To ensure finite long-run variance, we impose $\alpha+\beta\le0.999$. All ten pre-test estimates reached this bound. On 11 September, $\alpha=0.0932$, $\beta=0.9058$ and $\sigma_{6h}=1.025\%$.

We use the latest forecast at entry and at each reset signal. We round the bounds $P_e e^{\pm w_t}$ around the execution price $P_e$ outward to valid ticks and hold them until the next reset. For immediate resets we select only $k\in\{0.5,1,1.5,2,3,4,6,8\}$. With the buffers in Section 3, we test 72 pairs $(k,\eta)$ and 72 pairs $(k,T)$ separately.

**Table 5.** GARCH width multipliers and buffer parameters selected for each 2026 test window.

| Test start | 13 Feb | 15 Mar | 14 Apr | 14 May | 13 Jun | 13 Jul | 12 Aug | 11 Sep | 11 Oct | 10 Nov |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $k$ | 6 | 6 | 8 | 6 | 4 | 4 | 8 | 4 | 4 | 6 |
| $k$ / $\eta$ | 6/0 | 6/0 | 3/10 | 4/5 | 4/0 | 6/5 | 1.5/25 | 1/10 | 1/15 | 4/5 |
| $k$ / $T$ | 6/5 | 6/0 | 4/30 | 4/30 | 2/120 | 6/5 | 3/480 | 1.5/60 | 4/0 | 4/60 |

**Table 6.** GARCH results for the test window in Table 4. Initial width is the distance between the first position’s rounded bounds. In each window, $\Delta R$ is the 30-day GARCH return minus the fixed-width return under the same reset rule, in percentage points (pp). The last two columns summarize all ten windows.

| Reset rule | Parameters $k$ / $\eta$ / $T$ | Initial width, USDC | 60-day calibration return, % | Resets | 30-day test return, % | $\Delta R$, pp | Median $\Delta R$ over 10 windows, pp | Wins over 10 windows |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Immediate | 4 / — / — | 202.32 | 14.92 | 4 | 1.26 | 4.27 | 1.28 | 7/10 |
| Price buffer | 1 / 10 / — | 51.17 | 17.27 | 16 | −5.80 | −0.11 | −0.49 | 3/10 |
| Timer | 1.5 / — / 60 | 78.02 | 15.52 | 18 | −5.37 | −1.48 | −1.03 | 4/10 |

![Range widths and return differences between GARCH and fixed-width strategies](preview/markdown/04_garch.png)

*Figure 3. (a) Actual GARCH width and fixed width before tick rounding ($\tau=40$, 810 USDC) with immediate resets. (b) Return differences $\Delta R$ by test window and reset rule.*

**Effect of GARCH.** With immediate resets, GARCH beat the baseline in seven windows. The median $\Delta R$ was +1.28 pp, with values from −5.15 to +4.27 pp. In the window starting 11 September, GARCH earned 12,624.60 USDC while the baseline lost 30,032.79 USDC. Inventory revaluation accounted for 38,052.73 USDC of the 42,657.39 USDC advantage. Across all windows, switching to GARCH increased resets from 25 to 26 without a buffer, from 32 to 45 with a price buffer and from 34 to 48 with a timer.

**Effect of delay.** At the same $k$, the price buffer beat immediate resets in three windows, trailed in two and tied in five. The timer trailed in five and tied in five. In the window starting 10 November, GARCH with a one-hour timer trailed immediate GARCH by 99,561 USDC. Reducing $k$ from 6 to 4 while retaining immediate resets reduced ending wealth by 424 USDC. Adding the timer at $k=4$ reduced wealth by a further 99,137 USDC.

<!-- SOURCE Tables 5, 6 and Fig. 3: experiments/results/exit_widths_2026/calibration.csv, experiments/results/garch_buffer_joint_grid_2026/{calibration,moves}.csv and garch_diagnostics.json, experiments/results/single_range_linear_2026/{capital_by_window,attribution}.csv, experiments/results/garch_buffer_ablation_2026/comparison.csv. -->

<!-- PAGE 5 -->

## 5. Returns, risk and market regimes

**Table 7.** Medians across ten windows, except for total resets and wins. Turnover is the LP’s swap volume divided by $W_0$. Costs include gas, swap fees and slippage. A win denotes the highest net return among all nine portfolios in a window.

| Strategy | $R$, % | MDD, % | Sharpe ratio | Turnover | LP fees, 1,000 USDC | Costs, USDC | Resets | Wins |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed / immediate | 0.24 | 5.09 | 0.19 | 0.84 | 34.8 | 664 | 25 | 0 |
| Fixed / price buffer | 2.33 | 6.45 | 1.52 | 0.67 | 55.0 | 529 | 32 | 1 |
| Fixed / timer | 0.94 | 6.41 | 0.73 | 0.67 | 37.2 | 532 | 34 | 0 |
| GARCH / immediate | 0.20 | 7.18 | 0.28 | 1.02 | 30.6 | 799 | 26 | 0 |
| GARCH / price buffer | −0.40 | 7.86 | −0.02 | 1.27 | 34.1 | 1,000 | 45 | 0 |
| GARCH / timer | −0.79 | 8.06 | −0.24 | 1.47 | 33.9 | 1,153 | 48 | 0 |
| B&H 100% WETH | 3.49 | 12.01 | 1.20 | 0.00 | 0.0 | 0 | 0 | 4 |
| Uniswap V2 | 1.91 | 6.10 | 1.20 | 0.00 | — | 14 | 0 | 3 |
| Passive V3 | 2.06 | 4.53 | 2.67 | 0.02 | 23.6 | 222 | 0 | 2 |

*Maximum drawdown (MDD) uses daily portfolio values and their running peak. The annualized Sharpe ratio is $\sqrt{365}\,\bar r_d/s(r_d)$ with a zero risk-free rate. Estimates based on 30 days are imprecise. V2 reserves include accrued fees.*

![Net returns for nine portfolios and the November performance gap between GARCH reset rules](preview/markdown/05_results.png)

*Figure 4. (a) Circles mark the highest return in each window. (b) The November GARCH timer shortfall of 99,561 USDC comprised 90,394 from inventory revaluation, 8,789 from lower fees and 378 from higher costs.*

**Table 8.** Mean daily returns in basis points. F and G denote fixed and GARCH widths. The suffixes 0, P and T denote immediate resets, price buffers and timers. For the previous seven daily WETH log returns, if $|\sum r_i|/\sum|r_i|\ge0.6$, the sign of the sum determines the trend. Otherwise the regime is mixed.

| Regime | Days | F0 | FP | FT | G0 | GP | GT | B&H | V2 | V3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uptrend | 23 | 12.9 | 20.8 | 20.2 | −1.9 | 7.9 | −4.5 | 15.4 | 7.4 | −6.1 |
| Mixed | 240 | 0.1 | −1.1 | −0.5 | 0.8 | −4.1 | −3.7 | 7.3 | 3.7 | −1.8 |
| Downtrend | 37 | −84.6 | −81.1 | −79.2 | −65.2 | −75.6 | −104.1 | −88.6 | −43.2 | −102.7 |

On the 37 downtrend days, GARCH with a timer lost 38.9 basis points more per day on average than GARCH with immediate resets. Adjacent days share six of the seven observations used to classify regimes.

**Medians.** With immediate resets, the median within-window advantage of GARCH was 1.28 pp. The separate median returns were 0.20% for GARCH and 0.24% for the baseline.

**Conclusions.** At fixed width, the price buffer beat the baseline four times and tied three times. The timer won three times and tied five times. Both had a median advantage of zero. The price buffer led active strategies by median return (2.33%). WETH led overall (3.49% median return, 12.01% median drawdown). The price buffer won the window starting 14 April. Passive portfolios won the other nine. We study one V3 pool, use overlapping calibration periods and assume that adding liquidity leaves historical prices and volumes unchanged.

<!-- SOURCE Tables 7, 8 and Fig. 4: report/figures/window_metrics.csv, experiments/results/single_range_linear_2026/daily_linear.csv, experiments/results/garch_buffer_joint_grid_2026/{daily,attribution}.csv, experiments/results/exit_widths_2026/daily.csv, report/research_tables.py. -->

### References and reproducibility

1. Adams, H., et al. [Uniswap v3 Core](https://app.uniswap.org/whitepaper-v3.pdf), 2021. [V3 contracts](https://github.com/Uniswap/v3-core/tree/v1.0.0/contracts).
2. Urusov, A., et al. [Dynamic Liquidity Provision in Decentralized Markets](https://arxiv.org/abs/2505.15338v2), 2026, Tables 2 and 4. [Code and data](https://github.com/AndreyUrus/Uniswap-v3-LP-dynamic-tau-strategies-research/tree/69a5b753cb5c36cdb3a71807e27172a3b03b0608).
3. Logarithm Labs. [fractal-defi 1.4.0](https://github.com/Logarithm-Labs/fractal-defi/releases/tag/v1.4.0).
4. [Tenderly Ethereum RPC](https://tenderly.co/products/node). WETH/USDC pools on [Uniswap V3](https://etherscan.io/address/0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640) and [Uniswap V2](https://etherscan.io/address/0xb4e16d0168e52d35cacd2c6185b44281ec28c9dc).
5. Sheppard, K. [ARCH. Analytical Forecasts](https://arch.readthedocs.io/en/latest/univariate/forecasting.html).
6. Project repository. Setup (`README.md`), methods (`docs/backtesting_protocol.md`), figures (`report/preview/README.md`) and results (`report/figures/window_metrics.csv`).
