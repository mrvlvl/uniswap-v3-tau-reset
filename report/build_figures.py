"""Generate the LaTeX tables and vector figures from saved backtests."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np


REPORT = Path(__file__).resolve().parent
RESULTS = REPORT.parent / "experiments" / "results"
INPUTS = REPORT / "inputs"
FIGURES = REPORT / "figures"
LINEAR = RESULTS / "single_range_linear_2026"
GARCH = RESULTS / "garch_buffer_joint_grid_2026"
PASSIVE = RESULTS / "exit_widths_2026"
CAPITAL = 1_000_000
BLUE, RUST, GREEN, INK, GRAY = "#275984", "#9d5539", "#3c756b", "#25323a", "#79828b"
RULES = ("immediate", "price_buffer", "down_timer")
ACTIVE = tuple(f"{width}_{rule}" for width in ("linear", "garch") for rule in RULES)
PASSIVES = ("hold_weth", "v2", "passive_v3")
STRATEGIES = ACTIVE + PASSIVES
NAMES = ("Линейная, сразу", "Линейная, ценовой", "Линейная, таймер",
         "GARCH, сразу", "GARCH, ценовой", "GARCH, таймер",
         "Buy & hold WETH", "Uniswap V2", "Пассивная V3")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlesize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#a0a9b0",
    "axes.linewidth": 0.55, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK,
    "ytick.color": INK, "legend.fontsize": 7.3, "legend.frameon": False, "grid.color": "#e0e5e9",
    "grid.linewidth": 0.55, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans",
})


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def load(path):
    return json.loads(path.read_text())


def export(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def date(timestamp):
    return datetime.fromtimestamp(float(timestamp), tz=timezone.utc)


def panel(ax, title):
    ax.set_title(title, loc="left", fontweight="normal", pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y")


def pct(value, decimals=2):
    return f"{value:.{decimals}f}".replace(".", "{,}")


def time_path(ax, name, episode, trace):
    focus = episode[name]["focal_event"]
    samples = [row for row in trace if row["strategy"] == name and row["series"] == "sample"]
    actions = [row for row in trace if row["strategy"] == name and row["series"] == "action"]
    all_prices = sorted(samples + actions, key=lambda row: (int(row["timestamp"]), int(row["block"])))
    # Exact block times come from action rows; the price path keeps the last swap per minute.
    ax.plot([date(row["timestamp"]) for row in all_prices], [float(row["price"]) for row in all_prices],
            color=INK, lw=0.9, label="Цена WETH", zorder=3)
    t = [date(row["timestamp"]) for row in all_prices]
    lows = [float(row["lower"]) for row in all_prices]
    highs = [float(row["upper"]) for row in all_prices]
    ax.fill_between(t, lows, highs, step="post", color=BLUE, alpha=0.10)
    ax.step(t, lows, where="post", color=BLUE, lw=0.95, label="Рабочая граница")
    ax.step(t, highs, where="post", color=BLUE, lw=0.95)
    if name == "price_buffer":
        expiry = next(int(row["timestamp"]) for row in actions if row["event"] == "execute")
        old_threshold = [row for row in all_prices if int(row["timestamp"]) < expiry]
        ax.hlines(float(old_threshold[-1]["price_threshold"]), t[0], date(expiry),
                  ls="--", color=RUST, lw=0.9, label=r"Порог $\eta$ до переноса")
    if name == "down_timer":
        wait = max(int(row["timestamp"]) for row in actions
                   if row["event"] == "wait" and int(row["timestamp"]) < focus)
        ax.axvspan(date(wait), date(focus), color=GREEN, alpha=0.17, label="Отсчёт таймера")
    for event, color, marker, label in (
            ("signal", RUST, "v", "Сигнал"), ("execute", BLUE, "D", "Перенос"), ("return", GREEN, "o", "Возврат")):
        relevant = [row for row in actions if row["event"] == event]
        if relevant:
            ax.scatter([date(row["timestamp"]) for row in relevant], [float(row["price"]) for row in relevant],
                       s=14, marker=marker, edgecolor="white", linewidth=0.3, color=color, label=label, zorder=5)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=5, tz=timezone.utc))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=timezone.utc))
    ax.set_ylabel("USDC за WETH")
    ax.set_xlabel(f"{date(focus):%d.%m.%Y}, UTC")
    if name != "immediate":
        near = [float(row["price"]) for row in all_prices]
        near += lows if name == "down_timer" else [float(row["price_threshold"]) for row in old_threshold]
        spread = max(near) - min(near)
        ax.set_ylim(min(near) - 0.10 * spread, max(near) + 0.25 * spread)
    ax.legend(loc="upper right", ncol=2, handlelength=1.5, columnspacing=1.0, fontsize=6.7,
              frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)


def figure_one(episode, trace):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 1.98), layout="constrained")
    lower, upper = 1950, 2050
    p = np.linspace(1900, 2100, 251)
    z = np.sqrt(np.clip(p, lower, upper))
    x = 1 / z - 1 / np.sqrt(upper)
    y = z - np.sqrt(lower)
    weth = p * x / (p * x + y)
    panel(a, "а. Состав позиции V3")
    a.axvspan(lower, upper, color=BLUE, alpha=0.09)
    a.plot(p, 100 * weth, color=BLUE, label="Доля WETH")
    a.plot(p, 100 * (1 - weth), color=RUST, ls="--", label="Доля USDC")
    a.set(xlabel="Цена, USDC за WETH", ylabel="Доля в стоимости, %", yticks=[0, 25, 50, 75, 100])
    a.legend(loc="center right")
    panel(b, r"б. Немедленный перенос, $\tau=5$")
    time_path(b, "immediate", episode, trace)
    export(fig, "01_clmm_and_reset")


def september_table():
    uniform = rows(RESULTS / "urusov_tables/table2_uniform.csv")
    native = {r["tau_paper"]: r for r in rows(RESULTS / "fractal_onchain_september_2024/table2_builtin.csv")}
    columns = ("published_lp_fees", "paper_rules_lp_fees", "fixed_liquidity_fractal_fees_lp_fees",
               "author_export_capital_including_fees", "fixed_liquidity_fractal_fees_capital_including_fees")
    return [f"{r['tau']} & {r['epochs']} & " + " & ".join(
        pct(n / 1000, 1) for n in (*(float(r[c]) for c in columns[:3]), float(native[r["tau"]]["fractal_lp_fees"]),
                                  *(float(r[c]) for c in columns[3:]))) + r" \\" for r in uniform]


def waterfall(ax, labels, changes, *, minimum=None):
    prev = 0
    for i, current in enumerate(changes):
        endpoint = i in (0, len(changes) - 1)
        bottom = 0 if endpoint else prev
        height = current
        color = BLUE if endpoint else (GREEN if current >= 0 else RUST)
        ax.bar(i, height, bottom=bottom, color=color, width=0.67, zorder=3)
        now = bottom + height
        if not i == len(changes) - 1:
            ax.plot([i + 0.335, i + 0.665], [now, now], color=GRAY, lw=0.65)
        if minimum is None:
            y, pad = max(bottom, now) if height >= 0 else min(bottom, now), (3 if height >= 0 else -3)
        else:
            y, pad = max(bottom, now), 3
        value = f"{current:.1f}" if endpoint else f"{current:+.1f}"
        ax.annotate(value.replace(".", ",").replace("-", "−"), (i, y), xytext=(0, pad),
                    textcoords="offset points", va="bottom" if pad > 0 else "top", ha="center",
                    fontsize=6.9)
        prev = now
    ax.set_xticks(range(len(labels)), labels)
    ax.axhline(0, color=INK, lw=0.65)
    ax.tick_params(axis="x", length=0)
    if minimum is not None:
        ax.set_ylim(bottom=minimum)


def figure_two(profile):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.26), layout="constrained",
                              gridspec_kw={"width_ratios": (0.8, 1.45)})
    r = rows(INPUTS / "september_profile.csv")
    bounds = [float(line["lower_usdc"]) for line in r] + [float(r[-1]["upper_usdc"])]
    panel(a, "а. Историческая ликвидность")
    a.stairs([float(line["author_liquidity"]) / 1e6 for line in r], bounds, color=RUST, lw=1.15,
             baseline=None, label="Модель авторов")
    a.stairs([float(line["onchain_liquidity"]) / 1e6 for line in r], bounds, color=BLUE, lw=1.0,
             baseline=None, label="Ethereum по тикам")
    a.axvline(profile["onchain_initial_price"], color=GRAY, lw=0.8, ls=":")
    a.set(xlabel="Цена, USDC за WETH", ylabel=r"Ликвидность $L$, млн")
    a.legend(loc="upper left")
    data = {r["step"]: float(r["lp_fees_usdc"]) / 1000 for r in
            rows(RESULTS / "fractal_onchain_september_2024/table2_fee_bridge.csv") if r["tau"] == "5"}
    keys = ("published", "full_mark_fixed_l_on_author_inputs", "diluted_share_on_author_inputs",
            "fractal_aggregate_on_author_inputs", "onchain_l_with_author_filter",
            "onchain_l_without_author_filter", "stock_tau_reset")
    values = [data[k] for k in keys]
    panel(b, r"б. Расхождение в LP-комиссиях, $\tau=5$")
    waterfall(b, ["Статья", "Запасы\nи $L$", "Доля\nLP", "Модель\nкомиссии", "$L$ из\nSwap",
                  "Фильтр\nLRF", "Ряд и\nграницы", "Fractal"],
              [values[0], *np.diff(values), values[-1]], minimum=80)
    b.set(ylabel="тыс. USDC", ylim=(80, 175))
    export(fig, "02_validation")


def paired_bars(ax, labels, differences):
    series = len(differences)
    width = 0.76 / series
    index = np.arange(len(labels))
    for j, (name, data, color, hatch) in enumerate(differences):
        x = index + (j - (series - 1) / 2) * width
        ax.bar(x, data, width=0.91 * width, color=color, edgecolor=color, hatch=hatch, label=name,
               linewidth=0.35, zorder=3)
        zero = np.abs(data) < 1e-8
        ax.scatter(x[zero], np.zeros(zero.sum()), s=6, color=color, edgecolors="white", linewidth=0.23, zorder=5)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(index, labels)
    ax.set_xlim(-0.56, len(labels) - 0.44)
    ax.set(xlabel="Начало тестового окна, UTC", ylabel="Разница, п.п.")
    ax.margins(y=0.2)
    ax.legend(loc="best", ncol=series, handlelength=1.2, columnspacing=1.2)


def figure_three(episode, trace, labels, returns):
    fig = plt.figure(figsize=(7.1, 3.45), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=(0.45, 1.2, 1.25))
    timeline, a, b, bar = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1]), fig.add_subplot(grid[2, :])
    timeline.set_axis_off()
    timeline.barh(0, 60, left=-60, height=0.46, color="#e0e8ef")
    timeline.barh(0, 30, left=0, height=0.46, color="#dcebe5")
    timeline.text(-30, 0, "60 дней · выбор параметров", va="center", ha="center")
    timeline.text(15, 0, "30 дней · тест", va="center", ha="center")
    timeline.set(xlim=(-60, 30), ylim=(-0.26, 0.29))
    panel(a, r"а. Ценовой буфер, $\eta=35$")
    time_path(a, "price_buffer", episode, trace)
    panel(b, r"б. Временной буфер, $T=480$ минут")
    time_path(b, "down_timer", episode, trace)
    panel(bar, "в. Буферы против немедленного переноса, линейная ширина")
    paired_bars(bar, labels, [
        ("Ценовой − сразу", returns[:, 1] - returns[:, 0], RUST, ""),
        ("Таймер − сразу", returns[:, 2] - returns[:, 0], GREEN, "///"),
    ])
    export(fig, "03_buffer_tests")


def figure_four(labels, returns, final_windows):
    fig, (width_ax, bars) = plt.subplots(2, 1, figsize=(7.1, 2.81), layout="constrained",
                                         gridspec_kw={"height_ratios": (1.0, 1.25)})
    selected = "2026-11-10"
    moves = [r for r in rows(GARCH / "moves.csv") if r["test_start"] == selected and r["strategy"] == "immediate"
             and r["status"] == "executed"]
    window = next(r for r in final_windows if r["test_start"] == selected)
    setting = window["metrics"]["linear_immediate"]["settings"]
    fixed = setting["width"] * (2 * setting["tau"] + 1)
    times = [datetime.fromisoformat(r["execution_time"]) for r in moves] + [datetime.fromisoformat(window["end_exclusive"])]
    ranges = [float(r["new_upper"]) - float(r["new_lower"]) for r in moves]
    panel(width_ax, "а. Ширина позиции при немедленном переносе, 10.11–09.12.2026")
    width_ax.step(times, ranges + ranges[-1:], where="post", color=BLUE, lw=1.25, label="GARCH, фактическая ширина")
    width_ax.scatter(times[:-1], ranges, c=BLUE, s=12, zorder=4)
    width_ax.axhline(fixed, color=RUST, ls="--", lw=1.1, label="Линейная, номинальная ширина")
    width_ax.set(xlim=(times[0], times[-1]), ylabel="USDC за WETH")
    width_ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m", tz=timezone.utc))
    width_ax.legend(loc="lower right", ncol=2)
    panel(bars, "б. Ширина GARCH минус линейная при том же правиле переноса")
    paired_bars(bars, labels, [
        (title, returns[:, i + 3] - returns[:, i], color, hatch)
        for i, (title, color, hatch) in enumerate((("Сразу", BLUE, ""), ("Ценовой", RUST, "///"), ("Таймер", GREEN, "xx")))
    ])
    export(fig, "04_garch")


def figure_five(labels, returns, wins):
    fig, (heat, attrib) = plt.subplots(1, 2, figsize=(7.1, 2.45), layout="constrained",
                                     gridspec_kw={"width_ratios": (2.1, 1.05)})
    cap_pp = max(30.0, float(np.max(np.abs(returns))))
    image = heat.imshow(returns.T, cmap="RdBu", vmin=-cap_pp, vmax=cap_pp,
                        aspect="auto", interpolation="nearest")
    heat.set_title("а. Чистая доходность по окнам, %", loc="left", fontsize=8.5, pad=6)
    heat.set_xticks(range(len(labels)), labels, rotation=38, ha="right")
    heat.set_yticks(range(len(NAMES)), NAMES)
    heat.tick_params(length=0)
    heat.axhline(5.5, color="white", lw=1.1)
    for x, y in enumerate(wins):
        heat.scatter(x, y, marker="o", facecolor="none", edgecolor="white", s=32, linewidth=1.25)
        heat.scatter(x, y, marker="o", facecolor="none", edgecolor="#17232f", s=22, linewidth=0.65)
    colorbar = fig.colorbar(image, ax=heat, fraction=0.045, pad=0.025, shrink=0.91)
    colorbar.set_ticks([-30, -15, 0, 15, 30])
    colorbar.ax.tick_params(length=2.5, labelsize=6.8)

    row = next(r for r in rows(GARCH / "attribution.csv") if r["test_start"] == "2026-11-10"
               and r["strategy"] == "down_timer" and r["reference"] == "immediate")
    values = np.array([float(row["delta_inventory_usdc"]), float(row["delta_lp_fees_usdc"]),
                       -float(row["extra_cost_usdc"]), float(row["delta_usdc"])]) / 1000
    if not np.isclose(sum(values[:3]), values[-1]):
        raise ValueError("GARCH November decomposition does not close")
    attrib.set_title("б. Вклад в разницу GARCH", loc="left", fontsize=8.5, pad=6)
    attrib.set_axisbelow(True)
    attrib.grid(axis="x")
    attrib.barh(range(4), values, color=[RUST, RUST, RUST, BLUE], height=0.57)
    for i, value in enumerate(values):
        attrib.annotate(f"{value:.1f}".replace(".", ",").replace("-", "−"), (value, i),
                        xytext=(-3, 0), textcoords="offset points", ha="right", va="center", fontsize=7)
    attrib.set_yticks(range(4), ["Запасы", "LP-комиссии", "Издержки", "Итог"])
    attrib.set(xlim=(-130, 5), xlabel="тыс. USDC")
    attrib.invert_yaxis()
    attrib.axvline(0, color=INK, lw=0.65)
    export(fig, "05_results")


def daily_paths():
    paths = defaultdict(list)
    for source, prefix, names in (
            (LINEAR / "daily_linear.csv", "", set(ACTIVE[:3])),
            (GARCH / "daily.csv", "garch_", set(RULES)),
            (PASSIVE / "daily.csv", "", {"hold", "v2", "passive_v3"})):
        for row in sorted(rows(source), key=lambda r: r["day"]):
            if row["strategy"] in names:
                paths[row["test_start"], prefix + row["strategy"]].append(float(row["capital"]))
    for (start, name), values in list(paths.items()):
        if name == "hold":
            paths[start, "hold_weth"] = [2 * value - CAPITAL for value in values]
    return paths


def result_tables(caps, returns, wins, windows):
    paths = daily_paths()
    passive = {w["test_start"]: w["metrics"] for w in load(PASSIVE / "results.json")["windows"]}
    metrics_stream, table = [], []
    for i, name in enumerate(STRATEGIES):
        local = []
        for j, window in enumerate(windows):
            start = window["test_start"]
            daily = np.r_[CAPITAL, paths[start, name]]
            if daily.size != 31 or not np.isclose(daily[-1], float(caps[j][name]), atol=0.005, rtol=0):
                raise ValueError(f"Daily trajectory does not match end capital for {start} {name}")
            changes = daily[1:] / daily[:-1] - 1
            r = returns[j, i] / 100
            mdd = max(1 - daily / np.maximum.accumulate(daily))
            sharpe = changes.mean() / changes.std(ddof=1) * np.sqrt(365)
            model = (window["metrics"].get(name) or passive[start].get(name)
                     or dict(resets=0, turnover=0, gas=0, swap_fees=0, slippage=0, fees_usdc_at_swaps=0))
            cost = sum(model[field] for field in ("gas", "swap_fees", "slippage"))
            local.append(dict(test_start=start, strategy=name, net_pnl_usdc=r * CAPITAL, return_pct=100 * r,
                              annualized_return_pct=100 * ((1 + r) ** (365 / 30) - 1), mdd_daily_pct=100 * mdd,
                              sharpe=sharpe, resets=model["resets"], turnover=model["turnover"],
                              lp_fees_usdc=model["fees_usdc_at_swaps"] if name != "v2" else "",
                              cost_usdc=cost, winner=int(wins[j] == i)))
        metrics_stream.extend(local)
        median = [statistics.median(r[k] for r in local) for k in ("return_pct", "mdd_daily_pct", "sharpe", "cost_usdc")]
        totals = [sum(r[k] for r in local) for k in ("resets", "winner")]
        table.append(NAMES[i].replace("&", r"\&") + " & " + " & ".join(
            [*(pct(v) for v in median[:3]), pct(median[-1], 0), *(str(v) for v in totals)]) + r" \\")
    with (FIGURES / "window_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics_stream[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(metrics_stream)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-only", action="store_true",
                        help="Rebuild window_metrics.csv without generating the preliminary figures and LaTeX rows.")
    args = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    caps = rows(LINEAR / "capital_by_window.csv")
    final_windows = load(LINEAR / "results.json")["windows"]
    if [r["test_start"] for r in caps] != [w["test_start"] for w in final_windows] or len(caps) != 10:
        raise ValueError("Capital and window results are misaligned")
    labels = [datetime.fromisoformat(r["test_start"]).strftime("%d.%m") for r in caps]
    returns = np.array([[float(r[name]) / CAPITAL * 100 - 100 for name in STRATEGIES] for r in caps])
    wins = returns.argmax(axis=1)
    if args.metrics_only:
        result_tables(caps, returns, wins, final_windows)
        return
    examples = load(INPUTS / "examples.json")
    trace = rows(INPUTS / "november_episodes.csv")
    figure_one(examples["november"], trace)
    figure_two(examples["profile"])
    figure_three(examples["november"], trace, labels, returns)
    figure_four(labels, returns, final_windows)
    figure_five(labels, returns, wins)
    (FIGURES / "validation_rows.tex").write_text("\n".join(september_table()) + "\n" + r"\bottomrule" + "\n")
    (FIGURES / "results_rows.tex").write_text("\n".join(result_tables(caps, returns, wins, final_windows)) + "\n" + r"\bottomrule" + "\n")


if __name__ == "__main__":
    main()
