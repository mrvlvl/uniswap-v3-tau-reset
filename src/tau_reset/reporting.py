"""Generate reproducible figures and monthly tables from saved test outputs."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta
import gzip
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from .chain import UTC, read_json
from .strategy import boundary

LABELS = {
    "immediate": "Немедленный перенос", "timer": "Таймер",
    "price_buffer": "Нижний ценовой буфер", "down_timer": "Таймер только вниз",
    "symmetric_buffer": "Двусторонний ценовой буфер", "hold": "Buy & hold",
    "v2": "Uniswap V2", "passive_v3": "Пассивная Uniswap V3",
}
COLORS = dict(zip(LABELS, ("#395268", "#156e59", "#ad6819", "#6a56a9",
                          "#a64a63", "#53585e", "#42859e", "#9393a0"), strict=True))


def style(ax, ylabel):
    ax.set_ylabel(ylabel)
    ax.grid(True, color="#e5e9ec", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", " ")))


def dates(ax):
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def daily_data(out, result):
    daily = defaultdict(list)
    with (out / "daily.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["strategy"]
            day = datetime.fromisoformat(row["day"]).replace(tzinfo=UTC) + timedelta(days=1)
            daily[name].append((day, float(row["capital"]), float(row["lp_fees"]),
                                sum(float(row[key]) for key in ("gas", "swap_fees", "slippage")),
                                float(row["pnl"])))
    for name, rows in daily.items():
        if abs(rows[-1][1] - result["metrics"][name]["terminal"]) > 1e-5:
            raise ValueError(f"Daily and terminal equities disagree for {name}")
    return daily


def table_results(out, result, daily):
    keys = ("terminal", "pnl", "annual_return", "sharpe", "mdd", "resets", "turnover",
            "fees_usdc_at_swaps", "gas", "swap_fees", "slippage", "liquidated_terminal")
    with (out / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("strategy", "parameter", *keys))
        for name in LABELS:
            row = result["metrics"][name]
            writer.writerow((name, row["rule"]["parameter"], *(row[key] for key in keys)))
    with (out / "monthly.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("strategy", "calendar_month", "days", "pnl", "ending_equity",
                         "lp_fees_usdc", "total_costs_usdc"))
        for name, records in daily.items():
            previous_fees = previous_costs = 0.0
            by_month = defaultdict(list)
            for record in records:
                by_month[(record[0] - timedelta(days=1)).strftime("%Y-%m")].append(record)
            for month, rows in by_month.items():
                _, end_value, fees, costs, _ = rows[-1]
                writer.writerow((name, month, len(rows), sum(row[-1] for row in rows), end_value,
                                 fees - previous_fees, costs - previous_costs))
                previous_fees, previous_costs = fees, costs


def equity_figure(out, result, daily):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios": [2, 1]})
    for name, rows in daily.items():
        axes[0].plot([row[0] for row in rows], [row[1] for row in rows], color=COLORS[name],
                     lw=2 if name == "timer" else 1.15, label=LABELS[name])
    axes[0].axhline(result["metrics"]["timer"]["settings"]["capital"], linewidth=0.7,
                    color="#717c83", linestyle=":")
    axes[0].set_title("Капитал после расходов на закрытии каждого UTC-дня")
    axes[0].legend(ncol=2, fontsize=8, loc="best", frameon=False)
    for name in ("immediate", "price_buffer"):
        deltas = [timer[1] - other[1] for timer, other in zip(daily["timer"], daily[name], strict=True)]
        axes[1].plot([row[0] for row in daily[name]], deltas, color=COLORS[name],
                     label=f"Таймер минус {LABELS[name].lower()}")
    axes[1].axhline(0, linewidth=0.8, color="#819099")
    axes[1].legend(fontsize=8, frameon=False)
    style(axes[0], "Капитал, USDC")
    style(axes[1], "Разность, USDC")
    dates(axes[1])
    fig.savefig(out / "equity.png", dpi=160)
    plt.close(fig)


def risks_and_costs(out, result, daily):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
    for name, rows in daily.items():
        peak = result["metrics"][name]["settings"]["capital"]
        drawdown = []
        for _, equity, *_ in rows:
            peak = max(peak, equity)
            drawdown.append(100 * (1 - equity / peak))
        axes[0].plot([row[0] for row in rows], drawdown, color=COLORS[name],
                     lw=2 if name == "timer" else 1.1, label=LABELS[name])
    axes[0].set_title("Просадка по дневным оценкам")
    axes[0].legend(ncol=2, fontsize=8, loc="best", frameon=False)
    for name in ("timer", "immediate", "price_buffer"):
        rows = daily[name]
        for column, linestyle in ((2, "-"), (3, "--")):
            axes[1].plot([row[0] for row in rows], [row[column] for row in rows],
                         color=COLORS[name], ls=linestyle,
                         label=f"{LABELS[name]} · {'комиссии LP' if column == 2 else 'расходы'}")
    axes[1].set_title("Накопленные LP-комиссии и расходы")
    axes[1].legend(ncol=2, fontsize=7.5, loc="best", frameon=False)
    style(axes[0], "Просадка, %")
    style(axes[1], "Сумма, USDC")
    dates(axes[1])
    fig.savefig(out / "risk_and_costs.png", dpi=160)
    plt.close(fig)


def range_figure(out, result):
    path = out / "timer.csv.gz"
    if not path.exists():
        return
    first_signal = None
    opened = None
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["event"] == "initial":
                opened = int(row["timestamp"])
            if row["signal_block"] and row["signal_block"] == row["block"]:
                first_signal = int(row["timestamp"])
                break
    if opened is None:
        raise ValueError("Timer trajectory is missing the opening action")
    focus = first_signal if first_signal is not None else opened
    settings = result["metrics"]["timer"]["settings"]
    times, prices, lower, upper, actions, signals = [], [], [], [], [], []
    observed_signals = set()
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            timestamp = int(row["timestamp"])
            if timestamp < focus - 12 * 3600 or not row["center"]:
                continue
            if timestamp > focus + 12 * 3600:
                break
            time = datetime.fromtimestamp(timestamp, UTC)
            center = int(row["center"])
            p = float(row["price"])
            times.append(time)
            prices.append(p)
            lower.append(boundary(center - settings["tau"], settings["width"])[2])
            upper.append(boundary(center + settings["tau"] + 1, settings["width"])[2])
            if row["event"] == "execute":
                actions.append((time, p))
            signal = row["signal_block"]
            if signal and signal == row["block"] and signal not in observed_signals:
                signals.append((time, p))
                observed_signals.add(signal)
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    ax.plot(times, prices, label="Цена пула", color="#395268", lw=1.1)
    ax.plot(times, lower, color="#156e59", lw=1, drawstyle="steps-post", label="Границы позиции")
    ax.plot(times, upper, color="#156e59", lw=1, drawstyle="steps-post")
    if signals:
        ax.scatter(*zip(*signals), marker="x", s=65, label="Сигнал", color="#ad6819", zorder=4)
    if actions:
        ax.scatter(*zip(*actions), facecolors="none", edgecolors="#a64a63", s=60,
                   label="Исполнение", zorder=3)
    ax.legend(frameon=False, loc="best")
    ax.set_title("Диапазон около первого сигнала таймера" if first_signal else "Диапазон после первого открытия")
    style(ax, "Цена, USDC/WETH")
    dates(ax)
    fig.savefig(out / "range.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("experiments/results/ethereum"))
    args = parser.parse_args()
    result = read_json(args.out / "test.json")
    daily = daily_data(args.out, result)
    table_results(args.out, result, daily)
    equity_figure(args.out, result, daily)
    risks_and_costs(args.out, result, daily)
    range_figure(args.out, result)


if __name__ == "__main__":
    main()
