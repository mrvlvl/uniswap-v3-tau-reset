"""Draw the working ranges and exact executions of the frozen holdout strategies."""

import argparse
from collections import namedtuple
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from tau_reset.chain import UTC, read_json, utc
from tau_reset.replay import assert_digest
from tau_reset.reporting import COLORS, style
from tau_reset.simulate import Headers, TRACE_HEADER, run
from tau_reset.strategy import Rule, Settings, boundary

import matplotlib.pyplot as plt
import matplotlib.dates as mdates


INTERVAL = 300
NAMES = ("timer", "price_buffer")
TITLES = {"timer": "Двусторонний таймер", "price_buffer": "Нижний ценовой буфер"}
TraceRow = namedtuple("TraceRow", TRACE_HEADER)


class RangeTrace:
    def __init__(self, blocks):
        self.samples = {}
        self.executions = []
        self.signals = []
        self.pending_blocks = iter(sorted(set(blocks)))
        self.next_block = next(self.pending_blocks, None)
        self.before_execution = {}
        self.last_state = None

    def writerow(self, row):
        row = TraceRow._make(row)
        while self.next_block is not None and self.next_block < row.block:
            self.before_execution.setdefault(self.next_block, self.last_state)
            self.next_block = next(self.pending_blocks, None)
        self.samples[row.timestamp // INTERVAL] = row
        if row.event in ("initial", "execute"):
            if row.block == self.next_block:
                self.before_execution.setdefault(row.block, self.last_state)
            self.executions.append(row)
        elif row.block == row.signal_block and (not self.signals or row.block != self.signals[-1].block):
            self.signals.append(row)
        if row.event == "swap" and row.block == self.next_block:
            self.before_execution[row.block] = row
        self.last_state = row


def ranges_for(trace, result):
    width, tau = result["settings"]["width"], result["settings"]["tau"]
    eta = result["rule"]["parameter"] if result["rule"]["kind"] == "price_buffer" else 0
    rows = []
    for row in trace.executions:
        lower = boundary(row.center - tau, width)[2]
        upper = boundary(row.center + tau + 1, width)[2]
        rows.append(dict(
            event=row.event, block=row.block, time_utc=datetime.fromtimestamp(row.timestamp, UTC).isoformat(),
            price_usdc=row.price, lower_usdc=lower, upper_usdc=upper,
            lower_trigger_usdc=boundary(row.center - tau - eta, width)[2] if eta else None,
            capital_usdc=row.capital,
        ))
    return rows


def draw(out, report, traces, ranges):
    buckets = sorted(set(traces["timer"].samples) & set(traces["price_buffer"].samples))
    x = [datetime.fromtimestamp((bucket + 1) * INTERVAL, UTC) for bucket in buckets]
    price = np.array([traces["timer"].samples[bucket].price for bucket in buckets])
    end = datetime.fromisoformat(report["end_exclusive"]).replace(tzinfo=UTC)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9.5), sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios": (2, 2, 1.15)})

    for name, ax in zip(NAMES, axes[:2], strict=True):
        color = COLORS[name]
        periods = ranges[name]
        starts = [datetime.fromisoformat(row["time_utc"]) for row in periods]
        parameter = report["metrics"][name]["rule"]["parameter"]
        label = f"T = {parameter} мин" if name == "timer" else f"η = {parameter}"
        ax.set_title(f"{TITLES[name]} · {label}", loc="left", weight="bold", color=color)
        ax.plot(x, price, color="#34445a", lw=1, label="Цена WETH")
        for i, (row, left, right) in enumerate(zip(periods, starts, [*starts[1:], end], strict=True)):
            shade = color if i else "#5c6877"
            band = row["lower_usdc"], row["upper_usdc"]
            ax.fill_between((left, right), *band, color=shade, alpha=0.11,
                            label="Рабочий диапазон" if i == 0 else None)
            for value in band:
                ax.hlines(value, left, right, color=shade, lw=1.1)
            if row["lower_trigger_usdc"] is not None:
                ax.hlines(row["lower_trigger_usdc"], left, right, color=color, lw=1.2, linestyles="--",
                          label="Нижний порог переноса" if i == 0 else None)
            if row["event"] == "execute":
                ax.scatter(left, row["price_usdc"], s=52, color=color, edgecolors="white", zorder=5,
                           label="Цена исполнения")
                ax.annotate(f'{left:%d.%m %H:%M} UTC\n{row["price_usdc"]:,.0f} USDC'.replace(",", " "),
                            xy=(left, row["price_usdc"]), xytext=(9, 15), textcoords="offset points",
                            fontsize=9, color=color)
        if name == "price_buffer":
            for i, signal in enumerate(traces[name].signals):
                time = datetime.fromtimestamp(signal.timestamp, UTC)
                ax.scatter(time, signal.price, s=38, marker="v", facecolors="white", edgecolors=color,
                           zorder=5, label="Цена сигнала" if i == 0 else None)
                ax.annotate(f"Сигнал {signal.price:,.0f}".replace(",", " "), xy=(time, signal.price),
                            xytext=(-10, -14), textcoords="offset points", ha="right", va="top",
                            fontsize=9, color=color)
        for other in NAMES:
            for transfer in ranges[other][1:]:
                ax.axvline(datetime.fromisoformat(transfer["time_utc"]), color=COLORS[other],
                           alpha=0.65 if other == name else 0.3, lw=1, ls=":" if other != name else "-")
        style(ax, "USDC за WETH")
        ax.legend(loc="upper right", fontsize=8.5, frameon=False, ncol=2)

    bottom = min(ax.get_ylim()[0] for ax in axes[:2])
    top = max(ax.get_ylim()[1] for ax in axes[:2])
    for ax in axes[:2]:
        ax.set_ylim(bottom, top)

    ax = axes[2]
    delta = [traces["timer"].samples[bucket].capital - traces["price_buffer"].samples[bucket].capital
             for bucket in buckets]
    ax.plot(x, delta, color=COLORS["timer"], lw=1.3)
    ax.axhline(0, color="#89939d", lw=0.8)
    for name in NAMES:
        for row in ranges[name][1:]:
            ax.axvline(datetime.fromisoformat(row["time_utc"]), color=COLORS[name], alpha=0.65, lw=1)
    ax.set_title("Капитал таймера минус капитал ценового буфера", loc="left", weight="bold")
    style(ax, "Разница, USDC")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=4, tz=UTC))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m", tz=UTC))
    ax.set_xlabel("2026 год, UTC")
    ax.set_xlim(datetime.fromisoformat(report["start"]).replace(tzinfo=UTC), end)
    fig.savefig(out / "ranges_and_resets.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed/ethereum"))
    parser.add_argument("--out", type=Path, default=Path("experiments/results/buffers_2026"))
    args = parser.parse_args()
    report = read_json(args.out / "test.json")
    frozen = read_json(args.out / "calibration.json")
    verified = read_json(args.processed / "verified.json")
    if report["events_sha256"] != verified["events_sha256"]:
        raise ValueError("The replay does not match the saved holdout archive")
    assert_digest(args.processed / "events.jsonl.gz", verified["events_sha256"])
    assert_digest(args.out / "calibration.json", report["calibration_sha256"])

    blocks = [block for name in NAMES for block in report["metrics"][name]["execution_blocks"]]
    traces = {name: RangeTrace(blocks) for name in NAMES}
    variants = [(name, Rule(**report["metrics"][name]["rule"]), Settings(**report["metrics"][name]["settings"]))
                for name in NAMES]
    headers = Headers(args.processed / "execution_headers.json", None)
    headers.rows.update(frozen["extra_headers"])
    headers.rows.update(report["extra_headers"])
    results, _ = run(args.processed, verified, variants, report["start"], report["end_exclusive"], headers, traces)

    ranges = {}
    signal_rows = []
    for name in NAMES:
        result = report["metrics"][name]
        trace = traces[name]
        np.testing.assert_array_equal([row.block for row in trace.executions], result["execution_blocks"])
        np.testing.assert_allclose(results[name]["terminal"], result["terminal"], atol=0.005, rtol=0)
        ranges[name] = ranges_for(trace, result)
        for signal in trace.signals:
            signal_rows.append(dict(strategy=name, block=signal.block, side=signal.side,
                                    time_utc=datetime.fromtimestamp(signal.timestamp, UTC).isoformat(),
                                    price_usdc=signal.price, execution_block=signal.due_block))
        for row, execution in zip(ranges[name], trace.executions, strict=True):
            if row["event"] != "execute":
                continue
            for other in NAMES:
                sample = traces[other].before_execution.get(row["block"])
                if sample is not None:
                    row[f"{other}_weth_share_before"] = sample.asset_weth * sample.price / sample.capital
            row["weth_share_after"] = execution.asset_weth * execution.price / execution.capital
    rows = [dict(strategy=name, **row) for name in NAMES for row in ranges[name]]
    for filename, records in (("range_executions.csv", rows), ("range_signals.csv", signal_rows)):
        columns = list(dict.fromkeys(key for row in records for key in row))
        with (args.out / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(records)
    draw(args.out, report, traces, ranges)


if __name__ == "__main__":
    main()
