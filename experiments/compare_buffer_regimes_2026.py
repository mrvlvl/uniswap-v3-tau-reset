"""Compare the frozen buffers with 100% WETH in two 30-day market regimes."""

import argparse
from collections import namedtuple
from datetime import datetime
from itertools import chain, groupby
import math
from pathlib import Path

from calibrate_buffers_2026 import get_headers, write_rows
from tau_reset.chain import UTC, read_json, store_json, utc
from tau_reset.replay import assert_digest, price
from tau_reset.simulate import DAY, TRACE_HEADER, events, run
from tau_reset.strategy import Rule, Settings


STRATEGIES = ("price_buffer", "timer")
WINDOW_DAYS = 30
TraceRow = namedtuple("TraceRow", TRACE_HEADER)


class SignalTrace:
    def __init__(self):
        self.signals = []

    def writerow(self, values):
        row = TraceRow._make(values)
        if row.event != "swap" or row.signal_block != row.block:
            return
        if not self.signals or self.signals[-1]["block"] != row.block:
            self.signals.append(dict(
                block=row.block, time_utc=datetime.fromtimestamp(row.timestamp, UTC).isoformat(),
                direction=row.side, signal_price=row.price, execution_block=row.due_block,
                high_since_signal=row.price, signal_block_close=row.price,
            ))
        latest = self.signals[-1]
        latest["high_since_signal"] = max(latest["high_since_signal"], row.price)
        latest["signal_block_close"] = row.price


def market_windows(path, verified, start, end):
    ends = sorted(utc(day) for day in verified["limits"] if utc(start) + WINDOW_DAYS * DAY <= utc(day) <= utc(end))
    starts = {stop - WINDOW_DAYS * DAY for stop in ends}
    opens, daily = {}, {}
    spot = price(verified["initial"]["sqrt_price"])
    boundary = min(starts) + DAY
    for _, group in groupby(events(path), key=lambda row: row[0]):
        first = next(group)
        time = first[2]
        while boundary <= time:
            daily[boundary] = spot
            boundary += DAY
        if time >= ends[-1]:
            break
        swapped = False
        for row in chain((first,), group):
            if row[3] == "swap":
                spot = price(row[4])
                swapped = True
        day = time // DAY * DAY
        if swapped and day in starts:
            opens.setdefault(day, spot)

    windows = []
    for stop in ends:
        begin = stop - WINDOW_DAYS * DAY
        marks = [opens[begin], *(daily[t] for t in range(begin + DAY, stop + 1, DAY))]
        changes = [math.log(b / a) for a, b in zip(marks, marks[1:])]
        windows.append(dict(
            start=datetime.fromtimestamp(begin, UTC).date().isoformat(),
            end_exclusive=datetime.fromtimestamp(stop, UTC).date().isoformat(),
            open_price=marks[0], end_price=marks[-1], weth_return=marks[-1] / marks[0] - 1,
            day_close_low=min(marks), day_close_high=max(marks),
            directionality=abs(sum(changes)) / sum(map(abs, changes)) if any(changes) else 0.0,
        ))
    return windows


def compare_window(processed, verified, frozen, holdout, window, online):
    variants = [(name, Rule(**holdout["metrics"][name]["rule"]), Settings(**holdout["metrics"][name]["settings"]))
                for name in STRATEGIES]
    settings = variants[0][2]
    # Reuse the engine's pure 50/50 hold for the common opening price and daily marks.
    variants.append(("hold_50_50", Rule("hold"), settings))
    headers = get_headers(processed, online)
    headers.rows.update(frozen["extra_headers"])
    headers.rows.update(holdout["extra_headers"])
    traces = {name: SignalTrace() for name in STRATEGIES}
    metrics, portfolios = run(processed, verified, variants, window["start"], window["end_exclusive"], headers, traces)
    hold = metrics.pop("hold_50_50")
    start_capital = settings.capital
    weth_capital = start_capital * (1 + window["weth_return"])
    if not math.isclose(weth_capital, 2 * hold["terminal"] - start_capital, abs_tol=0.005, rel_tol=0):
        raise ArithmeticError("WETH benchmark does not match the engine's opening and closing marks")
    metrics["hold_weth"] = {
        "terminal": weth_capital, "pnl": weth_capital - start_capital, "return": window["weth_return"],
        "resets": 0, "fees_usdc_at_swaps": 0.0, "gas": 0.0, "swap_fees": 0.0, "slippage": 0.0,
    }
    daily = []
    for portfolio in portfolios:
        hold_only = portfolio.name == "hold_50_50"
        for day, capital, *_ in portfolio.days:
            daily.append(dict(strategy="hold_weth" if hold_only else portfolio.name,
                              day=datetime.fromtimestamp(day, UTC).date().isoformat(),
                              capital=2 * capital - start_capital if hold_only else capital))
    return metrics, daily, headers.used, {name: trace.signals for name, trace in traces.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed/ethereum"))
    parser.add_argument("--results", type=Path, default=Path("experiments/results/buffers_2026"))
    parser.add_argument("--online", action="store_true", help="Retrieve missing execution block timestamps")
    args = parser.parse_args()
    out = args.results / "regimes"
    out.mkdir(parents=True, exist_ok=True)
    frozen_path = args.results / "calibration.json"
    frozen = read_json(frozen_path)
    holdout = read_json(args.results / "test.json")
    verified = read_json(args.processed / "verified.json")
    if verified["events_sha256"] != holdout["events_sha256"]:
        raise ValueError("The replay does not match the frozen strategy runs")
    assert_digest(frozen_path, holdout["calibration_sha256"])
    for name in STRATEGIES:
        winner, previous = frozen["winners"][name], holdout["metrics"][name]
        if (previous["settings"]["tau"], previous["rule"]["parameter"]) != (winner["tau"], winner["parameter"]):
            raise ValueError(f"Holdout parameters do not match calibration for {name}")
    path = args.processed / "events.jsonl.gz"
    assert_digest(path, verified["events_sha256"])

    windows = market_windows(path, verified, frozen["start"], frozen["end_exclusive"])
    selected = {
        "rising": max((w for w in windows if w["weth_return"] >= 0.10), key=lambda w: w["weth_return"]),
        "sideways": min((w for w in windows if abs(w["weth_return"]) <= 0.05), key=lambda w: abs(w["weth_return"])),
    }
    write_rows(out / "selection.csv", [{**w, "selected_as": next((k for k, v in selected.items() if w == v), "")}
                                      for w in windows])
    rows, marks, results = [], [], {}
    for name, window in selected.items():
        print(f"{name}: {window['start']} to {window['end_exclusive']}, "
              f"WETH {window['weth_return']:+.2%}", flush=True)
        metrics, daily, headers, signals = compare_window(args.processed, verified, frozen, holdout, window, args.online)
        results[name] = {"window": window, "metrics": metrics, "signals": signals, "extra_headers": headers}
        for strategy, row in metrics.items():
            rows.append(dict(regime=name, strategy=strategy, **{
                key: row.get(key) for key in ("terminal", "pnl", "return", "resets", "fees_usdc_at_swaps",
                                             "gas", "swap_fees", "slippage", "inventory_pnl", "outside_fraction")
            }))
            print(f"{strategy}: {row['terminal']:,.2f} USDC, {row['resets']} resets", flush=True)
        marks.extend(dict(regime=name, **row) for row in daily)
    write_rows(out / "comparison.csv", rows)
    write_rows(out / "daily.csv", marks)
    store_json(out / "comparison.json", {
        "events_sha256": verified["events_sha256"], "calibration_sha256": holdout["calibration_sha256"],
        "selection": "30 UTC days preceding checkpoints inside calibration; highest WETH return >= 10%, "
                     "and closest to zero within ±5%",
        "benchmark": "Starts with 100% WETH valued at the common opening mark; no trades",
        "results": results,
    })


if __name__ == "__main__":
    main()
