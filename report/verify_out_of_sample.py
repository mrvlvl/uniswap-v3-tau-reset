"""Replay the paper's 90 portfolios offline with saved parameter selections.

Run from the repository root with PYTHONPATH=src:experiments after tau_reset.replay.
The numerical tolerance is half a USDC cent. No files are overwritten.
"""

from dataclasses import replace
import math

import numpy as np

from build_figures import GARCH, LINEAR, PASSIVE, STRATEGIES, daily_paths, rows
from calibrate_buffers_2026 import get_headers
from compare_adaptive_width_2026 import PROCESSED, SETTINGS
from compare_fixed_width_buffers_2026 import portfolio_for
from tau_reset.adaptive import BufferedWidthRule, WidthRule
from tau_reset.chain import WARMUP, read_json, utc
from tau_reset.replay import assert_digest
from tau_reset.simulate import Portfolio, SingleRangePortfolio, events, run
from tau_reset.strategy import Rule
from tau_reset.volatility import candle_closes, garch_forecast, log_returns, realized


def make_portfolio(name, *args):
    if name.startswith("linear_"):
        return SingleRangePortfolio(name, *args)
    if name.startswith("garch_"):
        return portfolio_for(name, *args)
    return Portfolio(name, *args)


def load_selection(folder, verified, headers):
    result = read_json(folder / "results.json")
    cache = read_json(folder / "execution_headers.json")
    for record in (result, cache):
        if record["events_sha256"] != verified["events_sha256"]:
            raise ValueError(f"{folder} was recorded against a different event stream")
    headers.rows.update(cache["headers"])
    for day, previous in result.get("boundaries", {}).items():
        if verified["limits"].setdefault(day, {"previous": previous})["previous"] != previous:
            raise ValueError(f"Conflicting block boundary for {day}")
    return {w["test_start"]: w["winners"] for w in result["windows"]}


def variants(linear, buffered, widths, forecast):
    for kind, selection in linear.items():
        yield "linear_" + kind, Rule(kind, selection["parameter"]), replace(SETTINGS, tau=selection["tau"])
    k = widths["garch_exit"]["parameter"]
    yield "garch_immediate", WidthRule("garch_exit", k, forecast), SETTINGS
    for kind, selection in buffered.items():
        rule = BufferedWidthRule(kind, selection["k"], forecast, buffer=selection["buffer"])
        yield "garch_" + kind, rule, SETTINGS
    yield "hold_weth", Rule("hold"), SETTINGS
    yield "v2", Rule("v2"), SETTINGS
    yield "passive_v3", Rule("passive"), SETTINGS


def check_window(row, portfolios, paths):
    start = row["test_start"]
    if {p.name for p in portfolios} != set(STRATEGIES) or len(portfolios) != 9:
        raise ValueError(f"Incomplete portfolio set for {start}")
    for p in portfolios:
        values = np.array([day[1] for day in p.days])
        if p.name == "hold_weth":
            # 'hold' keeps half the initial capital in USDC. Remove the cash leg.
            values = 2 * values - SETTINGS.capital
        label = f"{start} {p.name}"
        if len(values) != 30 or not np.isfinite(values).all():
            raise ValueError(f"Invalid daily path for {label}")
        np.testing.assert_allclose(values, paths[start, p.name], rtol=0, atol=0.005, err_msg=label)
        if not math.isclose(values[-1], float(row[p.name]), rel_tol=0, abs_tol=0.005):
            raise ValueError(f"Terminal capital differs for {label}")


def main():
    verified = read_json(PROCESSED / "verified.json")
    stream = PROCESSED / "events.jsonl.gz"
    assert_digest(stream, verified["events_sha256"])
    headers = get_headers(PROCESSED, online=False)
    selections = [load_selection(folder, verified, headers) for folder in (LINEAR, GARCH, PASSIVE)]
    paths = daily_paths()
    caps = rows(LINEAR / "capital_by_window.csv")
    if len(caps) != 10 or len({row["test_start"] for row in caps}) != 10:
        raise ValueError("Expected ten distinct test windows")
    begin, end = utc(WARMUP), utc(caps[-1]["end_exclusive"])
    closes = candle_closes(events(stream), begin, end, verified["initial"]["sqrt_price"])
    returns = log_returns(np.fromiter(closes, dtype=float), begin)
    rv = realized(returns)
    for row in caps:
        start, stop = row["test_start"], row["end_exclusive"]
        forecast, _ = garch_forecast(returns, rv, [utc(start)], utc(stop), require_full=True)
        choices = [selection[start] for selection in selections]
        strategies = list(variants(*choices, forecast))
        _, portfolios = run(PROCESSED, verified, strategies, start, stop, headers, portfolio_factory=make_portfolio)
        check_window(row, portfolios, paths)
        print(f"{start}: 9 portfolios, 30 daily values each verified", flush=True)


if __name__ == "__main__":
    main()
