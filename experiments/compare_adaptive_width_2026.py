"""Walk-forward test of volatility-based Tau-Reset on the verified Ethereum archive."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime
from functools import partial
from hashlib import sha256
from importlib.metadata import version
import math
from pathlib import Path
from statistics import median

import numpy as np

from calibrate_buffers_2026 import GRIDS as MULTI_TAU_GRIDS, METRICS, TAUS, choose, get_headers, write_rows
from compare_down_buffers_2026 import add_boundaries, previous_at_midnight, windows
from tau_reset.adaptive import AdaptivePortfolio, HOUR, WidthRule
from tau_reset.chain import UTC, WARMUP, read_json, store_json, utc
from tau_reset.replay import assert_digest, price
from tau_reset.simulate import DAY, GRIDS, Portfolio, events, implementation_hashes, run
from tau_reset.strategy import Rule, Settings
from tau_reset.volatility import STEP, candle_closes, garch_forecast, log_returns, realized


OUT = Path("experiments/results/adaptive_width_2026")
PROCESSED = Path("data/processed/ethereum")
PRIOR_RESULTS = Path("experiments/results/buffers_2026")
K_GRID = (0.5, 1, 1.5, 2, 3, 4)
SETTINGS = Settings()
ADAPTIVE = ("rv_hourly", "rv_six_hour", "garch_hourly")
MOVES = ("exit_up", "exit_down", "width_expand", "width_shrink")
CONTRASTS = (
    *((name, "baseline") for name in ADAPTIVE),
    ("garch_hourly", "rv_hourly"),
    *((name, f"{name}_exit_only") for name in ADAPTIVE),
    ("rv_hourly", "rv_six_hour"),
)


def baseline_grid():
    for tau in TAUS:
        settings = replace(SETTINGS, tau=tau)
        yield f"immediate_{tau}_0", Rule("immediate"), settings
        kinds = GRIDS if tau == SETTINGS.tau else MULTI_TAU_GRIDS
        for kind, values in kinds.items():
            for value in values:
                if value:
                    yield f"{kind}_{tau}_{value}", Rule(kind, value), settings


def archive_headers(processed, verified, online):
    headers = get_headers(processed, online)
    for path in (PRIOR_RESULTS / "calibration.json", PRIOR_RESULTS / "test.json",
                 PRIOR_RESULTS / "down_buffers/holdout.json", PRIOR_RESULTS / "down_buffers/walk_forward.json"):
        if path.exists():
            prior = read_json(path)
            if prior.get("events_sha256") == verified["events_sha256"]:
                headers.rows.update(prior.get("extra_headers", {}))
                for day, previous in prior.get("boundaries", {}).items():
                    if day not in verified["limits"]:
                        verified["limits"][day] = {"previous": previous}
    return headers


def score_row(name, rule, settings, metrics):
    return dict(candidate=name, strategy=rule.kind, tau=settings.tau, parameter=rule.parameter,
                **{metric: metrics[metric] for metric in METRICS})


def baseline_window(processed, verified, span, cached_headers, online):
    train_start, test_start, _ = span
    headers = get_headers(processed, online)
    headers.rows.update(cached_headers)
    variants = list(baseline_grid())
    results, _ = run(processed, verified, variants, train_start, test_start, headers, detailed=False)
    grid = [score_row(name, rule, settings, results[name]) for name, rule, settings in variants]
    winner = choose(grid)
    print(f"{test_start}: baseline {winner['candidate']}, {winner['terminal']:,.2f} USDC on calibration",
          flush=True)
    return dict(test_start=test_start, grid=grid, winner=winner, extra_headers=headers.used)


def calibrate_baseline(processed, verified, spans, headers, args):
    results = {}
    implementation = implementation_hashes()
    cache = processed / "adaptive_baseline_2026"
    cache.mkdir(exist_ok=True)
    signature = {"events_sha256": verified["events_sha256"], "implementation": implementation,
                 "settings": asdict(SETTINGS),
                 "candidates": [name for name, _, _ in baseline_grid()]}
    if args.stage == "baseline":
        for span in spans:
            path = cache / f"{span[1]}.json"
            if path.exists():
                saved = read_json(path)
                if saved["signature"] == signature and saved["span"] == list(span):
                    results[span[1]] = saved["result"]
    errors = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(baseline_window, processed, verified, span, headers.rows, args.online): span
                   for span in spans if span[1] not in results}
        for future in as_completed(futures):
            span = futures[future]
            error = future.exception()
            if error is not None:
                errors.append(RuntimeError(f"Baseline calibration {span[1]}: {error}"))
                continue
            result = future.result()
            results[span[1]] = result
            store_json(cache / f"{span[1]}.json", {"signature": signature, "span": span, "result": result})
    if errors:
        raise ExceptionGroup("Baseline calibration incomplete", errors)
    results = [results[span[1]] for span in spans]
    store_json(args.out / "baseline_calibration.json", {
        "events_sha256": verified["events_sha256"], "implementation": implementation,
        "settings": asdict(SETTINGS), "windows": results,
    })
    return results


def market_inputs(processed, verified, spans, headers):
    """Scan once for candle closes and bracketing timestamps around scheduled checks."""
    begin, end = utc(WARMUP), utc(spans[-1][2])
    target = utc(spans[0][0])
    checks = []
    initial = verified["initial"]
    previous = initial["block"], verified["limits"][WARMUP]["previous"]["timestamp"]
    last = verified["limits"][spans[-1][2]]["previous"]

    def scan():
        nonlocal target, previous
        for row in events(processed / "events.jsonl.gz"):
            block, _, timestamp = row[:3]
            if block != previous[0]:
                right = block, timestamp
                while target <= timestamp and target < end:
                    check = previous_at_midnight(target, previous, right, headers)
                    signal_block = check["block"] + 1
                    if signal_block == block:
                        signal_time = timestamp
                    elif timestamp - previous[1] == 12 * (block - previous[0]):
                        signal_time = check["timestamp"] + 12
                    else:
                        signal_time = headers.fetch(signal_block)["timestamp"]
                    if not check["timestamp"] < target <= signal_time:
                        raise ValueError(f"Incorrect block bracket for scheduled check {target}")
                    if signal_block <= last["block"]:
                        checks.append((signal_block, -1, signal_time, "check", target))
                    target += HOUR
                previous = right
            yield row
        if target <= last["timestamp"]:
            raise ValueError("Pool event stream did not bracket the last scheduled check")

    closes = np.fromiter(candle_closes(scan(), begin, end, initial["sqrt_price"]), dtype=float)
    if len(closes) != (end - begin) // STEP:
        raise ValueError("5-minute closing prices do not cover the archive")
    return begin, closes, checks


def make_rule(kind, k, forecast, exit_only=False):
    hours = 0 if exit_only else (6 if kind == "rv_six_hour" else 1)
    return WidthRule(kind, k, forecast, hours, hours == 1)


def portfolio_for(name, rule, settings, start, trace, detailed, journal=None):
    if isinstance(rule, WidthRule):
        return AdaptivePortfolio(name, rule, settings, start, trace, detailed, journal)
    if journal is not None and name == "baseline":
        return RecordedBaseline(name, rule, settings, start, trace, detailed, journal)
    return Portfolio(name, rule, settings, start, trace, detailed)


class RecordedBaseline(Portfolio):
    def __init__(self, name, rule, settings, start, trace, detailed, journal):
        super().__init__(name, rule, settings, start, trace, detailed)
        self.journal = journal
        self.order = None
        self.move_counts = {"baseline_up": 0, "baseline_down": 0}

    def snapshot(self, prefix):
        lower, upper = price(self.position.edges[-1]), price(self.position.edges[0])
        return {f"{prefix}_center": (self.center + 0.5) * self.settings.width,
                f"{prefix}_lower": lower, f"{prefix}_upper": upper,
                f"{prefix}_half_width": math.log(upper / lower) / 2,
                f"{prefix}_native_tick_lower": self.position.ticks[0],
                f"{prefix}_native_tick_upper": self.position.ticks[-1]}

    def on_price(self, market, block, log_index, timestamp, index):
        before = self.due
        super().on_price(market, block, log_index, timestamp, index)
        if before is None and self.due is not None:
            reason = "baseline_up" if self.side > 0 else "baseline_down"
            self.order = dict(reason=reason, signal_block=block, signal_time=timestamp,
                              signal_log_index=log_index, signal_price=market.p, **self.snapshot("old"))

    def execute(self, market, block, timestamp, gas_gwei, initial=False):
        if initial:
            self.order = dict(reason="initial", signal_block=block, signal_time=timestamp, signal_price=market.p)
        before = self.gas + self.swap_fees + self.slippage
        super().execute(market, block, timestamp, gas_gwei, initial)
        self.journal.append(dict(strategy=self.name, **self.order, execution_time=timestamp, execution_block=block,
                                 execution_price=market.p,
                                 costs_usdc=self.gas + self.swap_fees + self.slippage - before,
                                 status="budget_exhausted" if self.halted else "executed",
                                 **(self.snapshot("new") if not self.halted else {})))
        if not initial and not self.halted:
            self.move_counts[self.order["reason"]] += 1
        self.order = None

    def metrics(self, market, end, terminal_gas):
        if self.order is not None:
            self.journal.append(dict(strategy=self.name, **self.order, status="window_ended"))
        return {**super().metrics(market, end, terminal_gas), "move_counts": self.move_counts}


def adaptive_grid(processed, verified, span, headers, kinds, forecast, checks):
    train, start, _ = span
    variants = [(f"{kind}_{k}", make_rule(kind, k, forecast), SETTINGS) for kind in kinds for k in K_GRID]
    metrics, _ = run(processed, verified, variants, train, start, headers, detailed=False,
                     portfolio_factory=portfolio_for, checks=checks)
    return [dict(candidate=name, strategy=rule.kind, k=rule.parameter,
                 **{metric: metrics[name][metric] for metric in METRICS})
            for name, rule, _ in variants]


def calibrate_adaptive_window(processed, verified, span, cached_headers, online, returns, rv, checks):
    _, start, _ = span
    t0, t1, _ = map(utc, span)
    headers = get_headers(processed, online)
    headers.rows.update(cached_headers)
    checks = [row for row in checks if t0 <= row[-1] < t1]
    grid = adaptive_grid(processed, verified, span, headers, ADAPTIVE[:2], rv, checks)
    print(f"{start}: both simple forecast grids finished", flush=True)
    garch_train, train_fits = garch_forecast(returns, rv, range(t0, t1, DAY), t1)
    grid.extend(adaptive_grid(processed, verified, span, headers, ADAPTIVE[2:], garch_train, checks))
    print(f"{start}: GARCH grid finished", flush=True)
    return dict(test_start=start, grid=grid, diagnostics=train_fits, extra_headers=headers.used)


def adaptive_window(processed, verified, span, baseline, cached_headers, online, returns, rv, checks,
                    calibration=None):
    train, start, end = span
    t1, t2 = utc(start), utc(end)
    if calibration is None:
        calibration = calibrate_adaptive_window(processed, verified, span, cached_headers, online, returns, rv, checks)
    grid, train_fits = calibration["grid"], calibration["diagnostics"]
    headers = get_headers(processed, online)
    headers.rows.update(cached_headers)
    headers.rows.update(baseline["extra_headers"])
    headers.rows.update(calibration["extra_headers"])
    checks = [row for row in checks if t1 <= row[-1] < t2]
    garch_test, test_fits = garch_forecast(returns, rv, [t1], t2, require_full=True)
    winner = baseline["winner"]
    base = Rule(winner["strategy"], winner["parameter"])
    variants = [("baseline", base, replace(SETTINGS, tau=winner["tau"])),
                ("hold", Rule("hold"), SETTINGS), ("v2", Rule("v2"), SETTINGS),
                ("passive_v3", Rule("passive"), SETTINGS)]
    winners = {}
    for kind in ADAPTIVE:
        best = max((row for row in grid if row["strategy"] == kind),
                   key=lambda row: (row["terminal"], -row["resets"], -row["k"]))
        winners[kind] = best
        forecast = garch_test if kind == "garch_hourly" else rv
        variants.extend((name, make_rule(kind, best["k"], forecast, exit_only), SETTINGS)
                        for name, exit_only in ((kind, False), (f"{kind}_exit_only", True)))
    journal = []
    metrics, portfolios = run(processed, verified, variants, start, end, headers,
                              portfolio_factory=partial(portfolio_for, journal=journal), checks=checks)
    for name in ("baseline", *ADAPTIVE, *(f"{name}_exit_only" for name in ADAPTIVE)):
        if sum(metrics[name]["move_counts"].values()) != metrics[name]["resets"]:
            raise ArithmeticError(f"Move counts do not reconcile for {start} {name}")
    daily = [dict(test_start=start, strategy=p.name, day=datetime.fromtimestamp(row[0], UTC).date().isoformat(),
                  capital=row[1], regime=row[3]) for p in portfolios for row in p.days]
    common_price = metrics["hold"]["terminal"] - metrics["hold"]["usdc"]
    common_price /= metrics["hold"]["weth"]
    for key in metrics:
        metrics[key].pop("execution_blocks")
    print(f"{start}: test finished, hourly RV delta {metrics['rv_hourly']['terminal'] - metrics['baseline']['terminal']:+,.2f} USDC",
          flush=True)
    return dict(calibration_start=train, test_start=start, end_exclusive=end, terminal_price=common_price,
                grid=grid, winners=winners, baseline=winner, diagnostics={"calibration": train_fits, "test": test_fits},
                metrics=metrics, journal=journal, daily=daily,
                extra_headers={**calibration["extra_headers"], **headers.used})


def costs(row):
    return row["gas"] + row["swap_fees"] + row["slippage"]


def attribution(results, contrasts=CONTRASTS):
    for window in results:
        for model, reference in contrasts:
            a, b = (window["metrics"][key] for key in (model, reference))
            delta = a["terminal"] - b["terminal"]
            inventory = a["inventory_pnl"] - b["inventory_pnl"]
            fees = a["fees_usdc_at_swaps"] - b["fees_usdc_at_swaps"]
            cost = costs(a) - costs(b)
            if not math.isclose(delta, inventory + fees - cost, abs_tol=0.01):
                raise ArithmeticError(f"Pairwise attribution differs from terminal delta for {model}")
            yield dict(test_start=window["test_start"], strategy=model, reference=reference,
                       delta_usdc=delta, delta_pp=100 * delta / SETTINGS.capital,
                       delta_inventory_usdc=inventory, delta_lp_fees_usdc=fees, extra_cost_usdc=cost)


def summarize(deltas, contrasts=CONTRASTS):
    summary = {}
    for model, reference in contrasts:
        rows = [row for row in deltas if row["strategy"] == model and row["reference"] == reference]
        cents = [round(row["delta_usdc"] * 100) for row in rows]
        summary[f"{model}_vs_{reference}"] = dict(
            wins=sum(delta > 0 for delta in cents), ties=cents.count(0), losses=sum(delta < 0 for delta in cents),
            median_delta_pp=median(row["delta_pp"] for row in rows),
            median_delta_usdc=median(row["delta_usdc"] for row in rows),
            worst=min(rows, key=lambda row: row["delta_usdc"]),
            **{f"total_{key}": sum(row[key] for row in rows) for key in
               ("delta_usdc", "delta_inventory_usdc", "delta_lp_fees_usdc", "extra_cost_usdc")},
        )
    return summary


def output_rows(windows):
    for window in windows:
        for name, metrics in window["metrics"].items():
            counts = metrics.get("move_counts", {})
            yield dict(test_start=window["test_start"], end_exclusive=window["end_exclusive"], strategy=name,
                       rule=metrics["rule"]["kind"], parameter=metrics["rule"]["parameter"],
                       tau=metrics["settings"]["tau"] if name in ("baseline", "passive_v3") else None,
                       terminal_price=window["terminal_price"], **{key: metrics[key] for key in METRICS},
                       outside_seconds=metrics["outside_seconds"], total_cost_usdc=costs(metrics),
                       **{reason: counts.get(reason, 0) for reason in (*MOVES, "baseline_up", "baseline_down")})


def journal_rows(windows):
    rows = [dict(test_start=window["test_start"], **row) for window in windows for row in window["journal"]]
    fields = ("test_start", "strategy", "reason", "status", "signal_block", "signal_log_index", "signal_time",
              "signal_price", "forecast_close", "sigma_6h", "target_half_width", "execution_block",
              "execution_time", "execution_price", "costs_usdc",
              *(f"{prefix}_{name}" for prefix in ("old", "new") for name in
                ("center", "lower", "upper", "half_width", "native_tick_lower", "native_tick_upper")))
    for row in sorted(rows, key=lambda row: (row["test_start"], row["strategy"], row["signal_block"])):
        yield {key: (datetime.fromtimestamp(row[key], UTC).isoformat()
                     if key in ("signal_time", "execution_time", "forecast_close") and row.get(key) is not None
                     else row.get(key)) for key in fields}


def save_results(out, verified, spans, baselines, results, headers, begin, closes):
    rows = list(output_rows(results))
    deltas = list(attribution(results))
    write_rows(out / "window_metrics.csv", rows)
    write_rows(out / "attribution.csv", deltas)
    write_rows(out / "daily.csv", [row for result in results for row in result["daily"]])
    write_rows(out / "moves.csv", list(journal_rows(results)))
    write_rows(out / "calibration.csv", [
        dict(calibration_start=result["calibration_start"], test_start=result["test_start"], family=family,
             selected=row["candidate"] in winners, tau=row.get("tau"),
             parameter=row.get("parameter"), k=row.get("k"),
             **{key: row[key] for key in ("candidate", "strategy", *METRICS)})
        for result, baseline in zip(results, baselines, strict=True)
        for family, grid, winners in (
            ("baseline", baseline["grid"], {baseline["winner"]["candidate"]}),
            ("adaptive", result["grid"], {row["candidate"] for row in result["winners"].values()}))
        for row in grid
    ])
    example = plot(out, spans, results, deltas, begin, closes)
    store_json(out / "garch_diagnostics.json", {row["test_start"]: row["diagnostics"] for row in results})
    for baseline, result in zip(baselines, results, strict=True):
        headers.update(baseline["extra_headers"])
        headers.update(result["extra_headers"])
    store_json(out / "execution_headers.json", {"events_sha256": verified["events_sha256"], "headers": headers})
    store_json(out / "results.json", {
        "events_sha256": verified["events_sha256"], "raw_manifest_sha256": verified["raw_manifest_sha256"],
        "boundaries": {day: verified["limits"][day]["previous"] for span in spans for day in span},
        "settings": asdict(SETTINGS), "k_grid": K_GRID, "tau_grid": TAUS, "baseline_candidates": len(baselines[0]["grid"]),
        "implementation": implementation_hashes(), "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": {package: version(package) for package in ("fractal-defi", "numpy", "scipy", "matplotlib")},
        "example_window": example, "summary": summarize(deltas),
        "windows": [{key: result[key] for key in ("calibration_start", "test_start", "end_exclusive",
                                                  "baseline", "winners", "terminal_price", "metrics")}
                    for result in results],
    })


def plot(out, spans, results, deltas, candle_begin, closes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
    x = np.arange(len(spans))
    colors = ("#196c62", "#5784b4", "#945e26")
    labels = ("Простой, каждый час", "Простой, каждые 6 часов", "GARCH, каждый час")
    for index, name in enumerate(ADAPTIVE):
        values = [row["delta_pp"] for row in deltas if row["strategy"] == name and row["reference"] == "baseline"]
        axes[0].bar(x + (index - 1) * 0.24, values, width=0.23, color=colors[index], label=labels[index])
    garch = [row["delta_pp"] for row in deltas if row["strategy"] == "garch_hourly" and row["reference"] == "rv_hourly"]
    axes[1].bar(x, garch, width=0.65, color=["#196c62" if v >= 0 else "#a84d45" for v in garch])
    axes[0].set_ylabel("Относительно ориентира, п.п.")
    axes[1].set_ylabel("GARCH минус простой, п.п.")
    axes[0].legend(loc="best", ncols=3, fontsize=9)
    axes[1].set_xticks(x, [span[1][5:] for span in spans])
    axes[1].set_xlabel("Начало 30-дневного теста, 2026 г. (UTC)")
    for ax in axes:
        ax.axhline(0, color="#303030", linewidth=0.8)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.savefig(out / "return_differences.png", dpi=170)
    plt.close(fig)

    def example_score(window):
        counts = window["metrics"]["rv_hourly"]["move_counts"]
        return min(counts["exit_up"] + counts["exit_down"], counts["width_expand"] + counts["width_shrink"])

    example = max(results, key=example_score)
    start, stop = utc(example["test_start"]), utc(example["end_exclusive"])
    rows = [row for row in example["journal"] if row["strategy"] == "rv_hourly" and row["status"] == "executed"]
    block_times = [datetime.fromtimestamp(row["execution_time"], UTC) for row in rows]
    plotted_times = [*block_times, datetime.fromtimestamp(stop, UTC)]
    candle_times = [datetime.fromtimestamp(t, UTC) for t in range(start, stop + 1, STEP)]
    a = (start - candle_begin) // STEP - 1
    b = (stop - candle_begin) // STEP
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    ax.plot(candle_times, closes[a:b], color="#34373d", linewidth=0.85, label="Цена, 5-минутное закрытие")
    for boundary, label in (("lower", "Границы позиции"), ("upper", None)):
        values = [row[f"new_{boundary}"] for row in rows]
        ax.step(plotted_times, [*values, values[-1]], where="post", linewidth=1.0, color="#5784b4", label=label)
    for prefix, color, marker, label in (
            ("exit_", "#a84d45", "x", "Перенос при выходе"), ("width_", "#196c62", "o", "Изменение ширины")):
        points = [row for row in rows if row["reason"].startswith(prefix)]
        ax.scatter([datetime.fromtimestamp(row["execution_time"], UTC) for row in points],
                   [row["execution_price"] for row in points], color=color, marker=marker, s=22, label=label, zorder=4)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m", tz=UTC))
    ax.set_ylabel("USDC за WETH")
    ax.set_xlabel("Дата (UTC)")
    ax.set_title(f"Простой прогноз и часовые проверки, окно с {example['test_start']}")
    ax.legend(loc="best", ncols=2, fontsize=9)
    ax.grid(alpha=0.18)
    fig.savefig(out / "example_range.png", dpi=170)
    plt.close(fig)
    return example["test_start"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--stage", choices=("all", "baseline", "adaptive-grid", "adaptive"), default="all")
    parser.add_argument("--online", action="store_true", help="Retrieve missing archive block timestamps")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    verified = read_json(args.processed / "verified.json")
    assert_digest(args.processed / "events.jsonl.gz", verified["events_sha256"])
    spans = windows()
    headers = archive_headers(args.processed, verified, args.online)
    headers_file = args.out / "execution_headers.json"
    if headers_file.exists():
        archived = read_json(headers_file)
        if archived["events_sha256"] == verified["events_sha256"]:
            headers.rows.update(archived["headers"])
    add_boundaries(args.processed, verified, (day for span in spans for day in span), headers)
    if args.stage == "adaptive":
        saved = read_json(args.out / "baseline_calibration.json")
        if saved["events_sha256"] != verified["events_sha256"] or saved["settings"] != asdict(SETTINGS):
            raise ValueError("Saved baseline calibration uses different data or execution settings")
        baselines = saved["windows"]
        if [row["test_start"] for row in baselines] != [span[1] for span in spans]:
            raise ValueError("Saved baseline calibration uses different windows")
    elif args.stage != "adaptive-grid":
        baselines = calibrate_baseline(args.processed, verified, spans, headers, args)
    if args.stage == "baseline":
        return
    begin, closes, checks = market_inputs(args.processed, verified, spans, headers)
    print(f"Prepared {len(closes):,} candle closes and {len(checks):,} hourly checks", flush=True)
    returns = log_returns(closes, begin)
    rv = realized(returns)
    grid_cache = args.processed / "adaptive_grid_2026.json"
    if args.stage == "adaptive-grid":
        results = {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(calibrate_adaptive_window, args.processed, verified, span, headers.rows,
                                args.online, returns, rv, checks): span[1] for span in spans}
            for job in as_completed(jobs):
                results[jobs[job]] = job.result()
        store_json(grid_cache, {"events_sha256": verified["events_sha256"], "settings": asdict(SETTINGS),
                                "windows": results, "implementation": implementation_hashes(), "k_grid": K_GRID})
        store_json(headers_file, {"events_sha256": verified["events_sha256"], "headers": headers.used})
        return
    cached = {}
    if args.stage == "adaptive" and grid_cache.exists():
        saved = read_json(grid_cache)
        if (saved["events_sha256"] == verified["events_sha256"] and saved["settings"] == asdict(SETTINGS)
                and saved["k_grid"] == list(K_GRID) and saved["implementation"] == implementation_hashes()):
            cached = saved["windows"]
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(adaptive_window, args.processed, verified, span, baseline, headers.rows,
                            args.online, returns, rv, checks, cached.get(span[1])): span[1]
                for span, baseline in zip(spans, baselines, strict=True)}
        for job in as_completed(jobs):
            results[jobs[job]] = job.result()
    save_results(args.out, verified, spans, baselines, [results[span[1]] for span in spans],
                 headers.used, begin, closes)


if __name__ == "__main__":
    main()
