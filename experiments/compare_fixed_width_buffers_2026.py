"""Compare lower price and time buffers with a common rule for LP width."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from functools import partial
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np

from calibrate_buffers_2026 import METRICS, get_headers, write_rows
from compare_adaptive_width_2026 import (
    OUT as ADAPTIVE_REFERENCE, PROCESSED, SETTINGS, archive_headers, attribution, journal_rows, output_rows, summarize,
)
from compare_down_buffers_2026 import GRIDS, windows
from compare_exit_widths_2026 import OUT as WIDTH_REFERENCE
from tau_reset.adaptive import AdaptivePortfolio, BufferedWidthPortfolio, BufferedWidthRule, WidthRule
from tau_reset.chain import UTC, WARMUP, read_json, store_json, utc
from tau_reset.replay import assert_digest
from tau_reset.simulate import DAY, events, implementation_hashes, run
from tau_reset.volatility import STEP, candle_closes, garch_forecast, log_returns, realized

OUT = Path("experiments/results/fixed_width_buffers_2026")
GARCH_OUT = Path("experiments/results/garch_width_buffers_2026")
MODELS = ("immediate", "price_buffer", "down_timer")
CONTRASTS = (("price_buffer", "immediate"), ("down_timer", "immediate"), ("down_timer", "price_buffer"))


def portfolio_for(name, rule, settings, start, trace, detailed, journal=None):
    portfolio = BufferedWidthPortfolio if isinstance(rule, BufferedWidthRule) else AdaptivePortfolio
    return portfolio(name, rule, settings, start, trace, detailed, journal)


def evaluate_window(processed, verified, width_result, cached_headers, online, forecasts=None):
    train, start, stop = (width_result[key] for key in ("calibration_start", "test_start", "end_exclusive"))
    model, width_key = ("fixed", "half_width") if forecasts is None else ("garch_exit", "k")
    selected_width = width_result["winners"][model]
    parameter = selected_width["parameter"]
    train_forecast = test_forecast = None
    diagnostics = {}
    if forecasts is not None:
        returns, rv = forecasts
        t0, t1, t2 = map(utc, (train, start, stop))
        train_forecast, diagnostics["calibration"] = garch_forecast(returns, rv, range(t0, t1, DAY), t1)
        test_forecast, diagnostics["test"] = garch_forecast(returns, rv, [t1], t2, require_full=True)
    headers = get_headers(processed, online)
    headers.rows.update(cached_headers)
    grid = [(kind, value, f"{kind}_{value}" if value else "immediate")
            for kind, values in GRIDS.items() for value in values]
    variants = [("immediate", WidthRule(model, parameter, train_forecast), SETTINGS)]
    variants.extend((name, BufferedWidthRule(kind, parameter, train_forecast, buffer=value), SETTINGS)
                    for kind, value, name in grid if value)
    scores, _ = run(processed, verified, variants, train, start, headers, detailed=False,
                    portfolio_factory=portfolio_for)
    if not math.isclose(scores["immediate"]["terminal"], selected_width["terminal"], abs_tol=0.005, rel_tol=0):
        raise ArithmeticError(f"Immediate calibration differs from the width reference in {start}")
    calibration = [dict(strategy=kind, buffer=value, **{width_key: parameter},
                        **{key: scores[name][key] for key in METRICS})
                   for kind, value, name in grid]
    winners = {kind: max((row for row in calibration if row["strategy"] == kind),
                         key=lambda r: (r["terminal"], -r["resets"], -r["buffer"])) for kind in GRIDS}
    variants = [("immediate", WidthRule(model, parameter, test_forecast), SETTINGS)]
    variants.extend((kind, BufferedWidthRule(kind, parameter, test_forecast, buffer=row["buffer"]), SETTINGS)
                    for kind, row in winners.items())
    journal = []
    metrics, portfolios = run(processed, verified, variants, start, stop, headers,
                              portfolio_factory=partial(portfolio_for, journal=journal))
    for value in metrics.values():
        value.pop("execution_blocks")
        if sum(value["move_counts"].values()) != value["resets"]:
            raise ArithmeticError(f"Move counts do not reconcile in {start}")
    # The archived histogram has JSON string keys for the liquidity-share cutoffs.
    actual = json.loads(json.dumps(metrics["immediate"]))
    expected = width_result["metrics"][model]
    if actual != expected:
        differing = ", ".join(sorted(key for key in actual.keys() | expected.keys()
                                     if actual.get(key) != expected.get(key)))
        raise ArithmeticError(f"Immediate test differs from the width reference in {start}: {differing}")
    daily = [dict(test_start=start, strategy=p.name, day=datetime.fromtimestamp(row[0], UTC).date().isoformat(),
                  capital=row[1], regime=row[3]) for p in portfolios for row in p.days]
    print(f"{start}: lower price buffer={winners['price_buffer']['buffer'] * SETTINGS.width} USDC, "
          f"lower timer={winners['down_timer']['buffer']} min; differences vs immediate: "
          f"{metrics['price_buffer']['terminal'] - metrics['immediate']['terminal']:+,.2f}, "
          f"{metrics['down_timer']['terminal'] - metrics['immediate']['terminal']:+,.2f} USDC", flush=True)
    return dict(calibration_start=train, test_start=start, end_exclusive=stop,
                terminal_price=width_result["terminal_price"], **{width_key: parameter},
                metrics=metrics, winners=winners, calibration=calibration,
                journal=journal, daily=daily, extra_headers=headers.used, diagnostics=diagnostics)


def plot(out, spans, deltas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    positions = range(len(spans))
    for (model, label, color), offset in zip(
            (("price_buffer", "Ценовой буфер", "#3973a8"), ("down_timer", "Таймер", "#218272")),
            (-0.19, 0.19), strict=True):
        values = [r["delta_pp"] for r in deltas if r["strategy"] == model and r["reference"] == "immediate"]
        centers = [x + offset for x in positions]
        ax.bar(centers, values, width=0.35, label=label, color=color)
        zeros = [x for x, value in zip(centers, values, strict=True) if value == 0]
        ax.scatter(zeros, [0] * len(zeros), color=color, s=22, zorder=3)
    ax.axhline(0, color="#303030", linewidth=0.8)
    ax.set_xticks(positions, [span[1][5:] for span in spans])
    ax.set_xlabel("Начало 30-дневного теста, 2026 г. (UTC)")
    ax.set_ylabel("Разница с немедленным переносом, п.п.")
    if any(row["delta_pp"] for row in deltas):
        ax.use_sticky_edges = False
        ax.margins(y=0.07)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.savefig(out / "return_differences.png", dpi=170)
    plt.close(fig)


def save_outputs(out, metadata, spans, results):
    adaptive = "k" in results[0]
    width_key = "k" if adaptive else "half_width"
    grid = [dict(calibration_start=w["calibration_start"], test_start=w["test_start"],
                 selected=row["buffer"] == w["winners"][row["strategy"]]["buffer"],
                 **{key: row[key] for key in ("strategy", "buffer", width_key, *METRICS)})
            for w in results for row in w["calibration"]]
    normalized = [{**w, "metrics": {name: w["metrics"][name] for name in MODELS}} for w in results]
    metrics = list(output_rows(normalized))
    by_window = {w["test_start"]: w for w in results}
    for row in metrics:
        stats = by_window[row["test_start"]]["metrics"][row["strategy"]]
        if adaptive:
            row["k"] = stats["rule"]["parameter"]
        else:
            row["width_upper_multiplier"] = math.exp(stats["rule"]["parameter"])
        row["price_buffer_usdc"] = stats["rule"].get("buffer", 0) * SETTINGS.width if row["strategy"] == "price_buffer" else 0
        row["timer_minutes"] = stats["rule"].get("buffer", 0) if row["strategy"] == "down_timer" else 0
    write_rows(out / "calibration.csv", grid)
    write_rows(out / "window_metrics.csv", metrics)
    deltas = list(attribution(results, CONTRASTS))
    write_rows(out / "attribution.csv", deltas)
    write_rows(out / "moves.csv", list(journal_rows(results)))
    write_rows(out / "daily.csv", [{key: row[key] for key in ("test_start", "strategy", "day", "capital", "regime")}
                                  for w in results for row in w["daily"]])
    plot(out, spans, deltas)
    if adaptive:
        store_json(out / "garch_diagnostics.json", {w["test_start"]: w["diagnostics"] for w in results})
    store_json(out / "execution_headers.json", {"events_sha256": metadata["events_sha256"],
               "headers": {key: value for w in results for key, value in w["extra_headers"].items()}})
    store_json(out / "results.json", {**metadata, "summary": summarize(deltas, CONTRASTS),
               "windows": [{key: w[key] for key in ("calibration_start", "test_start", "end_exclusive", "terminal_price",
                                                     width_key, "winners", "metrics")} for w in results]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    parser.add_argument("--reference", type=Path, default=WIDTH_REFERENCE)
    parser.add_argument("--width", choices=("fixed", "garch"), default="fixed")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--online", action="store_true", help="Fetch missing archival block timestamps")
    parser.add_argument("--resume", action="store_true", help="Reuse matching per-window checkpoints")
    args = parser.parse_args()
    adaptive = args.width == "garch"
    default_out = GARCH_OUT if adaptive else OUT
    args.out = args.out or default_out
    args.out.mkdir(parents=True, exist_ok=True)
    verified = read_json(args.processed / "verified.json")
    event_path = args.processed / "events.jsonl.gz"
    assert_digest(event_path, verified["events_sha256"])
    reference_path = args.reference / "results.json"
    reference = read_json(reference_path)
    spans = windows()
    expected = [(w["calibration_start"], w["test_start"], w["end_exclusive"]) for w in reference["windows"]]
    if (reference["events_sha256"] != verified["events_sha256"]
            or reference["settings"] != asdict(SETTINGS) or expected != spans):
        raise ValueError("Reference must use the same archive, execution settings and windows")
    headers = archive_headers(args.processed, verified, args.online)
    for day, previous in reference["boundaries"].items():
        if day not in verified["limits"]:
            verified["limits"][day] = {"previous": previous}
        elif verified["limits"][day]["previous"] != previous:
            raise ValueError(f"Archive boundary disagrees with reference at {day}")
    for directory in (ADAPTIVE_REFERENCE, OUT, args.reference, args.out):
        path = directory / "execution_headers.json"
        if path.exists():
            data = read_json(path)
            if data["events_sha256"] == verified["events_sha256"]:
                headers.rows.update(data["headers"])
    metadata = dict(events_sha256=verified["events_sha256"], raw_manifest_sha256=verified["raw_manifest_sha256"],
                    reference_sha256=sha256(reference_path.read_bytes()).hexdigest(),
                    boundaries=reference["boundaries"], settings=asdict(SETTINGS), grids={k: list(v) for k, v in GRIDS.items()},
                    implementation=implementation_hashes(), script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    versions={p: version(p) for p in ("fractal-defi", "matplotlib")}, retrospective=True)
    if adaptive:
        metadata["width_model"] = "garch_exit"
        metadata["versions"].update({p: version(p) for p in ("numpy", "scipy")})
    cache = args.processed / default_out.name
    cache.mkdir(exist_ok=True)
    results, missing = {}, []
    for span, comparator in zip(spans, reference["windows"], strict=True):
        path = cache / f"{span[1]}.json"
        saved = read_json(path) if args.resume and path.exists() else None
        if saved and saved["metadata"] == metadata:
            results[span[1]] = saved["result"]
        else:
            missing.append((span, comparator))
    forecasts = None
    if adaptive and missing:
        begin, end = utc(WARMUP), utc(spans[-1][2])
        closes = np.fromiter(candle_closes(events(event_path), begin, end, verified["initial"]["sqrt_price"]),
                             dtype=float)
        if len(closes) != (end - begin) // STEP:
            raise ValueError("5-minute closing prices do not cover the archive")
        returns = log_returns(closes, begin)
        forecasts = returns, realized(returns)
    errors = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(evaluate_window, args.processed, verified, comparator, headers.rows,
                               args.online, forecasts): span[1] for span, comparator in missing}
        for job in as_completed(pending):
            start = pending[job]
            error = job.exception()
            if error is not None:
                errors.append(RuntimeError(f"{start}: {error}"))
                continue
            results[start] = job.result()
            store_json(cache / f"{start}.json", {"metadata": metadata, "result": results[start]})
    if errors:
        raise ExceptionGroup("Comparison incomplete", errors)
    save_outputs(args.out, metadata, spans, [results[span[1]] for span in spans])


if __name__ == "__main__":
    main()
