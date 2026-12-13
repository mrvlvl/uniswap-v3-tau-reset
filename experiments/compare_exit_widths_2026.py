"""Isolate the effect of range width with the same immediate exit rule."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime
from functools import partial
from hashlib import sha256
from importlib.metadata import version
import math
from pathlib import Path

import numpy as np

from calibrate_buffers_2026 import METRICS, get_headers, write_rows
from compare_adaptive_width_2026 import (
    OUT as REFERENCE, PROCESSED, SETTINGS, archive_headers, attribution, journal_rows,
    output_rows, portfolio_for, summarize,
)
from compare_down_buffers_2026 import windows
from tau_reset.adaptive import WidthRule
from tau_reset.chain import UTC, WARMUP, read_json, store_json, utc
from tau_reset.replay import assert_digest
from tau_reset.simulate import DAY, events, implementation_hashes, run
from tau_reset.strategy import Rule
from tau_reset.volatility import STEP, candle_closes, garch_forecast, log_returns, realized

OUT = Path("experiments/results/exit_widths_2026")
FIXED_MULTIPLIERS = (1.01, 1.02, 1.03, 1.05, 1.08, 1.12, 1.18, 1.25)
K_GRID = (0.5, 1, 1.5, 2, 3, 4, 6, 8)
MODELS = ("fixed", "rv_exit", "garch_exit")
CONTRASTS = (("rv_exit", "fixed"), ("garch_exit", "fixed"), ("garch_exit", "rv_exit"),
             *((name, "baseline") for name in MODELS))


def candidate_rules(rv, garch):
    for multiplier in FIXED_MULTIPLIERS:
        yield f"fixed_{multiplier}", WidthRule("fixed", math.log(multiplier))
    for name, forecast in (("rv_exit", rv), ("garch_exit", garch)):
        for k in K_GRID:
            yield f"{name}_{k}", WidthRule(name, k, forecast)


def evaluate_window(processed, verified, span, reference, cached_headers, online, returns, rv):
    train, start, end = span
    t0, t1, t2 = map(utc, span)
    headers = get_headers(processed, online)
    headers.rows.update(cached_headers)
    garch_train, train_fits = garch_forecast(returns, rv, range(t0, t1, DAY), t1)
    candidates = list(candidate_rules(rv, garch_train))
    scores, _ = run(processed, verified, [(name, rule, SETTINGS) for name, rule in candidates],
                    train, start, headers, detailed=False, portfolio_factory=portfolio_for)
    grid = [dict(candidate=name, strategy=rule.kind, parameter=rule.parameter,
                 **{metric: scores[name][metric] for metric in METRICS}) for name, rule in candidates]
    winners = {kind: max((row for row in grid if row["strategy"] == kind),
                         key=lambda r: (r["terminal"], -r["resets"], -r["parameter"])) for kind in MODELS}
    frozen, test_fits = garch_forecast(returns, rv, [t1], t2, require_full=True)
    reference_rule = reference["baseline"]
    variants = [(kind, WidthRule(kind, winners[kind]["parameter"], forecast), SETTINGS)
                for kind, forecast in zip(MODELS, (None, rv, frozen), strict=True)]
    variants.extend([
        ("baseline", Rule(reference_rule["strategy"], reference_rule["parameter"]),
         replace(SETTINGS, tau=reference_rule["tau"])),
        ("hold", Rule("hold"), SETTINGS),
        ("v2", Rule("v2"), SETTINGS),
        ("passive_v3", Rule("passive"), SETTINGS),
    ])
    journal = []
    results, portfolios = run(processed, verified, variants, start, end, headers,
                              portfolio_factory=partial(portfolio_for, journal=journal))
    for name, metrics in results.items():
        metrics.pop("execution_blocks")
        if name in (*MODELS, "baseline"):
            if sum(metrics["move_counts"].values()) != metrics["resets"]:
                raise ArithmeticError(f"Move counts do not reconcile for {start} {name}")
        if name in reference["metrics"] and not math.isclose(
                metrics["terminal"], reference["metrics"][name]["terminal"], abs_tol=0.005, rel_tol=0):
            raise ArithmeticError(f"Reference equity differs for {start} {name}")
    daily = [dict(test_start=start, strategy=p.name, day=datetime.fromtimestamp(row[0], UTC).date().isoformat(),
                  capital=row[1], regime=row[3]) for p in portfolios for row in p.days]
    print(f"{start}: GARCH minus fixed {results['garch_exit']['terminal'] - results['fixed']['terminal']:+,.2f} USDC; "
          f"GARCH k={winners['garch_exit']['parameter']:g}, RV k={winners['rv_exit']['parameter']:g}", flush=True)
    return dict(calibration_start=train, test_start=start, end_exclusive=end, terminal_price=reference["terminal_price"],
                winners=winners, baseline=reference_rule, grid=grid, metrics=results, journal=journal, daily=daily,
                diagnostics={"calibration": train_fits, "test": test_fits}, extra_headers=headers.used)


def plot(out, spans, deltas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6), layout="constrained")
    x = np.arange(len(spans))
    colors = ("#366593", "#1a7867", "#aa6e38")
    for ax, comparisons, labels in zip(axes, (CONTRASTS[:3], CONTRASTS[3:]), (
            ("Простой − фиксированная", "GARCH − фиксированная", "GARCH − простой"),
            ("Фиксированная", "Простой прогноз", "GARCH")), strict=True):
        for index, ((name, reference), label) in enumerate(zip(comparisons, labels, strict=True)):
            values = [row["delta_pp"] for row in deltas if row["strategy"] == name and row["reference"] == reference]
            ax.bar(x + (index - 1) * 0.24, values, width=0.23, color=colors[index], label=label)
        ax.axhline(0, color="#303030", linewidth=0.8)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.legend(loc="best", ncols=3, fontsize=9)
    axes[0].set_ylabel("Парные разницы, п.п.")
    axes[1].set_ylabel("К прежнему ориентиру, п.п.")
    axes[1].set_xticks(x, [span[1][5:] for span in spans])
    axes[1].set_xlabel("Начало 30-дневного теста, 2026 г. (UTC)")
    fig.savefig(out / "return_differences.png", dpi=170)
    plt.close(fig)


def save_outputs(out, metadata, spans, results):
    grid = [dict(calibration_start=w["calibration_start"], test_start=w["test_start"],
                 selected=row["candidate"] == w["winners"][row["strategy"]]["candidate"],
                 **{key: row[key] for key in ("candidate", "strategy", "parameter", *METRICS)})
            for w in results for row in w["grid"]]
    deltas = list(attribution(results, CONTRASTS))
    write_rows(out / "calibration.csv", grid)
    strategy_order = (*MODELS, "baseline", "hold", "v2", "passive_v3")
    ordered_metrics = [{**w, "metrics": {name: w["metrics"][name] for name in strategy_order}} for w in results]
    write_rows(out / "window_metrics.csv", list(output_rows(ordered_metrics)))
    write_rows(out / "attribution.csv", deltas)
    write_rows(out / "moves.csv", list(journal_rows(results)))
    write_rows(out / "daily.csv", [{key: row[key] for key in ("test_start", "strategy", "day", "capital", "regime")}
                                  for w in results for row in w["daily"]])
    plot(out, spans, deltas)
    store_json(out / "garch_diagnostics.json", {w["test_start"]: w["diagnostics"] for w in results})
    store_json(out / "execution_headers.json", {"events_sha256": metadata["events_sha256"],
               "headers": {key: header for w in results for key, header in w["extra_headers"].items()}})
    store_json(out / "results.json", {**metadata, "summary": summarize(deltas, CONTRASTS),
               "windows": [{key: w[key] for key in ("calibration_start", "test_start", "end_exclusive",
                           "terminal_price", "winners", "baseline", "metrics")} for w in results]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--online", action="store_true", help="Fetch missing archival block timestamps")
    parser.add_argument("--resume", action="store_true", help="Reuse matching per-window checkpoints")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    verified = read_json(args.processed / "verified.json")
    event_path = args.processed / "events.jsonl.gz"
    assert_digest(event_path, verified["events_sha256"])
    reference_path = args.reference / "results.json"
    reference = read_json(reference_path)
    spans = windows()
    expected_spans = [(w["calibration_start"], w["test_start"], w["end_exclusive"]) for w in reference["windows"]]
    if (reference["events_sha256"] != verified["events_sha256"] or reference["settings"] != asdict(SETTINGS)
            or expected_spans != spans):
        raise ValueError("Reference must use the same archive, execution settings and windows")
    headers = archive_headers(args.processed, verified, args.online)
    for day, previous in reference["boundaries"].items():
        if day not in verified["limits"]:
            verified["limits"][day] = {"previous": previous}
        elif verified["limits"][day]["previous"] != previous:
            raise ValueError(f"Archive boundary disagrees with reference at {day}")
    for directory in (args.reference, args.out):
        path = directory / "execution_headers.json"
        if path.exists():
            data = read_json(path)
            if data["events_sha256"] == verified["events_sha256"]:
                headers.rows.update(data["headers"])
    begin, end = utc(WARMUP), utc(spans[-1][2])
    closes = np.fromiter(candle_closes(events(event_path), begin, end, verified["initial"]["sqrt_price"]),
                         dtype=float)
    if len(closes) != (end - begin) // STEP:
        raise ValueError("5-minute closing prices do not cover the archive")
    returns = log_returns(closes, begin)
    rv = realized(returns)
    metadata = dict(events_sha256=verified["events_sha256"], raw_manifest_sha256=verified["raw_manifest_sha256"],
                    reference_sha256=sha256(reference_path.read_bytes()).hexdigest(),
                    boundaries=reference["boundaries"], settings=asdict(SETTINGS), k_grid=list(K_GRID),
                    fixed_upper_multipliers=list(FIXED_MULTIPLIERS), implementation=implementation_hashes(),
                    scripts={name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                             for name in ("compare_exit_widths_2026.py", "compare_adaptive_width_2026.py")},
                    versions={p: version(p) for p in ("fractal-defi", "numpy", "scipy", "matplotlib")},
                    retrospective=True)
    cache = args.processed / "exit_widths_2026"
    cache.mkdir(exist_ok=True)
    results, missing = {}, []
    for span, comparator in zip(spans, reference["windows"], strict=True):
        path = cache / f"{span[1]}.json"
        saved = read_json(path) if args.resume and path.exists() else None
        if saved and saved["metadata"] == metadata:
            results[span[1]] = saved["result"]
        else:
            missing.append((span, comparator))
    errors = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(evaluate_window, args.processed, verified, span, comparator, headers.rows,
                               args.online, returns, rv): span[1] for span, comparator in missing}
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
