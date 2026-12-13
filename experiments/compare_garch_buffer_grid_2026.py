"""Jointly calibrate the GARCH width and lower delays on all walk-forward windows."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
from datetime import datetime
from functools import partial
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from calibrate_buffers_2026 import METRICS, get_headers, write_rows
from compare_adaptive_width_2026 import (
    OUT as ADAPTIVE_REFERENCE, PROCESSED, SETTINGS, archive_headers, attribution, journal_rows,
    output_rows, summarize,
)
from compare_down_buffers_2026 import GRIDS, windows
from compare_exit_widths_2026 import K_GRID, OUT as WIDTH_REFERENCE
from compare_fixed_width_buffers_2026 import (
    CONTRASTS, GARCH_OUT as BUFFER_REFERENCE, MODELS, OUT as FIXED_BUFFER_REFERENCE, plot, portfolio_for,
)
from tau_reset.adaptive import BufferedWidthRule, WidthRule
from tau_reset.chain import UTC, WARMUP, read_json, store_json, utc
from tau_reset.replay import assert_digest
from tau_reset.simulate import DAY, events, implementation_hashes, run
from tau_reset.volatility import STEP, candle_closes, garch_forecast, log_returns, realized

OUT = Path("experiments/results/garch_buffer_joint_grid_2026")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_scores(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def csv_metrics(row):
    metrics = {key: float(row[key]) if row[key] else None for key in METRICS if key not in ("resets", "halted")}
    metrics["resets"] = int(row["resets"])
    metrics["halted"] = row["halted"] == "True"
    return metrics


def seed_grid(spans, references, prior_scores, prior_buffers):
    grids = {start: {} for _, start, _ in spans}
    selected = {row["test_start"]: row["winners"]["garch_exit"] for row in references}
    for row in prior_scores:
        start = row["test_start"]
        if start in grids and row["strategy"] == "garch_exit":
            k = float(row["parameter"])
            metrics = csv_metrics(row)
            if k == selected[start]["parameter"] and metrics["terminal"] != selected[start]["terminal"]:
                raise ValueError(f"Immediate calibration does not match the saved winner for {start}")
            for kind in GRIDS:
                grids[start][kind, k, 0] = dict(strategy=kind, k=k, buffer=0, source="immediate_calibration", **metrics)
    for row in prior_buffers:
        start = row["test_start"]
        if start not in grids:
            continue
        kind, k, value = row["strategy"], float(row["k"]), int(row["buffer"])
        metrics = csv_metrics(row)
        if k != selected[start]["parameter"]:
            raise ValueError(f"Buffer reference used a different k for {start}")
        if not value:
            if grids[start][kind, k, 0]["terminal"] != metrics["terminal"]:
                raise ValueError(f"Zero-buffer score differs from immediate calibration for {start}")
            continue
        grids[start][kind, k, value] = dict(strategy=kind, k=k, buffer=value, source="common_k_calibration", **metrics)
    for start, rows in grids.items():
        required = {(kind, k, 0) for kind in GRIDS for k in K_GRID}
        required.update((kind, selected[start]["parameter"], value) for kind, values in GRIDS.items() for value in values)
        if set(rows) != required:
            raise ValueError(f"Incomplete or unexpected reference calibration for {start}")
    return grids


def calibrate_k(processed, verified, span, k, forecast, cached_headers, online):
    train, start, _ = span
    headers = get_headers(processed, online)
    headers.rows.update(cached_headers)
    rules = [(kind, value, f"{kind}_{value}") for kind, values in GRIDS.items() for value in values if value]
    variants = [(name, BufferedWidthRule(kind, k, forecast, buffer=value), SETTINGS) for kind, value, name in rules]
    scores, _ = run(processed, verified, variants, train, start, headers, detailed=False, portfolio_factory=portfolio_for)
    rows = [dict(strategy=kind, k=k, buffer=value, source="joint_grid_replay",
                 **{key: scores[name][key] for key in METRICS}) for kind, value, name in rules]
    print(f"{start}: joint calibration for k={k:g} completed", flush=True)
    return dict(rows=rows, extra_headers=headers.used)


def fit_forecasts(processed, verified, spans, previous_diagnostics):
    begin, end = utc(WARMUP), utc(spans[-1][2])
    closes = np.fromiter(
        candle_closes(events(processed / "events.jsonl.gz"), begin, end, verified["initial"]["sqrt_price"]),
        dtype=float,
    )
    if len(closes) != (end - begin) // STEP:
        raise ValueError("5-minute closing prices do not cover the archive")
    returns = log_returns(closes, begin)
    rv = realized(returns)
    forecasts, diagnostics = {}, {}
    for span in spans:
        left, middle, right = map(utc, span)
        train, train_fits = garch_forecast(returns, rv, range(left, middle, DAY), middle)
        test, test_fits = garch_forecast(returns, rv, [middle], right, require_full=True)
        start = span[1]
        forecasts[start] = train, test
        diagnostics[start] = dict(calibration=train_fits, test=test_fits)
        if diagnostics[start] != previous_diagnostics[start]:
            raise ValueError(f"GARCH fits differ from the prior experiment for {start}")
    print("GARCH fits reproduced on all calibration and test windows", flush=True)
    return forecasts, diagnostics


def test_window(processed, verified, reference, grid, forecast, cached_headers, online):
    train, start, stop = (reference[key] for key in ("calibration_start", "test_start", "end_exclusive"))
    expected_grid = {(kind, k, value) for kind, values in GRIDS.items() for k in K_GRID for value in values}
    if set(grid) != expected_grid:
        raise ValueError(f"Joint grid is incomplete for {start}")
    winners = {kind: max((row for row in grid.values() if row["strategy"] == kind),
                         key=lambda r: (r["terminal"], -r["resets"], -r["k"], -r["buffer"]))
               for kind in GRIDS}
    control = reference["winners"]["garch_exit"]
    headers = get_headers(processed, online)
    headers.rows.update(cached_headers)
    variants = [("immediate", WidthRule("garch_exit", control["parameter"], forecast), SETTINGS)]
    variants.extend((kind, BufferedWidthRule(kind, row["k"], forecast, buffer=row["buffer"]), SETTINGS)
                    for kind, row in winners.items())
    journal = []
    metrics, portfolios = run(processed, verified, variants, start, stop, headers,
                              portfolio_factory=partial(portfolio_for, journal=journal))
    for value in metrics.values():
        value.pop("execution_blocks")
        if sum(value["move_counts"].values()) != value["resets"]:
            raise ArithmeticError(f"Move counts do not reconcile for {start}")
    if json.loads(json.dumps(metrics["immediate"])) != reference["metrics"]["garch_exit"]:
        raise ArithmeticError(f"Immediate GARCH does not match its saved result for {start}")
    daily = [dict(test_start=start, strategy=p.name, day=datetime.fromtimestamp(row[0], UTC).date().isoformat(),
                  capital=row[1], regime=row[3]) for p in portfolios for row in p.days]
    print(f"{start}: test finished", flush=True)
    return dict(calibration_start=train, test_start=start, end_exclusive=stop, terminal_price=reference["terminal_price"],
                winners=winners, metrics=metrics, journal=journal, daily=daily, extra_headers=headers.used)


def save_outputs(out, metadata, spans, grids, results, diagnostics, extra_headers):
    calibration = [
        dict(calibration_start=train, test_start=start, selected=(row == winner),
             **{key: row[key] for key in ("strategy", "k", "buffer", "source", *METRICS)})
        for (train, start, _), result in zip(spans, results, strict=True)
        for key in sorted(grids[start]) for row in (grids[start][key],)
        for winner in (result["winners"][row["strategy"]],)
    ]
    outputs = [{**w, "metrics": {name: w["metrics"][name] for name in MODELS}} for w in results]
    test_rows = list(output_rows(outputs))
    by_start = {w["test_start"]: w for w in results}
    for row in test_rows:
        kind = row["strategy"]
        rule = by_start[row["test_start"]]["metrics"][kind]["rule"]
        row["k"] = rule["parameter"]
        row["price_buffer_usdc"] = rule["buffer"] * SETTINGS.width if kind == "price_buffer" else 0
        row["timer_minutes"] = rule["buffer"] if kind == "down_timer" else 0
    deltas = list(attribution(results, CONTRASTS))
    write_rows(out / "calibration.csv", calibration)
    write_rows(out / "window_metrics.csv", test_rows)
    write_rows(out / "attribution.csv", deltas)
    write_rows(out / "moves.csv", list(journal_rows(results)))
    write_rows(out / "daily.csv", [{key: row[key] for key in ("test_start", "strategy", "day", "capital", "regime")}
                                  for w in results for row in w["daily"]])
    plot(out, spans, deltas)
    store_json(out / "garch_diagnostics.json", diagnostics)
    for w in results:
        extra_headers.update(w["extra_headers"])
    store_json(out / "execution_headers.json", {"events_sha256": metadata["events_sha256"], "headers": extra_headers})
    store_json(out / "results.json", {**metadata, "summary": summarize(deltas, CONTRASTS),
               "windows": [{key: w[key] for key in ("calibration_start", "test_start", "end_exclusive", "terminal_price",
                                                     "winners", "metrics")} for w in results]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    parser.add_argument("--width-reference", type=Path, default=WIDTH_REFERENCE)
    parser.add_argument("--buffer-reference", type=Path, default=BUFFER_REFERENCE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--online", action="store_true", help="Fetch missing archival block timestamps")
    parser.add_argument("--resume", action="store_true", help="Reuse matching calibration shards")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    verified = read_json(args.processed / "verified.json")
    assert_digest(args.processed / "events.jsonl.gz", verified["events_sha256"])
    width_path, buffer_path = [p / "results.json" for p in (args.width_reference, args.buffer_reference)]
    width, buffers = read_json(width_path), read_json(buffer_path)
    spans = windows()
    references = width["windows"]
    for reference in (width, buffers):
        reference_spans = [(w["calibration_start"], w["test_start"], w["end_exclusive"])
                           for w in reference["windows"]]
        if (reference_spans != spans or reference["events_sha256"] != verified["events_sha256"]
                or reference["settings"] != asdict(SETTINGS)):
            raise ValueError("Reference must use the same archive, execution settings and windows")
    if (buffers["reference_sha256"] != digest(width_path) or width["k_grid"] != list(K_GRID)
            or buffers["grids"] != {kind: list(values) for kind, values in GRIDS.items()}):
        raise ValueError("Reference grids are not compatible")
    headers = archive_headers(args.processed, verified, args.online)
    for day, previous in width["boundaries"].items():
        if day not in verified["limits"]:
            verified["limits"][day] = {"previous": previous}
        elif verified["limits"][day]["previous"] != previous:
            raise ValueError(f"Archive boundary disagrees with reference at {day}")
    for directory in (ADAPTIVE_REFERENCE, FIXED_BUFFER_REFERENCE, args.width_reference, args.buffer_reference, args.out):
        path = directory / "execution_headers.json"
        if path.exists():
            archived = read_json(path)
            if archived["events_sha256"] == verified["events_sha256"]:
                headers.rows.update(archived["headers"])
    width_scores = args.width_reference / "calibration.csv"
    buffer_scores = args.buffer_reference / "calibration.csv"
    prior_diagnostics = args.width_reference / "garch_diagnostics.json"
    grids = seed_grid(spans, references, read_scores(width_scores), read_scores(buffer_scores))
    forecasts, diagnostics = fit_forecasts(args.processed, verified, spans, read_json(prior_diagnostics))
    metadata = dict(events_sha256=verified["events_sha256"], raw_manifest_sha256=verified["raw_manifest_sha256"],
                    references={str(path): digest(path) for path in
                                (width_path, buffer_path, width_scores, buffer_scores, prior_diagnostics)},
                    settings=asdict(SETTINGS), k_grid=list(K_GRID), windows_selected=[list(span) for span in spans],
                    grids={kind: list(values) for kind, values in GRIDS.items()},
                    implementation=implementation_hashes(), script_sha256=digest(Path(__file__)),
                    versions={p: version(p) for p in ("fractal-defi", "numpy", "scipy", "matplotlib")},
                    retrospective=True)
    cache = args.processed / OUT.name
    cache.mkdir(exist_ok=True)
    work, used_headers = [], {}
    for span, reference in zip(spans, references, strict=True):
        start = span[1]
        for k in K_GRID:
            if k == reference["winners"]["garch_exit"]["parameter"]:
                continue
            path = cache / f"{start}_k{k:g}.json"
            saved = read_json(path) if args.resume and path.exists() else None
            if saved and saved["metadata"] == metadata:
                rows = saved["result"]["rows"]
                grids[start].update(((r["strategy"], r["k"], r["buffer"]), r) for r in rows)
                used_headers.update(saved["result"]["extra_headers"])
            else:
                work.append((span, k, path))
    print(f"Joint search needs {len(work)} calibration shards after reusing exact prior pairs", flush=True)
    errors = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(calibrate_k, args.processed, verified, span, k, forecasts[span[1]][0], headers.rows,
                            args.online): (span[1], k, path) for span, k, path in work}
        for job in as_completed(jobs):
            start, k, path = jobs[job]
            error = job.exception()
            if error is not None:
                errors.append(RuntimeError(f"{start} k={k:g}: {error}"))
                continue
            result = job.result()
            store_json(path, {"metadata": metadata, "result": result})
            grids[start].update(((r["strategy"], r["k"], r["buffer"]), r) for r in result["rows"])
            used_headers.update(result["extra_headers"])
        if errors:
            raise ExceptionGroup("Joint calibration incomplete", errors)
        known = {**headers.rows, **used_headers}
        tests = [pool.submit(test_window, args.processed, verified, ref, grids[span[1]], forecasts[span[1]][1],
                             known, args.online) for span, ref in zip(spans, references, strict=True)]
        results = [job.result() for job in tests]
    save_outputs(args.out, metadata, spans, grids, results, diagnostics, used_headers)


if __name__ == "__main__":
    main()
