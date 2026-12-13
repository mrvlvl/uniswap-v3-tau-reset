"""Run the authors' frozen tau=5 notebook model on September 2024 and the 2026 holdout."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from author_fee_model import INITIAL_WEALTH, MISSING, PORTFOLIOS, VARIANCES, epochs, evaluate, fit_pool
from tau_reset.chain import SWAP, decode, read_json, signed, store_json, utc
from tau_reset.replay import assert_digest
from verify_paper_baseline import CSV_PRICE_RTOL, FEE, INPUT_FILES, SOURCE_COMMIT, TAU, september_swaps, sheet_columns

START, END = "2026-02-10", "2026-12-10"
NOTEBOOK = "p2_fnl_case3_t5.ipynb"
MODEL_NAMES = {
    "nn": ("p2_best_scaler_X_nn_c3t{}.pkl", "p2_best_model_NN_c3t{}.keras"),
    "catboost": ("p2_best_scaler_X_cb_c3t{}.pkl", "p2_best_model_CB_c3t{}.cbm"),
    "lstm": ("p2_scaler_X_LSTM_c3t{}.pkl", "p2_best_model_LSTM_c3t{}.keras"),
}
ENSEMBLE_NAME = "p2_optimal_weights_c3t{}.npy"
CACHE_FIT = "p2_fast_OOT_ARRAY_ELASTIC_100.xlsx"
EXPORT = "p2_OOT_ARRAY_ELASTIC_100_final_noRET_FEES_c3t5.xlsx"


def archive_swaps(raw, cache):
    archive_manifest = sha256((raw / "manifest.json").read_bytes()).hexdigest()
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if data["source"].item() == archive_manifest:
                return data["time"], data["prices"], data["volume"], int(data["raw_count"]), archive_manifest
    pages = []
    for part in read_json(raw / "manifest.json")["parts"]:
        path = raw / part["file"]
        assert_digest(path, part["sha256"])
        page = []
        for log in read_json(path)["logs"]:
            if log["topics"][0] != SWAP:
                continue
            a, b, *_ = decode(log["data"])
            page.append((int(log["blockTimestamp"], 16), signed(a) / 1e6, signed(b) / 1e18))
        pages.append(np.array(page, dtype=float).reshape(-1, 3))
    time, usdc, weth = np.concatenate(pages)[::-1].T
    time = time.astype("int64")
    start, end = utc(START), utc(END)
    raw_count = np.count_nonzero((start <= time) & (time < end))
    dust = (np.abs(usdc) == 2e-6) & (np.abs(weth) <= 2e-18)
    good = (usdc != 0) & (weth != 0) & ~dust
    time, prices, volume = time[good], abs(usdc[good] / weth[good]), abs(usdc[good])
    # Cell 7 works on descending rows and rejects whole timestamps.
    while True:
        bad = np.flatnonzero(abs(1 - prices[:-1] / prices[1:]) > 0.05)
        if len(bad):
            keep = ~np.isin(time, time[bad])
            time, prices, volume = time[keep], prices[keep], volume[keep]
        if len(bad) <= 10:
            break
    select = (start <= time) & (time < end)
    time, prices, volume = time[select][::-1], prices[select][::-1], volume[select][::-1]
    if not len(prices) or np.any(np.diff(time) < 0):
        raise ValueError("Invalid archive chronology after author cleaning")
    np.savez_compressed(cache, source=archive_manifest, time=time, prices=prices, volume=volume, raw_count=raw_count)
    return time, prices, volume, int(raw_count), archive_manifest


def read_cex(raw, asset, control):
    if control:
        frame = pd.read_csv(raw / f"{asset.lower()}_usdc_23_24_1m_F.csv")
        index = pd.DatetimeIndex(pd.to_datetime(frame.pop("time")))
    else:
        frames = [pd.read_csv(file, header=None, usecols=[0, 4, 5])
                  for file in sorted(raw.glob(f"{asset}USDC-1m-2026-*.zip"))]
        if not frames:
            raise ValueError(f"No {asset}/USDC files")
        frame = pd.concat(frames, ignore_index=True)
        index = pd.DatetimeIndex(pd.to_datetime(frame.pop(0), unit="us"))
        frame.columns = ["close", "volume"]
        expected = pd.date_range("2026-02-01", "2026-12-10", freq="min", inclusive="left")
        if not index.equals(expected):
            raise ValueError(f"{asset}/USDC does not cover every required Binance minute")
    frame.index = index
    frame["volume"] = frame["volume"].replace(0, 1e-8)
    return frame


def market_features(frame, moment):
    # Cell 12 uses end values from a window of 10080 preceding bars and the selected bar.
    close = frame["close"].iloc[moment - 10080:moment + 1]
    if len(close) != 10081:
        raise ValueError("CEX feature window is incomplete")
    result = [close.iloc[-1], frame["volume"].iloc[moment]]
    for t_min in (1, 60):
        k = close.ewm(span=12*t_min, adjust=False, min_periods=12*t_min).mean()
        d = close.ewm(span=26*t_min, adjust=False, min_periods=26*t_min).mean()
        macd = k - d
        signal = macd.ewm(span=9*t_min, adjust=False, min_periods=9*t_min).mean()
        result.extend((k.iloc[-1], d.iloc[-1], macd.iloc[-1], signal.iloc[-1], (macd-signal).iloc[-1]))
    long_std = np.std(close.to_numpy()[-60:])
    short_std = np.std(close.to_numpy()[-30:])
    return np.array([*result, long_std, short_std, short_std-long_std])


def model_features(raw, times, control):
    eth, btc = (read_cex(raw, asset, control) for asset in ("ETH", "BTC"))
    if not eth.index.equals(btc.index):
        raise ValueError("ETH and BTC minute timestamps differ")
    clock = eth.index.to_numpy(dtype="datetime64[s]").astype(np.int64)
    rows = []
    future = 0
    for target in times:
        right = min(np.searchsorted(clock, target), len(clock) - 1)
        left = max(0, right - 1)
        i = left if abs(clock[left] - target) <= abs(clock[right] - target) else right
        future += int(clock[i] > target)
        x, y = market_features(eth, i), market_features(btc, i)
        rows.append(np.r_[x, y, x/y])
    features = np.array(rows)
    if not np.all(np.isfinite(features)):
        raise ValueError("Author feature calculations generated non-finite values")
    return features, future


def model_files(tau):
    return (ENSEMBLE_NAME.format(tau), *(path.format(tau) for paths in MODEL_NAMES.values() for path in paths))


def allocations(folder, raw, times, control, *, tau=TAU):
    # CPU inference loads the exact serialized layers, scalers and ensemble weights.
    os.environ.setdefault("KERAS_BACKEND", "numpy")
    from catboost import CatBoostRegressor
    from keras.models import load_model
    import joblib

    features, future = model_features(raw, times, control)
    weights = []
    for name, (scaler_path, model_path) in MODEL_NAMES.items():
        scaled = joblib.load(folder / scaler_path.format(tau)).transform(features)
        if name == "catboost":
            model = CatBoostRegressor()
            model.load_model(folder / model_path.format(tau))
            prediction = model.predict(scaled, thread_count=1)
        else:
            model = load_model(folder / model_path.format(tau), compile=False)
            if name == "lstm":
                scaled = scaled[:, None, :]
            prediction = np.asarray(model(scaled, training=False))
        prediction[prediction == 0] = 1e-60
        weights.append(prediction / prediction.sum(axis=1, keepdims=True))
    cross = np.stack(weights, axis=-1)
    ensemble = np.sum(cross * np.load(folder / ENSEMBLE_NAME.format(tau)), axis=-1)
    uniform = np.tile(np.r_[1, np.full(tau, 2)] / (2 * tau + 1), (len(times), 1))
    return np.stack((uniform, *weights, ensemble)), future


def summarize(prices, volume, starts, principal, fees, gas, means, timestamps):
    portfolios = {}
    for i, name in enumerate(PORTFOLIOS):
        terminal = float(principal[-1, i])
        paid = float(fees[:, i].sum())
        depletion = np.flatnonzero(principal[:, i] <= 0)
        first = int(depletion[0]) if len(depletion) else None
        portfolios[name] = {
            "principal": terminal,
            "fees": paid,
            "gas": float(gas.sum()),
            "total": terminal + paid,
            "first_nonpositive_principal_utc": (
                pd.Timestamp(int(timestamps[first + 1]), unit="s", tz="UTC").isoformat()
                if first is not None else None
            ),
        }
    return {
        "retained_swaps": len(prices), "epochs": len(starts), "resets": len(starts) - 1,
        "price_start": float(prices[0]), "price_end": float(prices[-1]),
        "buy_hold_100_weth": float(INITIAL_WEALTH * prices[-1] / prices[0]),
        "buy_hold_50_50": float(INITIAL_WEALTH * (1 + prices[-1] / prices[0]) / 2),
        "nominal_pool_fees": float(FEE * volume[1:].sum()),
        "missing_fits": int(np.count_nonzero(means == MISSING)),
        "lrf_zero_fee": int(np.count_nonzero(means == -3)),
        "portfolios": portfolios,
    }


def control_run(folder, swaps, cex):
    assert_digest(swaps, INPUT_FILES["swaps"])
    assert_digest(folder / EXPORT, INPUT_FILES["export"])
    assert_digest(folder / CACHE_FIT, INPUT_FILES["fits"])
    swaps_df, _ = september_swaps(swaps)
    exported = sheet_columns(folder / EXPORT, "Sheet1",
                             ["Price", "W_LP flt", "W_LP NN", "W_LP CB", "W_LP LSTM", "W_LP Inter",
                              "flat", "NN", "CB", "LSTM", "Inter"])
    prices = exported[0]
    np.testing.assert_allclose(swaps_df.price.to_numpy(), prices, rtol=CSV_PRICE_RTOL)
    observed_fees, modeled_ref, means_ref, variances_ref = sheet_columns(folder / CACHE_FIT, "Sheet1", [0, 1, 2, 3])
    volume = swaps_df.amount0.abs().to_numpy()
    np.testing.assert_allclose(volume[1:] * FEE, observed_fees[1:], rtol=1e-9, atol=1e-10)
    valid_var = variances_ref[(means_ref != MISSING) & (variances_ref > 0)]
    index = np.rint((valid_var - VARIANCES[0]) / (VARIANCES[1] - VARIANCES[0])).astype(int)
    np.testing.assert_allclose(VARIANCES[index], valid_var, atol=1e-12)
    starts = epochs(prices)
    weights, future = allocations(folder, cex, swaps_df.index.to_numpy()[starts], True)
    p, f, gas = evaluate(prices, volume, starts, weights, means_ref[1:], variances_ref[1:])
    expected_p, expected_f = exported[1:6, 1:].T, exported[6:, 1:].T
    p_error = np.max(abs(p - expected_p), axis=0)
    fee_error = abs(f.sum(axis=0) - expected_f.sum(axis=0))

    mu, var, modeled = fit_pool(prices, volume)
    match = (mu == means_ref[1:]) & np.isclose(var, variances_ref[1:], atol=1e-12)
    p2, f2, gas2 = evaluate(prices, volume, starts, weights, mu, var)
    result = summarize(prices, volume, starts, p2, f2, gas2, mu, swaps_df.index.to_numpy())
    result["selection_future_minute_epochs"] = future
    result["validation"] = {
        "saved_profile_max_abs_principal_errors": dict(zip(PORTFOLIOS, p_error.tolist(), strict=True)),
        "saved_profile_abs_fee_sum_errors": dict(zip(PORTFOLIOS, fee_error.tolist(), strict=True)),
        "matching_profiles": int(np.count_nonzero(match)), "profile_count": len(match),
        "fit_max_modeled_fee_error": float(np.max(abs(modeled - modeled_ref[1:]))),
        "refit_abs_terminal_errors": dict(zip(PORTFOLIOS,
            abs(p2[-1]+f2.sum(axis=0)-p[-1]-f.sum(axis=0)).tolist(), strict=True)),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("authors_checkout", type=Path)
    parser.add_argument("author_swaps", type=Path)
    parser.add_argument("--cex", type=Path, default=Path("data/raw/author_port"))
    parser.add_argument("--archive", type=Path, default=Path("data/raw/ethereum"))
    parser.add_argument("--cache", type=Path, default=Path("data/processed/author_port"))
    parser.add_argument("--out", type=Path, default=Path("experiments/results/author_port"))
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    time, prices, volume, raw_count, source = archive_swaps(args.archive, args.cache / "swaps_2026.npz")
    print(f"2026 swap data: {len(prices):,}/{raw_count:,} retained", flush=True)
    if args.prepare_only:
        return
    folder = args.authors_checkout / "USDC_ETH_005/tau_5"
    args.out.mkdir(parents=True, exist_ok=True)
    clock = perf_counter()
    control = control_run(folder, args.author_swaps, args.cex)
    store_json(args.out / "september_2024.json", control)
    print("September validation:", control["validation"], f"{perf_counter() - clock:.1f}s", flush=True)
    errors = control["validation"]
    if errors["matching_profiles"] != errors["profile_count"]:
        raise ValueError("September Gaussian fit selections differ from the exported profiles")
    if max(errors["saved_profile_max_abs_principal_errors"].values()) > 100:
        raise ValueError("Original September model balances differ by more than 100 USDC")
    if max(errors["saved_profile_abs_fee_sum_errors"].values()) > 100:
        raise ValueError("Original September model fees differ by more than 100 USDC")
    if max(errors["refit_abs_terminal_errors"].values()) > 1:
        raise ValueError("September Gaussian refit differs by more than 1 USDC")
    starts = epochs(prices)
    weights, future = allocations(folder, args.cex, time[starts], False)
    print(f"2026 models evaluated at {len(starts):,} epochs", flush=True)
    mu, var, modeled = fit_pool(prices, volume)
    p, f, gas = evaluate(prices, volume, starts, weights, mu, var)
    result = summarize(prices, volume, starts, p, f, gas, mu, time)
    result.update({
        "start": START, "end_exclusive": END, "raw_swap_count": raw_count,
        "ethereum_manifest_sha256": source, "author_commit": SOURCE_COMMIT,
        "notebook_sha256": sha256((folder / NOTEBOOK).read_bytes()).hexdigest(),
        "model_sha256": {file: sha256((folder / file).read_bytes()).hexdigest() for file in model_files(TAU)},
        "cex_sha256": {file.name: sha256(file.read_bytes()).hexdigest()
                       for file in sorted(args.cex.glob("*USDC-1m-2026-*.zip"))},
        "runtime": {package: version(package) for package in
                    ("numpy", "pandas", "scipy", "scikit-learn", "keras", "jax", "catboost")},
        "variance_candidates": len(VARIANCES), "fitted_pool_fees": float(modeled.sum()), "selection_future_minute_epochs": future,
    })
    store_json(args.out / "2026.json", result)
    print(json.dumps(result["portfolios"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
