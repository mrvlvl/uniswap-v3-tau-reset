"""Causal 5-minute closes and 6-hour realized-volatility and GARCH forecasts."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

from .replay import price


STEP = 300
SAMPLES_PER_DAY = 288
HORIZON = 72
FIT_DAYS = 60
MIN_FIT_DAYS = 7
SCALE = 100.0  # Fit in percent-return units.


def candle_closes(rows, begin, end, initial_sqrt):
    """For close t use the last swap strictly before t, including across empty bins."""
    mark = price(initial_sqrt)
    close = begin + STEP
    for _, _, timestamp, event, *data in rows:
        while close <= min(timestamp, end):
            yield mark
            close += STEP
        if timestamp >= end:
            break
        if event == "swap":
            mark = price(data[0])
    while close <= end:
        yield mark
        close += STEP


@dataclass(frozen=True)
class Forecast:
    first_close: int
    values: np.ndarray

    def index(self, timestamp):
        return (timestamp - self.first_close) // STEP

    def at(self, timestamp):
        index = self.index(timestamp)
        if not 0 <= index < len(self.values) or not math.isfinite(self.values[index]):
            raise ValueError(f"No completed volatility estimate at {timestamp}")
        return self.first_close + index * STEP, float(self.values[index])


def log_returns(closes, begin):
    # A return requires two complete closes. The first ends at begin + 10 min.
    return Forecast(begin + 2 * STEP, np.diff(np.log(closes)))


def realized(returns):
    squares = returns.values**2
    cumulative = np.r_[0.0, np.cumsum(squares)]
    values = np.full(len(squares), np.nan)
    values[SAMPLES_PER_DAY - 1:] = 0.5 * np.sqrt(cumulative[SAMPLES_PER_DAY:] - cumulative[:-SAMPLES_PER_DAY])
    return Forecast(returns.first_close, values)


@dataclass(frozen=True)
class Garch:
    omega: float
    alpha: float
    beta: float

    def next_variances(self, squared_returns, first_variance):
        # The output element i predicts r[i+1] after observing r[i].
        return lfilter([1.0], [1.0, -self.beta], self.omega + self.alpha * squared_returns,
                       zi=[self.beta * first_variance])[0]

    def horizon(self, next_variance):
        persistence = self.alpha + self.beta
        mean = self.omega / (1 - persistence)
        weight = (1 - persistence**HORIZON) / (1 - persistence)
        total = weight * next_variance + (HORIZON - weight) * mean
        return np.sqrt(total) / SCALE


def fit(squares):
    scale = float(np.mean(squares))
    if not math.isfinite(scale) or scale <= 0:
        return None, None, {"status": "degenerate_sample", "attempts": []}
    normalized = squares / scale

    def objective(parameters):
        omega, alpha, beta = parameters
        model = Garch(omega, alpha, beta)
        previous = model.next_variances(normalized, 1.0)[:-1]
        variance = np.r_[1.0, previous]
        # Analytic derivatives from the same recurrence and fixed backcast.
        domega = lfilter([1.0], [1.0, -beta], np.ones_like(previous))
        dalpha = lfilter([1.0], [1.0, -beta], normalized[:-1])
        dbeta = lfilter([1.0], [1.0, -beta], variance[:-1])
        weight = (1 - normalized[1:] / previous) / previous
        gradient = np.array([(weight * derivative).sum() for derivative in (domega, dalpha, dbeta)])
        return np.mean(np.log(variance) + normalized / variance), gradient / len(variance)

    attempts, candidates = [], []
    for initial in ((0.02, 0.08, 0.9), (0.10, 0.2, 0.7)):
        result = minimize(objective, initial, jac=True, method="SLSQP",
                          bounds=((1e-8, 10.0), (0, 0.999), (0, 0.999)),
                          constraints=({"type": "ineq", "fun": lambda x: 0.999 - x[1] - x[2],
                                        "jac": lambda x: [0.0, -1.0, -1.0]},),
                          options={"ftol": 1e-10, "maxiter": 100})
        omega, alpha, beta = map(float, result.x)
        candidate = Garch(omega * scale, alpha, beta)
        success = (result.success and math.isfinite(result.fun) and omega > 0
                   and min(alpha, beta) >= 0 and alpha + beta <= 0.999 + 1e-10)
        attempts.append({"converged": bool(success), "code": int(result.status),
                         "message": str(result.message), "iterations": int(result.nit),
                         "objective": float(result.fun) if math.isfinite(result.fun) else None,
                         "omega_percent_squared": candidate.omega, "alpha": alpha, "beta": beta})
        if success:
            candidates.append((result.fun, candidate))
    if not candidates:
        return None, None, {"status": "optimizer_failed", "attempts": attempts}
    model = min(candidates, key=lambda row: row[0])[1]
    return model, float(model.next_variances(squares, scale)[-1]), {
        "status": "converged", "attempts": attempts}


def garch_forecast(returns, simple, fit_times, end_exclusive, *, require_full=False):
    """Refit at each specified close, then filter incoming returns until the next fit."""
    times = list(fit_times)
    first_index = returns.index(times[0])
    stop_index = returns.index(end_exclusive - 1) + 1
    values = np.full(stop_index - first_index, np.nan)
    squares = (SCALE * returns.values)**2
    diagnostics = []
    previous_model, last_next = None, None
    for timestamp, until in zip(times, [*times[1:], end_exclusive], strict=True):
        index = returns.index(timestamp)
        stop = returns.index(until - 1) + 1
        left = max(0, index + 1 - FIT_DAYS * SAMPLES_PER_DAY)
        history = squares[left:index + 1]
        if len(history) < (FIT_DAYS if require_full else MIN_FIT_DAYS) * SAMPLES_PER_DAY:
            model, current, diagnostic = None, None, {"status": "insufficient_history", "attempts": []}
        else:
            model, current, diagnostic = fit(history)
        fallback = None
        if model is None and previous_model is not None:
            model = previous_model
            current = model.omega + model.alpha * squares[index] + model.beta * last_next
            fallback = "previous_parameters"
        subset = slice(index - first_index, stop - first_index)
        if model is None:
            values[subset] = simple.values[index:stop]
            fallback = "realized_volatility"
        else:
            path = np.r_[current, model.next_variances(squares[index + 1:stop], current)]
            values[subset] = model.horizon(path)
            previous_model, last_next = model, path[-1]
        diagnostics.append({"fit_close": timestamp, "sample_first_close": returns.first_close + left * STEP,
                            "sample_last_close": returns.first_close + index * STEP, "observations": len(history),
                            "forecast_until_exclusive": until, "fallback": fallback,
                            "parameters": vars(model) if model else None, "next_variance_percent_squared": current,
                            **diagnostic})
    return Forecast(returns.first_close + first_index * STEP, values), diagnostics
