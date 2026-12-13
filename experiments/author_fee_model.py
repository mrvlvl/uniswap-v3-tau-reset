"""CPU evaluation of the pairwise Gaussian fit and portfolio cells of Urusov et al."""

import numpy as np
from scipy.stats import norm

from verify_paper_baseline import FEE, INITIAL_WEALTH, POOL_TVL, TAU, WIDTH, amounts_per_liquidity, bucket, epoch_starts

GAUSSIAN_RADIUS = 200
MEANS = np.arange(-3, 3.01, 0.5)
# The exported September fits use 1500 candidates (cell 16 retains it in a comment).
VARIANCES = np.linspace(0.01, 10, 1500)
MISSING = 1000
EPSILON = 1e-60
BUCKETS = 650
PORTFOLIOS = ("uniform", "nn", "catboost", "lstm", "ensemble")


def profiles():
    space = np.linspace(-3, 3, 2 * GAUSSIAN_RADIUS + 1)
    density = norm.pdf(space[None, None, :], MEANS[:, None, None], np.sqrt(VARIANCES)[None, :, None])
    weights = density / density.sum(axis=-1, keepdims=True)
    return np.maximum(weights.transpose(0, 2, 1), EPSILON)


def fitted_centers(p0, p1):
    center = (p0 + p1) / 2
    # Cell 36 shifts the requested center up in whole $10 steps so the full profile fits.
    minimum = WIDTH * (GAUSSIAN_RADIUS + 1)
    center = center + WIDTH * np.ceil(np.maximum(0, minimum - center) / WIDTH)
    return bucket(center)


def fee_coefficients(p0, p1, bins):
    low = WIDTH * bins
    high = low + WIDTH
    x0, y0 = amounts_per_liquidity(p0, low, high)
    x1, y1 = amounts_per_liquidity(p1, low, high)
    unit = p0 * x0 + y0
    return FEE * (p1 * np.maximum(x1 - x0, 0) + np.maximum(y1 - y0, 0)) / unit


def nearest_one_bucket(ordered, tie_order, target, amounts, offsets):
    """Same nearest-absolute-fee rule as argmin, using monotone search."""
    left = np.zeros(len(target), dtype=int)
    right = np.full(len(target), len(VARIANCES), dtype=int)
    last = len(VARIANCES) - 1
    for _ in range(len(VARIANCES).bit_length()):
        mid = (left + right) // 2
        value = amounts * ordered[offsets, np.minimum(mid, last)]
        higher = value >= target
        left = np.where((left < right) & ~higher, mid + 1, left)
        right = np.where((left < right) & higher, mid, right)
    hi = np.minimum(left, last)
    lo = np.maximum(0, left - 1)
    low = amounts * ordered[offsets, lo]
    high = amounts * ordered[offsets, hi]
    jl, jh = tie_order[offsets, lo], tie_order[offsets, hi]
    dl, dh = abs(low - target), abs(high - target)
    choose_low = (dl < dh) | ((dl == dh) & (jl < jh))
    return np.where(choose_low, jl, jh), np.where(choose_low, low, high)


def fit_pool(prices, volume):
    """Same candidate grid, nearest variance, first accepted mean and 10% test tolerance."""
    p0, p1 = prices[:-1], prices[1:]
    fact = volume[1:] * FEE
    indices = bucket(prices)
    lower = np.minimum(indices[:-1], indices[1:])
    widths = np.abs(np.diff(indices)) + 1
    centers = fitted_centers(p0, p1)
    if np.any(centers < GAUSSIAN_RADIUS) or np.any(centers >= BUCKETS - GAUSSIAN_RADIUS):
        raise ValueError("Author Gaussian profile falls outside the published grid")
    profile_grid = profiles()
    # Last row represents the original epsilon outside the truncated Gaussian.
    profile_grid = np.concatenate((profile_grid, np.full((len(MEANS), 1, len(VARIANCES)), EPSILON)), axis=1)
    order = np.argsort(profile_grid, axis=2, kind="stable")
    ordered = np.take_along_axis(profile_grid, order, axis=2)
    group_start = np.maximum.accumulate(np.where(
        np.diff(ordered, axis=2, prepend=-1) != 0, np.arange(len(VARIANCES)), 0
    ), axis=2)
    tie_order = np.take_along_axis(order, group_start, axis=2)
    means = np.full(len(fact), MISSING, dtype=float)
    variances = np.zeros(len(fact))
    modeled = np.zeros(len(fact))

    for width in np.unique(widths):
        rows = np.flatnonzero((widths == width) & (fact > 0) & (p0 != p1))
        chunk_size = 50_000 if width == 1 else max(70, 1_500_000 // (width * len(VARIANCES)))
        for start in range(0, len(rows), chunk_size):
            ids = rows[start:start + chunk_size]
            bins = lower[ids, None] + np.arange(width)
            offsets = bins - centers[ids, None] + GAUSSIAN_RADIUS
            offsets = np.where((0 <= offsets) & (offsets <= 2 * GAUSSIAN_RADIUS), offsets, 2 * GAUSSIAN_RADIUS + 1)
            coeff = fee_coefficients(p0[ids, None], p1[ids, None], bins) * POOL_TVL
            remaining = np.arange(len(ids))
            for mean_idx, mean in enumerate(MEANS):
                if not len(remaining):
                    break
                query = fact[ids[remaining]]
                offset = offsets[remaining]
                values = coeff[remaining]
                candidate = profile_grid[mean_idx]
                if width == 1:
                    var_idx, best = nearest_one_bucket(ordered[mean_idx], tie_order[mean_idx], query, values[:, 0], offset[:, 0])
                else:
                    matrix = np.einsum("nk,nkv->nv", values, candidate[offset])
                    var_idx = np.abs(matrix - query[:, None]).argmin(axis=1)
                    best = matrix[np.arange(len(query)), var_idx]
                accepted = np.abs(best / query - 1) <= 0.1
                accepted_ids = ids[remaining[accepted]]
                means[accepted_ids] = mean
                variances[accepted_ids] = VARIANCES[var_idx[accepted]]
                modeled[accepted_ids] = best[accepted]
                remaining = remaining[~accepted]
    return means, variances, modeled


def position_weights(epoch_weights):
    pairs = epoch_weights[:, :, 1:] / 2
    return np.concatenate((pairs[:, :, ::-1], 1 - 2 * pairs.sum(axis=2, keepdims=True), pairs), axis=2)


def pool_bucket_values(p0, p1, bins, means, variances, profile_grid):
    offsets = bins - fitted_centers(p0, p1) + GAUSSIAN_RADIUS
    inside = (0 <= offsets) & (offsets <= 2 * GAUSSIAN_RADIUS)
    valid = means != MISSING
    mean_indices = np.rint((np.where(valid, means, 0) + 3) * 2).astype(int)
    var_indices = np.rint((np.where(valid, variances, VARIANCES[0]) - VARIANCES[0]) /
                         (VARIANCES[1] - VARIANCES[0])).astype(int)
    return POOL_TVL * np.where(inside, profile_grid[
        mean_indices[:, None], np.clip(offsets, 0, 2 * GAUSSIAN_RADIUS), var_indices[:, None]
    ], EPSILON)


def evaluate(prices, volume, starts, epoch_weights, means, variances, *, reinvest=False):
    """Cell 38, including the LRF, pairwise updates and the REIN_RS switch."""
    n_bins = 2 * TAU + 1
    ends = np.r_[starts[1:], len(prices) - 1]
    profile_grid = profiles()
    weights = position_weights(epoch_weights)
    principal = np.empty((len(prices) - 1, len(PORTFOLIOS)))
    fees = np.zeros_like(principal)
    gas = np.zeros(len(prices) - 1)
    wealth = np.full(len(PORTFOLIOS), float(INITIAL_WEALTH))
    previous_fees = np.zeros(len(PORTFOLIOS))
    for i, (start, end) in enumerate(zip(starts, ends, strict=True)):
        if start == end:
            continue
        if reinvest:
            wealth += previous_fees
        bins = bucket(prices[start]) + np.arange(-TAU, TAU + 1)
        p0, p1 = prices[start:end, None], prices[start + 1:end + 1, None]
        low = WIDTH * bins
        high = low + WIDTH
        x0, y0 = amounts_per_liquidity(p0, low, high)
        x1, y1 = amounts_per_liquidity(p1, low, high)
        dollar0 = p0 * x0 + y0
        factors = ((p1 * x1 + y1) / dollar0) @ weights[:, i, :].T
        coeff = FEE * (p1 * np.maximum(x1 - x0, 0) + np.maximum(y1 - y0, 0)) / dollar0
        valid = means[start:end] != MISSING
        allowed = valid & (means[start:end] != -3)
        pool_values = pool_bucket_values(p0, p1, bins, means[start:end], variances[start:end], profile_grid)
        entry_gas = prices[start] * (430_000 * 20e-9 * n_bins)
        close_gas = prices[end] * (215_000 * 20e-9 * n_bins)
        gas[start] += entry_gas
        gas[end - 1] += close_gas
        wealth -= entry_gas
        for j in range(end - start):
            if valid[j]:
                if allowed[j]:
                    fees[start + j] = np.minimum(wealth[:, None] * weights[:, i, :], pool_values[j]) @ coeff[j]
                wealth *= factors[j]
            principal[start + j] = wealth
        wealth -= close_gas
        principal[end - 1] = wealth
        if reinvest:
            previous_fees = fees[start:end].sum(axis=0)
    return principal, fees, gas


def epochs(prices, lower_buffer=0):
    indices = bucket(prices)
    if np.any((indices < TAU) | (indices >= BUCKETS - TAU)):
        raise ValueError("Price outside the range allowed by the author's 11-position ladder")
    return epoch_starts(indices, lower_buffer)
