"""
Distributional stock forecasts with `skaters` + online conformal bands.

Background
----------
`skaters.laplace(k)` is an online, likelihood-weighted ensemble of small
univariate models (EMA, drift, AR, theta, Holt, OU, ...).  Fed one point at
a time, it returns a predictive distribution (a Gaussian mixture with GPD
tails) for each of the next ``k`` steps.

What the skater sees (``target=``):

* ``"returns"`` (default) - one skater on **daily log-returns**
  ``r_t = x_t - x_{t-1}`` with ``k = max(horizons)``.  The forward
  ``h``-day return is the sum of the next ``h`` daily predictives ::

      y^h_t = x_{t+h} - x_t = r_{t+1} + ... + r_{t+h}
      mean  = sum_j mu_j,   std = sqrt(sum_j sigma_j^2)

  (independence across days; exact mixture quantiles at ``h = 1``,
  Gaussian band from ``mean, std`` for ``h > 1`` - the conformal layer
  then corrects the tails and any dependence).
* ``"log_price"`` - one skater on ``x_t``; its ``h``-step predictive
  minus ``x_t`` is the forward return.  Kept for comparison only: the
  ensemble's trend members (Holt, theta, drift) extrapolate noise in a
  random walk.

On simulated GARCH(1,1)/Student-t prices (2 x 10y daily, alpha = 0.1),
interval score (lower is better) -

    ========  ========  =========  =================  ====================
    horizon   baseline  returns    log_price          overlapping h-day*
    ========  ========  =========  =================  ====================
    1         0.0432    0.0413     0.0427             0.0413
    5         0.0991    0.0931     0.1226             0.0988
    21        0.2373    0.2270     0.3376             0.2794
    ========  ========  =========  =================  ====================

    * skater fed ``x_t - x_{t-h}`` directly; it reads the overlap as
      persistence (21d OOS R^2 = -1.0) and was dropped.

All conformal bands land at 0.89-0.90 coverage.  Point forecasts never beat
"zero return" (OOS R^2 < 0): use the bands, not the means.

Horizons are in **trading observations** of each ticker (nulls are dropped
per ticker before skating).

Conformal layer (CQR + ACI)
---------------------------
The skater's ``alpha/2`` and ``1 - alpha/2`` quantiles are a model-based
band ``[lo, hi]``.  Model bands drift away from their nominal coverage on
fat-tailed, regime-switching returns, so we wrap them in an online
conformalised quantile regression (Romano et al. 2019) ::

    score_s = max(lo_s - y_s, y_s - hi_s)       # > 0 when y_s escaped
    q_t     = Quantile_{(1 - a_t)(1 + 1/n)}( scores resolved by t )
    band_t  = [lo_t - q_t, hi_t + q_t]

with the miscoverage level ``a_t`` itself tracked by Adaptive Conformal
Inference (Gibbs & Candès 2021) ::

    a_{t+1} = a_t + gamma * (alpha - err_t)

Returns are not exchangeable, so the finite-sample guarantee of split
conformal does not strictly hold. ACI gives the weaker but distribution-free
long-run guarantee ``|mean(err) - alpha| -> 0``, even under drift.

**No look-ahead.** A forecast issued at the close of ``s`` for horizon ``h``
is resolved at ``s + h``.  At date ``t`` only scores with ``s <= t - h`` are
used, both for the calibration window and for the ACI update.

Baseline
--------
The honest benchmark for return bands is unconditional: rolling empirical
quantiles of past *resolved* ``h``-day returns, point forecast = their
rolling mean.  It goes through the same conformal layer, so the comparison
isolates what the skater adds.

Implementation
--------------
* Functions only. Long format in, long format out:
  ``ticker, date, horizon, model, close, mean, std, lo_raw, hi_raw, lo, hi,
  y, price_lo, price_hi``.
* The skater loop is pure python (~17 ms/step at k=21), so tickers run in
  parallel processes - ~45 s per ticker for 10y of daily data at
  horizons (1, 5, 21).  Processes are *spawned*: from a plain script,
  call ``forecast_panel`` under ``if __name__ == "__main__":``.
* Data download is intentionally NOT in this module - use
  ``src.io.get_stocks`` (it already returns ``ticker, date, close.amount``).
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
from statistics import NormalDist
from concurrent.futures import ProcessPoolExecutor
from typing import Iterable, Mapping, Sequence

import numpy as np
import polars as pl

DEFAULT_HORIZONS = (1, 5, 21)  # day, week, month (trading days)


# ---------------------------------------------------------------------------
# 1. Building blocks (numpy, one ticker)
# ---------------------------------------------------------------------------

def forward_returns(log_price: np.ndarray, h: int) -> np.ndarray:
    """``y[t] = x[t+h] - x[t]``; NaN for the last ``h`` points (not yet known)."""
    y = np.full(len(log_price), np.nan)
    if h < len(log_price):
        y[:-h] = log_price[h:] - log_price[:-h]
    return y


def skate(
    log_price: np.ndarray,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    alpha: float = 0.1,
    warmup: int = 60,
    target: str = "returns",
    **laplace_kwargs,
) -> dict[int, np.ndarray]:
    """
    Run ``skaters.laplace`` over one ticker (see module docstring for
    ``target``).

    Returns ``{h: array (T, 4)}`` with columns ``mean, std, lo, hi`` of the
    forward log-return ``x_{t+h} - x_t`` predicted at the close of ``t``
    (``lo``/``hi`` are the ``alpha/2``, ``1-alpha/2`` quantiles).  The first
    ``warmup`` points fed to each skater produce NaN rows.
    """
    from skaters import laplace

    T = len(log_price)
    out = {h: np.full((T, 4), np.nan) for h in horizons}
    p_lo, p_hi = alpha / 2, 1 - alpha / 2

    if target == "log_price":
        f, state = laplace(k=max(horizons), **laplace_kwargs), None
        for t, x in enumerate(log_price):
            dists, state = f(float(x), state)
            if t < warmup:
                continue
            for h in horizons:
                d = dists[h - 1]
                out[h][t] = (d.mean - x, d.std, d.quantile(p_lo) - x, d.quantile(p_hi) - x)
        return out

    if target != "returns":
        raise ValueError(f"target must be 'returns' or 'log_price', got {target!r}")
    z_lo, z_hi = NormalDist().inv_cdf(p_lo), NormalDist().inv_cdf(p_hi)
    r = np.diff(log_price)  # r[j] = x[j+1] - x[j], known at t = j + 1
    f, state = laplace(k=max(horizons), **laplace_kwargs), None
    for j, rj in enumerate(r):
        dists, state = f(float(rj), state)
        if j < warmup:
            continue
        t = j + 1
        for h in horizons:
            if h == 1:  # exact mixture quantiles
                d = dists[0]
                out[1][t] = (d.mean, d.std, d.quantile(p_lo), d.quantile(p_hi))
                continue
            mu = sum(d.mean for d in dists[:h])
            sd = math.sqrt(sum(d.std ** 2 for d in dists[:h]))
            out[h][t] = (mu, sd, mu + z_lo * sd, mu + z_hi * sd)
    return out


def empirical_bands(
    y: np.ndarray,
    h: int,
    alpha: float = 0.1,
    window: int = 500,
    min_obs: int = 60,
) -> np.ndarray:
    """
    Unconditional baseline: at ``t``, rolling mean / std / quantiles of the
    forward returns already resolved (issued at ``s <= t - h``).
    Returns array (T, 4) ``mean, std, lo, hi``.
    """
    out = np.full((len(y), 4), np.nan)
    for t in range(len(y)):
        end = t - h + 1
        past = y[max(0, end - window):max(0, end)]
        past = past[~np.isnan(past)]
        if len(past) < min_obs:
            continue
        out[t] = (
            past.mean(), past.std(ddof=1),
            np.quantile(past, alpha / 2), np.quantile(past, 1 - alpha / 2),
        )
    return out


def conformalize(
    y: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    h: int,
    alpha: float = 0.1,
    window: int = 500,
    gamma: float = 0.005,
    min_scores: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Online CQR + ACI around a model band ``[lo, hi]`` (see module docstring).

    Parameters
    ----------
    y, lo, hi:
        Realised forward returns and raw band, aligned on issue date ``t``.
        ``y[t]`` is only *used* from date ``t + h`` onwards.
    h:
        Horizon - sets the resolution lag.
    window:
        Calibration window (number of most recent resolved scores).
    gamma:
        ACI step size. ``0`` gives plain rolling CQR.

    Returns
    -------
    (lo_conf, hi_conf, alpha_t) - NaN where the band or calibration set is
    not ready.  When ACI pushes ``a_t <= 0`` the quantile level is capped at
    1, i.e. the widest score seen in the window.  A negative ``q`` (raw band
    too wide) shrinks the band, at most down to its midpoint.
    """
    T = len(y)
    score = np.maximum(lo - y, y - hi)  # NaN where any input is NaN
    lo_c = np.full(T, np.nan)
    hi_c = np.full(T, np.nan)
    a_path = np.full(T, np.nan)
    a_t = alpha
    for t in range(T):
        # forecast issued at s = t - h resolves today -> ACI update
        s = t - h
        if s >= 0 and not (np.isnan(lo_c[s]) or np.isnan(y[s])):
            err = float(y[s] < lo_c[s] or y[s] > hi_c[s])
            a_t += gamma * (alpha - err)
        a_path[t] = a_t
        if np.isnan(lo[t]):
            continue
        end = t - h + 1
        past = score[max(0, end - window):max(0, end)]
        past = past[~np.isnan(past)]
        n = len(past)
        if n < min_scores:
            continue
        level = min(1.0, max(0.0, (1 - a_t) * (1 + 1 / n)))
        q = np.quantile(past, level, method="higher")
        # q < 0 shrinks an over-wide band; never past its midpoint
        q = max(q, -(hi[t] - lo[t]) / 2)
        lo_c[t], hi_c[t] = lo[t] - q, hi[t] + q
    return lo_c, hi_c, a_path


# ---------------------------------------------------------------------------
# 2. One ticker -> long frame
# ---------------------------------------------------------------------------

def _ticker_frame(
    ticker: str,
    dates: np.ndarray,
    close: np.ndarray,
    horizons: Sequence[int],
    alpha: float,
    window: int,
    gamma: float,
    warmup: int,
    baseline: bool,
    target: str,
    laplace_kwargs: Mapping,
) -> pl.DataFrame:
    x = np.log(close)
    skated = skate(x, horizons, alpha=alpha, warmup=warmup, target=target, **laplace_kwargs)
    frames = []
    for h in horizons:
        y = forward_returns(x, h)
        models = {"skater": skated[h]}
        if baseline:
            models["baseline"] = empirical_bands(y, h, alpha=alpha, window=window, min_obs=warmup)
        for name, arr in models.items():
            lo_c, hi_c, a_t = conformalize(y, arr[:, 2], arr[:, 3], h, alpha=alpha, window=window, gamma=gamma)
            frames.append(pl.DataFrame({
                "ticker": ticker,
                "date": dates,
                "horizon": h,
                "model": name,
                "close": close,
                "mean": arr[:, 0],
                "std": arr[:, 1],
                "lo_raw": arr[:, 2],
                "hi_raw": arr[:, 3],
                "lo": lo_c,
                "hi": hi_c,
                "alpha_t": a_t,
                "y": y,
            }))
    return pl.concat(frames)


def _ticker_job(args):
    return _ticker_frame(*args)


# ---------------------------------------------------------------------------
# 3. Panel API
# ---------------------------------------------------------------------------

def forecast_panel(
    prices: pl.DataFrame,
    horizons: Iterable[int] = DEFAULT_HORIZONS,
    *,
    alpha: float = 0.1,
    window: int = 500,
    gamma: float = 0.005,
    warmup: int = 60,
    baseline: bool = True,
    target: str = "returns",
    price_col: str = "close.amount",
    n_jobs: int | None = None,
    **laplace_kwargs,
) -> pl.DataFrame:
    """
    Walk-forward skater forecasts + conformal bands for every ticker.

    Parameters
    ----------
    prices:
        Long frame ``ticker, date, <price_col>`` - the output of
        ``src.io.get_stocks``.  For a wide frame use
        ``wide.unpivot(index='date', variable_name='ticker', value_name=price_col)``.
    horizons:
        Forecast horizons in trading days.
    alpha:
        Target miscoverage: bands aim at ``1 - alpha`` coverage.
    window, gamma:
        Conformal calibration window and ACI step (see ``conformalize``).
    baseline:
        Also produce the unconditional empirical-quantile benchmark.
    target:
        ``"returns"`` (default, daily returns aggregated to ``h`` days) or
        ``"log_price"`` - what the skater sees.
    n_jobs:
        Worker processes (default: ``min(#tickers, cpu_count)``). ``1`` runs inline.
    **laplace_kwargs:
        Passed to ``skaters.laplace`` (e.g. ``leaf=skaters.garch_leaf``).

    Returns
    -------
    Long frame, one row per ``(ticker, date, horizon, model)``.  ``y`` is
    null for the last ``h`` dates of each ticker - those rows are the live
    forecasts (see ``latest``).  ``price_lo``/``price_hi`` map the conformal
    band back to price: ``close * exp(lo|hi)``.
    """
    horizons = tuple(sorted(set(horizons)))
    clean = (
        prices
        .select("ticker", "date", pl.col(price_col).cast(pl.Float64).alias("close"))
        .drop_nulls()
        .filter(pl.col.close > 0)
        .unique(subset=["ticker", "date"])
        .sort("ticker", "date")
    )
    jobs = [
        (t, g["date"].to_numpy(), g["close"].to_numpy(), horizons, alpha, window,
         gamma, warmup, baseline, target, dict(laplace_kwargs))
        for (t,), g in clean.group_by("ticker", maintain_order=True)
    ]
    n_jobs = n_jobs or min(len(jobs), os.cpu_count() or 1)
    if n_jobs == 1:
        frames = [_ticker_job(j) for j in jobs]
    else:
        # spawn, not fork: forking a process whose polars thread pool is
        # live deadlocks the children
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("spawn")) as ex:
            frames = list(ex.map(_ticker_job, jobs))
    return (
        pl.concat(frames)
        .with_columns(
            pl.col("mean", "std", "lo_raw", "hi_raw", "lo", "hi", "y").fill_nan(None),
        )
        .with_columns(
            price_lo=pl.col.close * pl.col.lo.exp(),
            price_hi=pl.col.close * pl.col.hi.exp(),
        )
        .sort("ticker", "horizon", "model", "date")
    )


def latest(panel: pl.DataFrame, model: str = "skater") -> pl.DataFrame:
    """Most recent forecast per ``(ticker, horizon)`` - the live bands."""
    return (
        panel
        .filter(pl.col.model == model, pl.col.lo.is_not_null())
        .group_by("ticker", "horizon")
        .agg(pl.all().sort_by("date").last())
        .select("ticker", "horizon", "date", "close", "mean", "lo", "hi", "price_lo", "price_hi")
        .sort("ticker", "horizon")
    )


# ---------------------------------------------------------------------------
# 4. Evaluation
# ---------------------------------------------------------------------------

def evaluate(panel: pl.DataFrame, alpha: float = 0.1, by: Sequence[str] = ("horizon", "model")) -> pl.DataFrame:
    """
    Out-of-sample scores on rows where both the conformal band and the
    realised return exist (the same rows for every model).

    * ``coverage`` / ``coverage_raw`` - share of ``y`` inside the conformal /
      raw band (target ``1 - alpha``).
    * ``width`` - mean band width, in log-return.
    * ``interval_score`` - Gneiting & Raftery (2007) Winkler score
      ``(hi - lo) + 2/alpha * (lo - y)^+ + 2/alpha * (y - hi)^+``; lower is
      better, and it is the fair way to rank bands (a wide band buys
      coverage, the score charges for it).
    * ``r2_oos`` - ``1 - SSE(mean) / SSE(0)``: does the point forecast beat
      "zero return"?  Expect ~0 or negative on single stocks.
    * ``hit_rate`` - sign agreement between ``mean`` and ``y``.
    """
    # align: keep (ticker, date, horizon) keys where every model is scored
    scored = panel.filter(pl.col.lo.is_not_null(), pl.col.y.is_not_null())
    n_models = scored["model"].n_unique()
    keys = (
        scored.group_by("ticker", "date", "horizon").len()
        .filter(pl.col("len") == n_models).drop("len")
    )
    scored = scored.join(keys, on=["ticker", "date", "horizon"])
    inside = (pl.col.y >= pl.col.lo) & (pl.col.y <= pl.col.hi)
    inside_raw = (pl.col.y >= pl.col.lo_raw) & (pl.col.y <= pl.col.hi_raw)
    winkler = (
        (pl.col.hi - pl.col.lo)
        + 2 / alpha * (pl.col.lo - pl.col.y).clip(lower_bound=0)
        + 2 / alpha * (pl.col.y - pl.col.hi).clip(lower_bound=0)
    )
    return (
        scored
        .group_by(*by)
        .agg(
            n=pl.len(),
            coverage=inside.mean(),
            coverage_raw=inside_raw.mean(),
            width=(pl.col.hi - pl.col.lo).mean(),
            interval_score=winkler.mean(),
            r2_oos=1 - ((pl.col.y - pl.col("mean")) ** 2).sum() / (pl.col.y ** 2).sum(),
            hit_rate=(pl.col("mean").sign() == pl.col.y.sign()).mean(),
        )
        .sort(*by)
    )
