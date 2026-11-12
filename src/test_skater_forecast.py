"""
Sanity tests for `src/skater_forecast.py`.

Run from the project root with the project venv active::

    python -m src.test_skater_forecast

Checks
------
1. ``forward_returns`` aligns ``y[t] = x[t+h] - x[t]``.
2. ``conformalize`` repairs a deliberately mis-scaled band: on fat-tailed
   noise with a band half as wide as it should be, conformal coverage lands
   near ``1 - alpha`` (raw coverage is far below it).
3. No look-ahead: changing returns issued from date ``t`` on leaves every
   conformal band issued before ``t + h`` (when they first resolve) unchanged.
4. ACI tracks the target under a volatility regime break.
5. Both skater targets give finite bands aligned on issue date, wider at
   longer horizons; an unknown target raises.
6. End-to-end ``forecast_panel -> evaluate -> latest`` on synthetic GBM
   paths: schema, finiteness, ordering ``lo <= hi``, coverage near target.
"""

import datetime as dt

import numpy as np
import polars as pl

from . import skater_forecast as sf


def test_forward_returns() -> None:
    x = np.log(np.array([100.0, 101.0, 99.0, 103.0, 104.0]))
    y = sf.forward_returns(x, 2)
    assert np.allclose(y[:3], x[2:] - x[:3])
    assert np.isnan(y[3:]).all()
    print("ok  forward_returns alignment")


def test_conformal_repairs_bad_band() -> None:
    rng = np.random.default_rng(1)
    T, h, alpha = 4000, 5, 0.1
    y = rng.standard_t(3, T) * 0.02
    true_q = np.quantile(y, 1 - alpha / 2)
    lo, hi = np.full(T, -0.5 * true_q), np.full(T, 0.5 * true_q)  # too narrow
    lo_c, hi_c, _ = sf.conformalize(y, lo, hi, h, alpha=alpha, window=500, gamma=0.0)
    m = ~np.isnan(lo_c)
    raw = np.mean((y[m] >= lo[m]) & (y[m] <= hi[m]))
    cov = np.mean((y[m] >= lo_c[m]) & (y[m] <= hi_c[m]))
    assert raw < 0.75, raw
    assert abs(cov - (1 - alpha)) < 0.02, cov
    print(f"ok  conformal repairs band: raw={raw:.3f} -> conformal={cov:.3f}")


def test_no_lookahead() -> None:
    rng = np.random.default_rng(2)
    T, h, cut = 1500, 21, 1000
    y = rng.standard_normal(T) * 0.03
    lo, hi = np.full(T, -0.03), np.full(T, 0.03)
    a = sf.conformalize(y, lo, hi, h, gamma=0.01)
    y2 = y.copy()
    y2[cut:] = rng.standard_normal(T - cut) * 0.3  # rewrite returns issued at >= cut
    b = sf.conformalize(y2, lo, hi, h, gamma=0.01)
    # y[cut] = x[cut+h] - x[cut] is first known at the close of cut + h,
    # so every band issued strictly before cut + h must be identical
    for u, v in zip(a, b):
        assert np.array_equal(u[: cut + h], v[: cut + h], equal_nan=True)
    assert not np.array_equal(a[0][cut + h:], b[0][cut + h:], equal_nan=True)
    print("ok  no look-ahead in conformal layer")


def test_aci_regime_break() -> None:
    rng = np.random.default_rng(3)
    T, h, alpha = 6000, 1, 0.1
    vol = np.where(np.arange(T) < T // 2, 0.01, 0.03)  # vol triples mid-sample
    y = rng.standard_normal(T) * vol
    lo, hi = np.full(T, -0.0165), np.full(T, 0.0165)  # calibrated to the calm regime
    lo_c, hi_c, a_t = sf.conformalize(y, lo, hi, h, alpha=alpha, window=2000, gamma=0.01)
    m = ~np.isnan(lo_c)
    second = m & (np.arange(T) >= T // 2)
    cov = np.mean((y[second] >= lo_c[second]) & (y[second] <= hi_c[second]))
    assert abs(cov - (1 - alpha)) < 0.03, cov
    print(f"ok  ACI after regime break: coverage={cov:.3f}, final a_t={a_t[-1]:.3f}")


def test_skate_targets() -> None:
    rng = np.random.default_rng(5)
    x = np.cumsum(rng.standard_t(4, 300) * 0.01)
    for target in ("returns", "log_price"):
        out = sf.skate(x, horizons=(1, 5), alpha=0.1, warmup=30, target=target)
        for h, arr in out.items():
            ready = arr[~np.isnan(arr[:, 0])]
            assert len(ready) >= 300 - 31 - 1, (target, h, len(ready))
            assert np.isfinite(ready).all() and (ready[:, 2] < ready[:, 3]).all()
        w1 = np.nanmean(out[1][:, 3] - out[1][:, 2])
        w5 = np.nanmean(out[5][:, 3] - out[5][:, 2])
        assert w5 > 1.5 * w1, (target, w1, w5)
    try:
        sf.skate(x, target="prices")
        raise AssertionError("unknown target should raise")
    except ValueError:
        pass
    print("ok  skate targets")


def _synthetic_prices(n_tickers: int = 2, T: int = 700, seed: int = 4) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    start = dt.date(2020, 1, 1)
    dates = [start + dt.timedelta(days=i) for i in range(T)]
    frames = []
    for i in range(n_tickers):
        r = rng.standard_t(4, T) * 0.012 + 0.0003
        frames.append(pl.DataFrame({
            "ticker": f"T{i}",
            "date": dates,
            "close.amount": 50 * np.exp(np.cumsum(r)),
        }))
    df = pl.concat(frames)
    # a few holes, as in real downloads
    return df.with_columns(
        pl.when(pl.int_range(pl.len()) % 97 == 0).then(None).otherwise(pl.col("close.amount")).alias("close.amount")
    )


def test_end_to_end() -> None:
    prices = _synthetic_prices()
    panel = sf.forecast_panel(prices, horizons=(1, 5), alpha=0.1, window=250, n_jobs=2)
    expected = {"ticker", "date", "horizon", "model", "close", "mean", "std", "lo_raw",
                "hi_raw", "lo", "hi", "alpha_t", "y", "price_lo", "price_hi"}
    assert expected <= set(panel.columns), set(panel.columns) ^ expected
    assert set(panel["model"].unique()) == {"skater", "baseline"}
    ready = panel.filter(pl.col.lo.is_not_null())
    assert ready.height > 0
    assert (ready["lo"] <= ready["hi"]).all()
    assert ready.select(pl.col("lo", "hi", "mean").is_finite().all()).row(0) == (True, True, True)
    # last h rows per ticker carry live forecasts but no realised return
    tail = panel.filter(pl.col.horizon == 5, pl.col.model == "skater").group_by("ticker").tail(5)
    assert tail["y"].is_null().all()

    scores = sf.evaluate(panel, alpha=0.1)
    print(scores)
    sk = scores.filter(pl.col.model == "skater")
    assert (sk["coverage"] - 0.9).abs().max() < 0.06, sk["coverage"]

    live = sf.latest(panel)
    print(live)
    assert live.height == 2 * 2
    assert (live["price_lo"] < live["close"]).all() and (live["price_hi"] > live["close"]).all()
    print("ok  end-to-end panel / evaluate / latest")


if __name__ == "__main__":
    test_forward_returns()
    test_conformal_repairs_bad_band()
    test_no_lookahead()
    test_aci_regime_break()
    test_skate_targets()
    test_end_to_end()
    print("\nall tests passed")
