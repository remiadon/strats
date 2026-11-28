"""
Monthly US macro panel for gold forecasting.

Every variable is declared once in ``SERIES`` with
  - how to compute it from raw sources (FRED ids, GitHub mirrors of datahub datasets, EPU, GPR),
  - a stationarising transform (levels for rates/spreads/indices, log-growth for trending quantities),
  - a publication lag in months, applied *before* any feature engineering so that the value seen at
    month ``t`` is one that was actually published by the end of month ``t``.

Sources (no API key needed):
  - FRED ``fredgraph.csv`` endpoint
  - gold (monthly average, USD/oz) and S&P 500 (Shiller monthly averages) from github.com/datasets mirrors
  - US Economic Policy Uncertainty (Baker, Bloom & Davis), Geopolitical Risk (Caldara & Iacoviello)

Caveat: FRED returns the latest vintage, so revised series (M2, INDPRO, UNRATE, GDP) carry a mild look-ahead.
ALFRED vintages would fix it; CPI-U SA revisions are small and rates/prices are never revised.
"""
import datetime as dt
import io
import pathlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

import polars as pl
from joblib import Memory

ROOT = pathlib.Path(__file__).resolve().parents[1]
memory = Memory(ROOT / "joblib_cache", verbose=0, compress=True)


def _same_day(metadata) -> bool:
    return dt.datetime.fromtimestamp(metadata["time"]).date() == dt.date.today()


daily_cache = memory.cache(cache_validation_callback=_same_day)


def _get(url: str, timeout: int = 60) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def _to_month(col: pl.Expr) -> pl.Expr:
    return col.dt.truncate("1mo")


@daily_cache
def fred(series_id: str) -> pl.DataFrame:
    raw = _get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}")
    return (
        pl.read_csv(raw, try_parse_dates=True, null_values=[".", ""])
        .select(_to_month(pl.col("observation_date")).alias("date"), pl.col(series_id).cast(pl.Float64))
        .drop_nulls()
        .group_by("date").agg(pl.col(series_id).mean())  # daily/weekly series -> monthly average
        .sort("date")
    )


@daily_cache
def gold() -> pl.DataFrame:
    """Monthly average gold price, USD/oz (datasets/gold-prices)."""
    raw = _get("https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv")
    return pl.read_csv(raw).select(
        pl.col("Date").str.to_date("%Y-%m").alias("date"), pl.col("Price").cast(pl.Float64).alias("gold")
    )


@daily_cache
def sp500() -> pl.DataFrame:
    """S&P 500 monthly average close (Shiller, via datasets/s-and-p-500)."""
    raw = _get("https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv")
    return pl.read_csv(raw).select(pl.col("Date").str.to_date().alias("date"), pl.col("SP500").alias("spx"))


@daily_cache
def epu() -> pl.DataFrame:
    """US news-based Economic Policy Uncertainty index."""
    raw = _get("https://www.policyuncertainty.com/media/US_Policy_Uncertainty_Data.xlsx")
    return (
        pl.read_excel(io.BytesIO(raw), infer_schema_length=10_000)
        .filter(pl.col("Year").str.contains(r"^\d{4}$") & pl.col("Month").is_not_null())
        .select(
            pl.date(pl.col("Year").cast(pl.Int32), pl.col("Month"), 1).alias("date"),
            pl.col("News_Based_Policy_Uncert_Index").alias("epu"),
        )
        .sort("date")
    )


@daily_cache
def gpr() -> pl.DataFrame:
    """Caldara & Iacoviello Geopolitical Risk index (recent, from 1985)."""
    import pandas as pd

    raw = _get("https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls")
    pdf = pd.read_excel(io.BytesIO(raw))[["month", "GPR"]].dropna()
    return pl.from_pandas(pdf).select(pl.col("month").cast(pl.Date).alias("date"), pl.col("GPR").alias("gpr"))


FRED_IDS = (
    "M2SL", "BOGMBASE", "FEDFUNDS", "TB3MS", "GS10", "BAA", "AAA", "CPIAUCSL",
    "WTISPLC", "UNRATE", "INDPRO", "EXUSUK", "EXJPUS", "EXSZUS", "EXCAUS", "GDP",
)


def raw_panel() -> pl.DataFrame:
    """All raw sources aligned on a monthly ``date`` grid (outer join, no transforms)."""
    loaders = [lambda i=i: fred(i) for i in FRED_IDS] + [gold, sp500, epu, gpr]
    with ThreadPoolExecutor(max_workers=8) as pool:
        frames = list(pool.map(lambda f: f(), loaders))
    grid = pl.DataFrame({"date": pl.date_range(dt.date(1959, 1, 1), max(f["date"].max() for f in frames), "1mo", eager=True)})
    out = grid
    for f in frames:
        out = out.join(f, on="date", how="left")
    return out.sort("date")


log = lambda c: pl.col(c).log()
yoy = lambda e: e - e.shift(12)
d3 = lambda e: e - e.shift(3)


@dataclass(frozen=True)
class Series:
    expr: pl.Expr          # stationarised value, computed on the raw monthly panel
    change: pl.Expr        # monthly change of the underlying, used by the ``vol`` features
    pub_lag: int           # months between the reference month and its availability
    doc: str


# Dollar index proxy from 1971: equal-weight log basket of USD vs GBP, JPY, CHF, CAD (higher = stronger USD).
_usd = (-log("EXUSUK") + log("EXJPUS") + log("EXSZUS") + log("EXCAUS")) / 4
# Quarterly GDP is dated at quarter start and published ~1 month after quarter end -> forward fill + 4 months lag.
_gdp = log("GDP").forward_fill().shift(4)

SERIES: dict[str, Series] = {
    "m2":      Series(yoy(log("M2SL")),        log("M2SL").diff(),     1, "M2 money stock, YoY log growth"),
    "base":    Series(yoy(log("BOGMBASE")),    log("BOGMBASE").diff(), 1, "monetary base, YoY log growth"),
    "ff":      Series(pl.col("FEDFUNDS"),      pl.col("FEDFUNDS").diff(), 0, "effective fed funds rate, %"),
    "tb3":     Series(pl.col("TB3MS"),         pl.col("TB3MS").diff(), 0, "3-month T-bill, %"),
    "gs10":    Series(pl.col("GS10"),          pl.col("GS10").diff(),  0, "10y Treasury, %"),
    "term":    Series(pl.col("GS10") - pl.col("TB3MS"), (pl.col("GS10") - pl.col("TB3MS")).diff(), 0, "10y - 3m term spread"),
    "credit":  Series(pl.col("BAA") - pl.col("AAA"),    (pl.col("BAA") - pl.col("AAA")).diff(),    0, "BAA - AAA credit spread"),
    "cpi":     Series(100 * yoy(log("CPIAUCSL")), log("CPIAUCSL").diff(), 1, "CPI inflation YoY, %"),
    "real3m":  Series(pl.col("TB3MS") - 100 * yoy(log("CPIAUCSL")).shift(1),
                      (pl.col("TB3MS") - 100 * yoy(log("CPIAUCSL")).shift(1)).diff(), 0,
                      "ex-post real T-bill: T-bill minus last published YoY CPI"),
    "oil":     Series(d3(log("WTISPLC")),      log("WTISPLC").diff(),  0, "WTI, 3m log change"),
    "spx":     Series(d3(log("spx")),          log("spx").diff(),      0, "S&P 500, 3m log change"),
    "mcap_gdp": Series(log("spx") - _gdp,      log("spx").diff(),      0, "valuation: log S&P 500 / last published nominal GDP"),
    "usd":     Series(d3(_usd),                _usd.diff(),            0, "USD basket, 3m log change"),
    "unrate":  Series(pl.col("UNRATE"),        pl.col("UNRATE").diff(), 1, "unemployment rate, %"),
    "indpro":  Series(yoy(log("INDPRO")),      log("INDPRO").diff(),   1, "industrial production, YoY log growth"),
    "epu":     Series(log("epu"),              log("epu").diff(),      1, "log economic policy uncertainty"),
    "gpr":     Series(log("gpr"),              log("gpr").diff(),      1, "log geopolitical risk"),
}


def macro_panel(raw: pl.DataFrame | None = None, series: dict[str, Series] = SERIES) -> pl.DataFrame:
    """
    Transformed, publication-lagged monthly panel.

    Columns: ``date``, ``gold`` (raw monthly average price), one column per entry of ``series`` and,
    for each, ``_d_<name>``: its monthly change, which ``vol`` features are computed on.
    """
    raw = raw_panel() if raw is None else raw
    # one-month publication holes (e.g. Oct-2025 CPI, never released after the shutdown) -> last known value
    raw = raw.with_columns(pl.exclude("date").forward_fill(limit=1))
    return raw.select(
        "date",
        "gold",
        *[s.expr.shift(s.pub_lag).alias(k) for k, s in series.items()],
        *[s.change.shift(s.pub_lag).alias(f"_d_{k}") for k, s in series.items()],
    )


def lag_vol_features(
    panel: pl.DataFrame,
    names: list[str],
    lags: range = range(0, 7),
    vol_windows: tuple[int, ...] = (3, 6),
) -> pl.DataFrame:
    """``<name>_l<k>`` = value shifted by k months, ``<name>_vol<w>`` = rolling std of monthly changes over w months."""
    return panel.select(
        "date",
        *[pl.col(n).shift(k).alias(f"{n}_l{k}") for n in names for k in lags],
        *[pl.col(f"_d_{n}").rolling_std(w).alias(f"{n}_vol{w}") for n in names for w in vol_windows],
    )


def forward_log_return(panel: pl.DataFrame, horizon: int = 3, col: str = "gold") -> pl.Series:
    """Smoothed target: log(P[t+h]) - log(P[t]) on monthly *average* prices (sum of h monthly log-diffs)."""
    return panel.select((pl.col(col).log().shift(-horizon) - pl.col(col).log()).alias(f"{col}_fwd{horizon}")).to_series()


# ============================================================================================ weekly, mixed frequency
@daily_cache
def fred_obs(series_id: str) -> pl.DataFrame:
    """Raw FRED observations (daily / weekly series), no aggregation."""
    raw = _get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}")
    return (
        pl.read_csv(raw, try_parse_dates=True, null_values=[".", ""])
        .select(pl.col("observation_date").alias("date"), pl.col(series_id).cast(pl.Float64))
        .drop_nulls()
        .sort("date")
    )


def _friday(date: pl.Expr, delay_days: int = 0) -> pl.Expr:
    """Friday closing the week in which an observation dated ``date`` becomes known (``delay_days`` after it)."""
    d = date + pl.duration(days=delay_days)
    return d + pl.duration(days=(12 - d.dt.weekday()) % 7)


def _weekly_last(df: pl.DataFrame, col: str, delay_days: int = 0) -> pl.DataFrame:
    return df.group_by(_friday(pl.col("date"), delay_days).alias("date")).agg(pl.col(col).sort_by("date").last()).sort("date")


# daily / weekly FRED series -> (weekly column, delay in days between the observation date and its release)
WEEKLY_FRED = {
    "DTB3": ("tb3", 0), "DGS10": ("gs10", 0), "BAA10Y": ("credit", 0), "DCOILWTICO": ("oil_px", 0),
    "NASDAQCOM": ("nasdaq_px", 0), "DEXUSUK": ("usduk", 0), "DEXJPUS": ("jpyusd", 0), "DEXSZUS": ("chfusd", 0),
    "DEXCAUS": ("cadusd", 0),
    "NFCI": ("nfci", 5),   # week ending Friday, released the following Wednesday
    "ICSA": ("icsa", 5),   # week ending Saturday, released the following Thursday
}
# monthly series -> months between the end of the reference month and the start of the month it is known in
MONTHLY_RELEASE_LAG = {"gold": 0, "M2SL": 1, "CPIAUCSL": 1, "INDPRO": 1, "UNRATE": 1, "epu": 1, "gpr": 1}

PATH_CHANNELS = ["gold", "nasdaq", "oil", "usd", "m2", "cpi", "indpro", "claims"]
STATIONARY_CHANNELS = ["tb3", "gs10", "term", "credit", "nfci", "cpi_yoy", "real3m", "unrate", "epu", "gpr", "mcap_gdp"]


def weekly_panel(start: dt.date = dt.date(1986, 1, 3)) -> pl.DataFrame:
    """
    Friday grid. Daily market series: last observation of the week. Weekly series (NFCI, claims): shifted to the
    Friday after their release. Monthly series (gold average, macro): as-of joined from the first day of the month in
    which they are known, so the gold average of month m only shows up from the first Friday of m+1.

    Columns: ``date``, ``PATH_CHANNELS`` (log levels, to be used through increment kernels only),
    ``STATIONARY_CHANNELS`` and ``mom`` (log gold change over the last 26 weeks, the momentum base regressor).
    """
    with ThreadPoolExecutor(max_workers=8) as pool:
        daily = dict(zip(WEEKLY_FRED, pool.map(fred_obs, WEEKLY_FRED)))
        monthly_fred = dict(zip(["M2SL", "CPIAUCSL", "INDPRO", "UNRATE", "GDP"],
                                pool.map(fred, ["M2SL", "CPIAUCSL", "INDPRO", "UNRATE", "GDP"])))
    end = max(d["date"].max() for d in daily.values())
    grid = pl.DataFrame({"date": pl.date_range(start, end, "1w", eager=True)})
    out = grid
    for sid, (name, delay) in WEEKLY_FRED.items():
        out = out.join(_weekly_last(daily[sid].rename({sid: name}), name, delay), on="date", how="left")
    out = out.with_columns(pl.exclude("date").forward_fill(limit=8))

    # monthly: values, then known-from dates
    m = (
        gold().join(epu(), on="date", how="full", coalesce=True).join(gpr(), on="date", how="full", coalesce=True)
    )
    for sid in ["M2SL", "CPIAUCSL", "INDPRO", "UNRATE"]:
        m = m.join(monthly_fred[sid], on="date", how="full", coalesce=True)
    m = m.sort("date").with_columns(pl.exclude("date").forward_fill(limit=1))
    m = m.with_columns(cpi_yoy=100 * (pl.col("CPIAUCSL").log() - pl.col("CPIAUCSL").log().shift(12)))
    lags = {**MONTHLY_RELEASE_LAG, "cpi_yoy": MONTHLY_RELEASE_LAG["CPIAUCSL"]}
    for col, lag in lags.items():
        s = m.select(pl.col("date").dt.offset_by(f"{1 + lag}mo").alias("known"), pl.col(col)).drop_nulls().sort("known")
        out = out.sort("date").join_asof(s, left_on="date", right_on="known", strategy="backward").drop("known")
    gdp = monthly_fred["GDP"].select(pl.col("date").dt.offset_by("4mo").alias("known"), pl.col("GDP").log().alias("log_gdp"))
    out = out.join_asof(gdp.sort("known"), left_on="date", right_on="known", strategy="backward").drop("known")

    usd = (-pl.col("usduk").log() + pl.col("jpyusd").log() + pl.col("chfusd").log() + pl.col("cadusd").log()) / 4
    return out.select(
        "date",
        gold=pl.col("gold").log(),
        nasdaq=pl.col("nasdaq_px").log(),
        oil=pl.col("oil_px").clip(lower_bound=1.0).log(),
        usd=usd,
        m2=pl.col("M2SL").log(),
        cpi=pl.col("CPIAUCSL").log(),
        indpro=pl.col("INDPRO").log(),
        claims=pl.col("icsa").log(),
        tb3=pl.col("tb3"),
        gs10=pl.col("gs10"),
        term=pl.col("gs10") - pl.col("tb3"),
        credit=pl.col("credit"),
        nfci=pl.col("nfci"),
        cpi_yoy=pl.col("cpi_yoy"),
        real3m=pl.col("tb3") - pl.col("cpi_yoy"),
        unrate=pl.col("UNRATE"),
        epu=pl.col("epu").log(),
        gpr=pl.col("gpr").log(),
        mcap_gdp=pl.col("nasdaq_px").log() - pl.col("log_gdp"),
        mom=pl.col("gold").log() - pl.col("gold").log().shift(26),
    )


def month_end_rows(weekly: pl.DataFrame, horizon: int) -> pl.DataFrame:
    """
    One row per month: the last Friday on or before month end (``row`` indexes ``weekly``), with the target
    ``y = log G[m+H] - log G[m]`` on monthly average gold. At that Friday the average of month m is not known yet
    (gold in ``weekly`` lags by one month), so features never see any part of the target window.
    """
    g = gold().select(pl.col("date").alias("month"), pl.col("gold").log().alias("lg")).sort("month")
    y = g.select("month", y=pl.col("lg").shift(-horizon) - pl.col("lg"))
    w = weekly.select("date").with_row_index("row").with_columns(month=pl.col("date").dt.truncate("1mo"))
    me = w.group_by("month").agg(pl.col("date").max(), pl.col("row").max()).sort("month")
    return me.join(y, on="month", how="left")


# ============================================================================================ daily gold, weekly target
def gold_daily() -> pl.DataFrame:
    """
    Daily gold price in USD/oz (``date``, ``gold``). Sources, in order:

    1. a local CSV: ``$GOLD_DAILY_CSV`` or ``data/gold_daily.csv``, with a date column and one price column
       (e.g. the LBMA PM fixing exported from lbma.org.uk, or any daily XAU/USD series);
    2. the LBMA JSON feed (``prices.lbma.org.uk``), 3. stooq (``stooq.com``), both need network access.
    """
    import json
    import os

    path = pathlib.Path(os.environ.get("GOLD_DAILY_CSV", ROOT / "data" / "gold_daily.csv"))
    if path.exists():
        df = pl.read_csv(path, try_parse_dates=True)
        date_col = next(c for c in df.columns if df[c].dtype in (pl.Date, pl.Datetime))
        price_col = next(c for c in df.columns if c.lower() in ("gold", "price", "close", "usd", "usd_pm", "value")
                         or df[c].dtype.is_float())
        return df.select(pl.col(date_col).cast(pl.Date).alias("date"), pl.col(price_col).cast(pl.Float64).alias("gold")) \
                 .drop_nulls().filter(pl.col("gold") > 0).sort("date")
    errors = []
    try:
        rows = json.loads(_get("https://prices.lbma.org.uk/json/gold_pm.json"))
        return pl.DataFrame({"date": [r["d"] for r in rows], "gold": [r["v"][0] for r in rows]}) \
                 .with_columns(pl.col("date").str.to_date()).filter(pl.col("gold") > 0).sort("date")
    except Exception as e:  # noqa: BLE001
        errors.append(f"LBMA: {e}")
    try:
        df = pl.read_csv(_get("https://stooq.com/q/d/l/?s=xauusd&i=d"), try_parse_dates=True)
        return df.select(pl.col("Date").alias("date"), pl.col("Close").alias("gold")).sort("date")
    except Exception as e:  # noqa: BLE001
        errors.append(f"stooq: {e}")
    raise RuntimeError(
        "no daily gold source available. Put a CSV (date, price) at data/gold_daily.csv or point GOLD_DAILY_CSV "
        "at one, or allow network access to prices.lbma.org.uk / stooq.com. Tried: " + "; ".join(errors)
    )


def weekly_panel_daily_gold(start: dt.date = dt.date(1986, 1, 3)) -> pl.DataFrame:
    """``weekly_panel`` with ``gold`` replaced by the log *weekly average* of daily prices, known on the Friday
    closing the week (so ``mom`` becomes a 26-week momentum of weekly gold)."""
    w = weekly_panel(start)
    g = gold_daily().group_by(_friday(pl.col("date")).alias("date")).agg(pl.col("gold").mean()).sort("date")
    w = w.drop("gold", "mom").join(g, on="date", how="left").with_columns(pl.col("gold").forward_fill(limit=2).log())
    return w.with_columns(mom=pl.col("gold") - pl.col("gold").shift(26))


def weekly_rows(weekly: pl.DataFrame, horizon_weeks: int) -> pl.DataFrame:
    """Every Friday as a sample, target ``y = log Gw[t+H] - log Gw[t]`` on weekly average gold."""
    return weekly.select("date", y=pl.col("gold").shift(-horizon_weeks) - pl.col("gold")).with_row_index("row")


RETURN_CHANNELS = [f"r_{c}" for c in PATH_CHANNELS]          # weekly log changes of trending series
CHANGE_CHANNELS = [f"d_{c}" for c in ("tb3", "gs10", "term", "credit", "nfci", "real3m")]


def kernel_channels(weekly: pl.DataFrame) -> pl.DataFrame:
    """Stationary inputs for ``src.kernels``: increments of trending series (``r_*``), levels of stationary series,
    weekly changes of market rates and spreads (``d_*``). Kernels (EW signatures ...) are built on these by SR."""
    return weekly.select(
        "date", "mom",
        *[pl.col(c).diff().alias(f"r_{c}") for c in PATH_CHANNELS],
        *STATIONARY_CHANNELS,
        *[pl.col(c[2:]).diff().alias(c) for c in CHANGE_CHANNELS],
    )
