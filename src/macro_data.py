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
