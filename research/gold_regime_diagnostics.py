# %% [markdown]
# # Are macro -> gold relationships stable?
#
# Rolling 60-month correlation between the 3m forward gold log return and a few candidate drivers.
# A driver whose correlation changes sign across windows cannot be captured by one global equation, whatever its
# complexity: this is the "relationship regime" that symbolic regression has to be told about.
#
# Run: `uv run python research/gold_regime_diagnostics.py`

# %%
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src.macro_data import SERIES, forward_log_return, lag_vol_features, macro_panel

H, WINDOW = 3, 60
DRIVERS = ["real3m_l0", "usd_l0", "cpi_vol6", "gpr_l1", "oil_l0", "m2_l0", "spx_l0", "credit_l0"]
OUT = ROOT / "research" / "gold_symreg"
OUT.mkdir(parents=True, exist_ok=True)

panel = macro_panel()
df = (
    lag_vol_features(panel, list(SERIES))
    .with_columns(y=forward_log_return(panel, H))
    .filter(pl.col("date") >= pl.date(1986, 1, 1))
    .drop_nulls(["y", *DRIVERS])
)
roll = df.select(
    "date", *[pl.rolling_corr(pl.col(d), pl.col("y"), window_size=WINDOW).alias(d) for d in DRIVERS]
).drop_nulls()

# %%
fig, ax = plt.subplots(figsize=(11, 4.5))
for d in DRIVERS:
    ax.plot(roll["date"], roll[d], lw=1.3, label=d)
ax.axhline(0, color="k", lw=0.6)
ax.set_title(f"Rolling {WINDOW}m correlation with gold {H}m forward log return (window ends at date)")
ax.legend(ncol=4, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "rolling_corr.png", dpi=120)

# %% null: same rolling correlation when there is NO relationship.
# Overlapping H-month targets leave ~WINDOW/H independent observations per window, and persistent regressors
# (macro levels, rolling vols) inflate the spread further: the sign flips must beat this before being read as regimes.
def null_rolling_corr(rho: float, n: int, n_sims: int = 300, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    point, maxabs = [], []
    for _ in range(n_sims):
        r = rng.normal(size=n + H)
        y = np.convolve(r, np.ones(H), "valid")[1:n + 1]           # y_t = r_{t+1} + ... + r_{t+H}
        e = rng.normal(size=n)
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = rho * x[t - 1] + e[t]
        c = pl.DataFrame({"x": x, "y": y}).select(pl.rolling_corr("x", "y", window_size=WINDOW)).to_series().drop_nulls().to_numpy()
        point.append(np.abs(c))
        maxabs.append(np.abs(c).max())
    return float(np.quantile(np.concatenate(point), 0.95)), float(np.median(maxabs))


rows = []
for d in DRIVERS:
    x = df[d].to_numpy()
    rho = float(np.corrcoef(x[1:], x[:-1])[0, 1])
    band95, null_max = null_rolling_corr(rho, df.height)
    c = roll[d].to_numpy()
    rows.append(dict(driver=d, ar1=rho, pos_share=float((c > 0).mean()), min=float(c.min()), max=float(c.max()),
                     share_outside_null95=float((np.abs(c) > band95).mean()), null_band95=band95,
                     null_median_max_abs=null_max))
summary = pl.DataFrame(rows)
print(summary)

for ax_band in [ax]:
    ax_band.axhspan(-np.mean([r["null_band95"] for r in rows]), np.mean([r["null_band95"] for r in rows]),
                    color="0.85", zorder=0, label="null 95% (no relationship)")
ax.legend(ncol=5, fontsize=8)
fig.savefig(OUT / "rolling_corr.png", dpi=120)

with open(OUT / "rolling_corr.md", "w") as f:
    f.write(f"Rolling {WINDOW}m correlation with gold {H}m forward log return, {roll['date'].min()} to {roll['date'].max()}.\n\n")
    f.write("`null_band95`: pointwise 95% quantile of |rolling corr| between the target and an *independent* AR(1) regressor "
            "with the driver's persistence; `share_outside_null95`: fraction of windows beyond it (5% expected by chance).\n\n")
    f.write(summary.to_pandas().round(2).to_markdown(index=False) + "\n")
