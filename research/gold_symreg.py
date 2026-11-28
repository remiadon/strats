# %% [markdown]
# # Gold: symbolic regression over lagged macro indicators
#
# Target: forward `H`-month log change of the monthly average gold price (smoothed by construction: sum of `H`
# monthly log-diffs of an average price). Terminals: 17 stationarised macro series shifted by 0..6 months, plus
# their rolling volatility over 3 and 6 months (144 features). Operators: `+ - * /` only (symkit GP).
#
# Protocol (walk-forward, expanding window):
#   - 5-year test blocks from 2001; training targets end `H` months before the test block (embargo, since
#     overlapping `H`-month targets would otherwise leak).
#   - Inside each training window, the last 60 months are a validation block (again embargoed) used to pick one
#     expression from the GP hall of fame; its affine coefficients are then refitted on the full training window.
#   - Every forecast is clipped to the training range of the target.
#
# Regimes (exploratory): 2-state Markov-switching filters fitted on the training window only:
#   - `vol`: gold monthly returns, switching mean and variance (calm vs turbulent),
#   - `infl`: published CPI YoY inflation, switching mean (low vs high inflation).
# They guide SR in two ways:
#   1. *experts*: one GP per regime, samples weighted by the regime probability; forecast = p * f_high + (1-p) * f_low,
#   2. *robust selection*: a single global GP, but the expression is picked to maximise the worst per-regime
#      validation R^2 (relationships that survive both regimes) instead of the pooled one.
#
# Run: `uv run python research/gold_symreg.py --horizon 3`

# %%
import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from src.macro_data import SERIES, forward_log_return, lag_vol_features, macro_panel
from src.regimes import ms_filtered_prob
from src.symreg import MinMax, evaluate, evolve, hit_rate, ic, linear_scaling, pareto_front, r2_oos

parser = argparse.ArgumentParser()
parser.add_argument("--horizon", type=int, default=3)
parser.add_argument("--population", type=int, default=1000)
parser.add_argument("--generations", type=int, default=40)
parser.add_argument("--max-complexity", type=int, default=15)
parser.add_argument("--seeds", type=int, default=4)
parser.add_argument("--val-months", type=int, default=60)
parser.add_argument("--out", default=str(ROOT / "research" / "gold_symreg"))
args, _ = parser.parse_known_args()

H = args.horizon
OUT = pathlib.Path(args.out) / f"h{H}"
OUT.mkdir(parents=True, exist_ok=True)
GP = dict(population_size=args.population, generations=args.generations, max_complexity=args.max_complexity,
          seeds=tuple(range(args.seeds)))
TEST_STARTS = ["2001-01-01", "2006-01-01", "2011-01-01", "2016-01-01", "2021-01-01"]

# %% data
panel = macro_panel()
names = list(SERIES)
feats = lag_vol_features(panel, names)
FEATURES = [c for c in feats.columns if c != "date"]
data = (
    feats.with_columns(
        y=forward_log_return(panel, H),
        gold_ret=panel["gold"].log().diff(),          # known at t: drives the vol regime
        gold_mom=panel["gold"].log().diff(H),         # momentum baseline
        cpi=panel["cpi"],                             # published inflation: drives the inflation regime
    )
    .filter(pl.col("date") >= pl.date(1986, 1, 1))
    .drop_nulls(FEATURES + ["gold_mom", "cpi"])
)
data = data.drop_nulls("y")
dates = data["date"].to_numpy()
y_all = data["y"].to_numpy()
print(f"{data.height} samples {data['date'].min()} -> {data['date'].max()}, {len(FEATURES)} features, H={H}")


def months_before(d, k):
    return (pd.Timestamp(d) - pd.DateOffset(months=k)).to_datetime64()


# %% helpers
def candidates(hof: pd.DataFrame, k: int = 60) -> pd.DataFrame:
    """Pareto front + the k best expressions by penalised train fitness."""
    pen = hof.assign(score=hof.r2 - 2e-3 * hof.complexity).nlargest(k, "score")
    return pd.concat([pareto_front(hof), pen], ignore_index=True).drop_duplicates("expr").reset_index(drop=True)


def refit_predict(expr_preds_tr, y_tr, w_tr, expr_preds_te, y_lo, y_hi):
    _, a, b = linear_scaling(expr_preds_tr[:, None], y_tr, w_tr)
    return np.clip(a[0] + b[0] * expr_preds_te, y_lo, y_hi)


def weighted_r2_per_regime(y, yhat, bench, p):
    return np.array([r2_oos(y, yhat, bench, w=p), r2_oos(y, yhat, bench, w=1 - p)])


# %% walk-forward
rows, equations, regime_paths = [], [], []
t0 = time.time()
for k, test_start in enumerate(TEST_STARTS):
    test_end = TEST_STARTS[k + 1] if k + 1 < len(TEST_STARTS) else "2100-01-01"
    ts, te = np.datetime64(test_start), np.datetime64(test_end)
    tr = dates <= months_before(ts, H)
    va = tr & (dates > months_before(ts, H + args.val_months))
    itr = tr & (dates <= months_before(dates[va].min(), H))
    te_m = (dates >= ts) & (dates < te)

    Xdf = data.select(FEATURES)
    sc = MinMax().fit(Xdf.filter(pl.Series(itr)))
    Xs = sc.transform(Xdf)
    y_lo, y_hi = y_all[tr].min(), y_all[tr].max()
    mu_itr, mu_tr = y_all[itr].mean(), y_all[tr].mean()

    # regime probabilities, parameters estimated on the training window only
    probs = {
        "vol": ms_filtered_prob(data["gold_ret"].to_numpy(), tr, switching_mean=True, switching_variance=True, label_by="sigma2"),
        "infl": ms_filtered_prob(data["cpi"].to_numpy(), tr, switching_mean=True, switching_variance=True, label_by="const"),
    }
    regime_paths.append(pd.DataFrame({"date": dates[te_m], **{f"p_{r}": p[te_m] for r, p in probs.items()}}))

    preds = {"zero": np.zeros(te_m.sum()), "hist_mean": np.full(te_m.sum(), mu_tr)}

    # momentum + ridge baselines (fitted on the full training window)
    mom = data["gold_mom"].to_numpy()
    preds["momentum"] = refit_predict(mom[tr], y_all[tr], None, mom[te_m], y_lo, y_hi)
    Xn = Xdf.to_numpy()
    ss = StandardScaler().fit(Xn[tr])
    ridge = RidgeCV(alphas=np.logspace(-1, 5, 30), cv=TimeSeriesSplit(5, gap=H)).fit(ss.transform(Xn[tr]), y_all[tr])
    preds["ridge"] = np.clip(ridge.predict(ss.transform(Xn[te_m])), y_lo, y_hi)

    # --- global GP
    hof = evolve(Xs.filter(pl.Series(itr)), y_all[itr], **GP)
    cand = candidates(hof)
    P = evaluate(list(cand.expr), Xs)                                          # all dates x candidates
    P_val = np.clip(cand.a.values + cand.b.values * P[va], y_lo, y_hi)
    val_r2 = np.array([r2_oos(y_all[va], P_val[:, j], mu_itr) for j in range(len(cand))])
    cand["val_r2"] = val_r2
    best = int(np.nanargmax(val_r2))
    preds["sr_global"] = refit_predict(P[tr, best], y_all[tr], None, P[te_m, best], y_lo, y_hi)
    top = np.argsort(-np.nan_to_num(val_r2, nan=-np.inf))[:5]
    preds["sr_top5"] = np.mean([refit_predict(P[tr, j], y_all[tr], None, P[te_m, j], y_lo, y_hi) for j in top], axis=0)
    equations.append(dict(fold=test_start, model="sr_global", expr=str(cand.expr[best]),
                          raw=str(sc.to_raw(cand.expr[best])), complexity=int(cand.complexity[best]),
                          train_r2=float(cand.r2[best]), val_r2=float(val_r2[best])))

    for rname, p in probs.items():
        # robust selection: maximise the worst per-regime validation R^2 among global candidates
        worst = np.array([weighted_r2_per_regime(y_all[va], P_val[:, j], mu_itr, p[va]).min() for j in range(len(cand))])
        j = int(np.nanargmax(worst))
        preds[f"sr_robust_{rname}"] = refit_predict(P[tr, j], y_all[tr], None, P[te_m, j], y_lo, y_hi)
        equations.append(dict(fold=test_start, model=f"sr_robust_{rname}", expr=str(cand.expr[j]),
                              raw=str(sc.to_raw(cand.expr[j])), complexity=int(cand.complexity[j]),
                              train_r2=float(cand.r2[j]), val_r2=float(val_r2[j]), worst_regime_val_r2=float(worst[j])))

        # experts: one GP per regime, observations weighted by regime probability
        expert_te = []
        for side, w in (("high", p), ("low", 1 - p)):
            hof_r = evolve(Xs.filter(pl.Series(itr)), y_all[itr], w[itr], **GP)
            cand_r = candidates(hof_r)
            Pr = evaluate(list(cand_r.expr), Xs)
            Pr_val = np.clip(cand_r.a.values + cand_r.b.values * Pr[va], y_lo, y_hi)
            vr2 = np.array([r2_oos(y_all[va], Pr_val[:, i], mu_itr, w=w[va]) for i in range(len(cand_r))])
            i = int(np.nanargmax(vr2))
            expert_te.append(refit_predict(Pr[tr, i], y_all[tr], w[tr], Pr[te_m, i], y_lo, y_hi))
            equations.append(dict(fold=test_start, model=f"sr_experts_{rname}_{side}", expr=str(cand_r.expr[i]),
                                  raw=str(sc.to_raw(cand_r.expr[i])), complexity=int(cand_r.complexity[i]),
                                  train_r2=float(cand_r.r2[i]), val_r2=float(vr2[i])))
        preds[f"sr_experts_{rname}"] = p[te_m] * expert_te[0] + (1 - p[te_m]) * expert_te[1]

    for m, yhat in preds.items():
        rows.append(pd.DataFrame({"fold": test_start, "date": dates[te_m], "model": m, "y": y_all[te_m],
                                  "yhat": yhat, "train_mean": mu_tr}))
    print(f"fold {test_start}: {te_m.sum()} test months, best val expr: {cand.expr[best]}  ({time.time() - t0:.0f}s)")

oos = pd.concat(rows, ignore_index=True)
eqs = pd.DataFrame(equations)
regimes = pd.concat(regime_paths, ignore_index=True)


# %% metrics
def metrics(g: pd.DataFrame) -> pd.Series:
    y, yhat = g.y.values, g.yhat.values
    return pd.Series({
        "R2_oos_vs_mean": r2_oos(y, yhat, g.train_mean.values),
        "R2_oos_vs_zero": r2_oos(y, yhat, 0.0),
        "IC": ic(y, yhat),
        "hit_rate": hit_rate(y, yhat) if np.any(yhat != 0) else np.nan,
        "signed_ret_ann": float(np.mean(np.sign(yhat) * y) * 12 / H),
    })


overall = oos.groupby("model").apply(metrics, include_groups=False).sort_values("R2_oos_vs_mean", ascending=False)
per_fold = oos.groupby(["model", "fold"]).apply(metrics, include_groups=False)["R2_oos_vs_mean"].unstack()
per_fold = per_fold.loc[overall.index]
always_long_hit = float(np.mean(oos.query("model == 'zero'").y > 0))
print(overall.round(3))
print(per_fold.round(3))

oos.to_csv(OUT / "oos_predictions.csv", index=False)
eqs.to_csv(OUT / "equations.csv", index=False)
regimes.to_csv(OUT / "regime_probs.csv", index=False)

# %% which macro variables does SR keep picking?
import re

usage = (
    eqs.assign(var=eqs.expr.map(lambda e: sorted({re.sub(r"_(l\d|vol\d)$", "", t) for t in re.findall(r"[a-z0-9_]+_(?:l\d|vol\d)", e)})))
    .explode("var").groupby("var").fold.nunique().sort_values(ascending=False).rename("n_folds")
)

# %% plots
fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, gridspec_kw=dict(height_ratios=[2, 2, 1]))
piv = oos.pivot_table(index="date", columns="model", values="yhat")
yt = oos.query("model == 'zero'").set_index("date").y
axes[0].plot(yt.index, yt, color="0.6", lw=1, label=f"realised {H}m log return")
for m in ["sr_global", "ridge", "sr_experts_vol"]:
    axes[0].plot(piv.index, piv[m], lw=1.2, label=m)
axes[0].axhline(0, color="k", lw=0.5)
axes[0].legend(fontsize=8, ncol=4)
axes[0].set_title(f"Out-of-sample forecasts, gold {H}m forward log return")
cum = oos.assign(pnl=np.sign(oos.yhat) * oos.y / H).pivot_table(index="date", columns="model", values="pnl").cumsum()
cum["always_long"] = (yt / H).cumsum()
for m in ["always_long", "sr_global", "sr_top5", "ridge", "sr_experts_vol", "sr_robust_vol", "momentum"]:
    axes[1].plot(cum.index, cum[m], lw=1.2, label=m)
axes[1].legend(fontsize=8, ncol=4)
axes[1].set_title("Cumulative sign(forecast) x realised (per-month, overlapping, not a tradeable backtest)")
axes[2].fill_between(regimes.date, regimes.p_vol, step="mid", alpha=0.5, label="P(high-vol | t)")
axes[2].plot(regimes.date, regimes.p_infl, lw=1, color="C3", label="P(high-inflation | t)")
axes[2].legend(fontsize=8)
for s in TEST_STARTS:
    for ax in axes:
        ax.axvline(np.datetime64(s), color="k", lw=0.4, ls=":")
fig.tight_layout()
fig.savefig(OUT / "oos.png", dpi=120)

# %% full-sample Pareto front, for inspection only (not validated)
Xall = data.select(FEATURES)
sc = MinMax().fit(Xall)
front_full = pareto_front(evolve(sc.transform(Xall), y_all, **GP))

# %% report
with open(OUT / "results.md", "w") as f:
    f.write(f"# Gold {H}m forward log return: symbolic regression over lagged macro indicators\n\n")
    f.write(f"- samples: {data.height} months ({data['date'].min()} to {data['date'].max()}), {len(FEATURES)} features\n")
    n_oos = int((oos.model == "zero").sum())
    f.write(f"- GP: {GP}\n- OOS period: {TEST_STARTS[0]} onwards, {n_oos} months\n")
    f.write(f"- always-long hit rate over the OOS period: {always_long_hit:.3f}\n\n")
    f.write("## Out-of-sample metrics (all folds pooled)\n\n" + overall.round(3).to_markdown() + "\n\n")
    f.write("## OOS R² vs training mean, per test block\n\n" + per_fold.round(3).to_markdown() + "\n\n")
    f.write("## Selected expressions (scaled features in [1, 2] on the inner training window)\n\n")
    f.write(eqs[["fold", "model", "complexity", "train_r2", "val_r2", "expr"]].round(3).to_markdown(index=False) + "\n\n")
    f.write("## Variables used by selected expressions (number of folds)\n\n" + usage.to_markdown() + "\n\n")
    f.write("## Pareto front refitted on the full sample (for inspection, not validated)\n\n")
    f.write(front_full[["complexity", "r2", "expr"]].round(3).to_markdown(index=False) + "\n")
print(f"done in {time.time() - t0:.0f}s -> {OUT}")
