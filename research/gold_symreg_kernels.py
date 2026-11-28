# %% [markdown]
# # Gold, round 3: time-series kernels as plain sympy
#
# Same walk-forward as rounds 1-2, but the kernels are no longer atomic leaves: they are sympy expressions over two
# primitives, `EW(u, h)` (exponentially weighted sum) and `Lag(u, k)`, with algebraic rules (`src/kernels.py`).
# EW signature levels 1 and 2, EW Haar (a difference of two level-1 signatures) and EW quadratic variation are GP
# operators (templates), the GP can nest them, mutate inside them and learn every half-life / lag; sympy
# simplifies and shares EW nodes across the expression, and the final model is transpiled to polars.
#
# Inputs are stationary channels on the weekly grid: weekly log changes of trending series (`r_*`), levels of
# stationary series, weekly changes of market rates and spreads (`d_*`).
#
# Targets:
# - `--target monthly` (default): forward H-month change of the monthly average gold price, sampled on the last
#   Friday of each month (as in round 2);
# - `--target weekly`: forward H-week change of the weekly average gold price, every Friday. Needs daily gold
#   (`macro_data.gold_daily`: a local CSV or network access to an LBMA / stooq feed).
#
# Models: training mean, 26-week momentum, `sr_k` (kernel GP, partial R² over momentum), `sr_switch` (EM symbolic
# switching regression with kernel operators, constrained experts and gates, recurrence rule).
#
# Run: `PYTHONHASHSEED=0 uv run python research/gold_symreg_kernels.py --target monthly --horizon 3`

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
import sympy as sp
from symkit.expression import complexity as tree_complexity

from src import kernels as K
from src.macro_data import (CHANGE_CHANNELS, RETURN_CHANNELS, STATIONARY_CHANNELS, kernel_channels, month_end_rows,
                            weekly_panel, weekly_panel_daily_gold, weekly_rows)
from src.switching import fit_switching
from src.symreg import BASES, SeriesFrame, evolve_ts, fit_affine, hit_rate, ic, pareto_front, r2_oos

parser = argparse.ArgumentParser()
parser.add_argument("--target", choices=["monthly", "weekly"], default="monthly")
parser.add_argument("--horizon", type=int, default=3, help="months (monthly target) or weeks (weekly target)")
parser.add_argument("--population", type=int, default=600)
parser.add_argument("--generations", type=int, default=25)
parser.add_argument("--max-complexity", type=int, default=20)
parser.add_argument("--em-population", type=int, default=300)
parser.add_argument("--em-generations", type=int, default=15)
parser.add_argument("--em-iterations", type=int, default=3)
parser.add_argument("--seeds", type=int, default=4)
parser.add_argument("--tag", default="")
parser.add_argument("--out", default=str(ROOT / "research" / "gold_symreg_kernels"))
args, _ = parser.parse_known_args()

H, WEEKLY = args.horizon, args.target == "weekly"
UNIT = "w" if WEEKLY else "m"
OUT = pathlib.Path(args.out) / f"{args.target}_h{H}{UNIT}{args.tag}"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = tuple(range(args.seeds))
OPS = tuple(BASES) + tuple(K.operators())
GP = dict(population_size=args.population, generations=args.generations, max_complexity=args.max_complexity,
          seeds=SEEDS, bases=OPS, params=K.KernelParams())
GP_EM = dict(population_size=args.em_population, generations=args.em_generations, max_complexity=10,
             seeds=SEEDS, bases=OPS, params=K.KernelParams())
# gates: same operators without the slow ones, half-lives capped at 26 weeks (a 2-year EW is a time dummy)
GATE_GP = dict(max_complexity=7, params=K.KernelParams(h_max=26.0, lag_max=13),
               bases=tuple(BASES) + tuple(K.operators(ews=(4, 13), ews2_h=(8,), haar_h=(4, 8), qv_h=(8, 13), lags=(1, 4))))
TEST_STARTS = ["2001-01-01", "2006-01-01", "2011-01-01", "2016-01-01", "2021-01-01"]
VAL = pd.DateOffset(weeks=260) if WEEKLY else pd.DateOffset(months=60)
EMBARGO = pd.DateOffset(weeks=H) if WEEKLY else pd.DateOffset(months=H)
LEVELS = STATIONARY_CHANNELS
INCREMENTS = RETURN_CHANNELS + CHANGE_CHANNELS

# %% data
weekly = weekly_panel_daily_gold() if WEEKLY else weekly_panel()
chan = kernel_channels(weekly)
if WEEKLY:
    samples = weekly_rows(weekly, H).filter((pl.col("date") >= pl.date(1987, 1, 2)) & pl.col("y").is_not_null())
else:
    samples = month_end_rows(weekly, H).filter((pl.col("month") >= pl.date(1987, 7, 1)) & pl.col("y").is_not_null())
dates = samples["date"].to_numpy()
rows_all = samples["row"].to_numpy().astype(int)
y_all = samples["y"].to_numpy()
mom_all = chan["mom"].to_numpy()[rows_all]
wdates = chan["date"].to_numpy()
POOL = [sp.Symbol(c) for c in INCREMENTS + LEVELS]
GATE_POOL = [sp.Symbol(c) for c in INCREMENTS + ["nfci", "credit", "term", "real3m", "cpi_yoy", "epu", "gpr"]]
r_gold = sp.Symbol("r_gold")
SEED_EXPRS = [K.ews1(r_gold, h) for h in (4, 13, 26, 52)] + [K.haar(r_gold, 13)]
print(f"{args.target} target, H={H}{UNIT}: {len(y_all)} samples {dates.min()} -> {dates.max()}, "
      f"{len(POOL)} channels, {len(OPS) - len(BASES)} kernel operators")


def shift(d, off, sign=-1):
    return (pd.Timestamp(d) + sign * off).to_datetime64()


def candidates(hof: pd.DataFrame, k: int = 60) -> pd.DataFrame:
    pen = hof.assign(score=hof.r2 - 2e-3 * hof.complexity).nlargest(k, "score")
    return pd.concat([pareto_front(hof), pen], ignore_index=True).drop_duplicates("expr").reset_index(drop=True)


def select_and_predict(sf, hof, masks, clip):
    itr, va, tr, te = masks
    cand = candidates(hof)
    exprs = list(cand.expr)
    P = sf.evaluate(exprs, rows_all)
    B = mom_all[:, None]
    _, b, beta = fit_affine(P[itr], y_all[itr], base=B[itr])
    val_pred = np.clip(np.c_[np.ones(va.sum()), B[va]] @ beta + P[va] * b, *clip)
    val = np.array([r2_oos(y_all[va], val_pred[:, j], y_all[itr].mean()) for j in range(len(exprs))])
    j = int(np.nanargmax(val))
    _, b, beta = fit_affine(P[tr][:, [j]], y_all[tr], base=B[tr])
    pred = np.clip(np.c_[np.ones(te.sum()), B[te]] @ beta[:, 0] + P[te, j] * b[0], *clip)
    return pred, exprs[j], float(val[j]), float(cand.r2[j])


def describe(expr):
    nodes = K.kernel_nodes(expr)
    return dict(tree_size=tree_complexity(expr), dag_size=K.complexity(expr),
                kernels="; ".join(f"{type(n).__name__}({n.args[0]}, {n.args[1]})" for n in nodes))


# %% walk-forward
rows_out, eqs, gates = [], [], []
t0 = time.time()
for k, test_start in enumerate(TEST_STARTS):
    test_end = TEST_STARTS[k + 1] if k + 1 < len(TEST_STARTS) else "2100-01-01"
    ts, te_ = np.datetime64(test_start), np.datetime64(test_end)
    tr = dates <= shift(ts, EMBARGO)
    va = tr & (dates > shift(shift(ts, EMBARGO), VAL))
    itr = tr & (dates <= shift(dates[va].min(), EMBARGO))
    te = (dates >= ts) & (dates < te_)
    masks = (itr, va, tr, te)

    # scaling on the inner-training weeks: increments by their std (zero stays zero), levels to [1, 2]
    ref = chan.filter(pl.Series(wdates <= wdates[rows_all[itr].max()]))
    sd = {c: ref[c].std() for c in INCREMENTS}
    lo, hi = ref.select(LEVELS).min().row(0, named=True), ref.select(LEVELS).max().row(0, named=True)
    sf = SeriesFrame(chan.select(
        "date", "mom", *[(pl.col(c) / sd[c]).alias(c) for c in INCREMENTS],
        *[((pl.col(c) - lo[c]) / (hi[c] - lo[c]) + 1).alias(c) for c in LEVELS],
    ))
    clip = (y_all[tr].min(), y_all[tr].max())

    preds = {"hist_mean": np.full(te.sum(), y_all[tr].mean())}
    D = np.c_[np.ones(len(mom_all)), mom_all]
    coef, *_ = np.linalg.lstsq(D[tr], y_all[tr], rcond=None)
    preds["momentum"] = np.clip(D[te] @ coef, *clip)

    hof = evolve_ts(sf, rows_all[itr], y_all[itr], base=mom_all[itr, None], pool=POOL, seed_exprs=SEED_EXPRS, **GP)
    preds["sr_k"], expr, val, tr_r2 = select_and_predict(sf, hof, masks, clip)
    eqs.append(dict(fold=test_start, model="sr_k", expr=str(expr), train_r2=tr_r2, val_r2=val, **describe(expr)))
    print(f"[{test_start}] sr_k: {expr}  (val R2 {val:+.3f}, {time.time() - t0:.0f}s)")

    model, hist = fit_switching(
        sf, rows_all[itr], y_all[itr], mom_all[itr, None], rows_all[va], y_all[va], mom_all[va, None],
        POOL, GP_EM, gate_gp=GATE_GP, gate_pool=GATE_POOL, seed_exprs=SEED_EXPRS,
        n_iter=args.em_iterations, expert_parsimony=0.01, clip=clip,
        recurrence=dict(n_chunks=4, min_chunks=3, min_chunk_share=0.1),
        log=lambda s: print(f"[{test_start}] {s}"),
    )
    model.fit(sf, rows_all[tr], y_all[tr], mom_all[tr, None])
    preds["sr_switch"] = model.predict(sf, rows_all[te], mom_all[te, None], clip)
    z_te = model.regime(sf, rows_all[te])
    pw = model.sympy(("mom",))
    eqs.append(dict(fold=test_start, model="sr_switch", expr=str(pw), train_r2=None,
                    val_r2=max(h["val_r2"] for h in hist), **describe(pw)))
    gates.append(pd.DataFrame({"fold": test_start, "date": dates[te], "regime_1": z_te}))
    pd.DataFrame(hist).assign(fold=test_start).to_csv(OUT / f"em_history_{test_start[:4]}.csv", index=False)
    print(f"[{test_start}] sr_switch: {pw}  (test share regime 1: {z_te.mean():.2f}, {time.time() - t0:.0f}s)")

    for m, yhat in preds.items():
        rows_out.append(pd.DataFrame({"fold": test_start, "date": dates[te], "model": m, "y": y_all[te],
                                      "yhat": yhat, "train_mean": y_all[tr].mean()}))

oos = pd.concat(rows_out, ignore_index=True)
eqs = pd.DataFrame(eqs)
gates = pd.concat(gates, ignore_index=True)


# %% metrics
def metrics(g: pd.DataFrame) -> pd.Series:
    y, yhat = g.y.values, g.yhat.values
    per_year = 52 if WEEKLY else 12
    return pd.Series({
        "R2_oos_vs_mean": r2_oos(y, yhat, g.train_mean.values),
        "R2_oos_vs_zero": r2_oos(y, yhat, 0.0),
        "IC": ic(y, yhat),
        "hit_rate": hit_rate(y, yhat),
        "signed_ret_ann": float(np.mean(np.sign(yhat) * y) * per_year / H),
    })


overall = oos.groupby("model").apply(metrics, include_groups=False).sort_values("R2_oos_vs_mean", ascending=False)
per_fold = oos.groupby(["model", "fold"]).apply(metrics, include_groups=False)["R2_oos_vs_mean"].unstack().loc[overall.index]
print(overall.round(3))
print(per_fold.round(3))
oos.to_csv(OUT / "oos_predictions.csv", index=False)
eqs.to_csv(OUT / "equations.csv", index=False)
gates.to_csv(OUT / "test_regimes.csv", index=False)

# %% plot
fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
piv = oos.pivot_table(index="date", columns="model", values="yhat")
yt = oos.query("model == 'hist_mean'").set_index("date").y
axes[0].plot(yt.index, yt, color="0.6", lw=0.8, label=f"realised {H}{UNIT} log return")
for m in ["sr_k", "sr_switch", "momentum"]:
    axes[0].plot(piv.index, piv[m], lw=1.1, label=m)
g = gates.set_index("date").regime_1
axes[0].fill_between(g.index, -0.3, 0.3, where=g.values, step="mid", color="C3", alpha=0.08, label="sr_switch regime 1")
axes[0].set_ylim(-0.3, 0.3)
axes[0].axhline(0, color="k", lw=0.5)
axes[0].legend(fontsize=8, ncol=5)
axes[0].set_title(f"Out-of-sample forecasts, gold {H}{UNIT} forward log return ({args.target} target, sympy kernels)")
cum = oos.assign(pnl=np.sign(oos.yhat) * oos.y / H).pivot_table(index="date", columns="model", values="pnl").cumsum()
cum["always_long"] = (yt / H).cumsum()
for m in ["always_long", "momentum", "sr_k", "sr_switch"]:
    axes[1].plot(cum.index, cum[m], lw=1.2, label=m)
axes[1].legend(fontsize=8, ncol=4)
axes[1].set_title("Cumulative sign(forecast) x realised (overlapping, diagnostic only)")
for s in TEST_STARTS:
    for ax in axes:
        ax.axvline(np.datetime64(s), color="k", lw=0.4, ls=":")
fig.tight_layout()
fig.savefig(OUT / "oos.png", dpi=120)

# %% report
with open(OUT / "results.md", "w") as f:
    n_oos = int((oos.model == "hist_mean").sum())
    f.write(f"# Gold {H}{UNIT} forward log return, {args.target} target, kernels as sympy\n\n")
    f.write(f"- {len(y_all)} samples ({dates.min()} to {dates.max()}), {len(POOL)} channels, "
            f"{len(OPS) - len(BASES)} kernel operators\n")
    f.write(f"- GP: {({k: v for k, v in GP.items() if k not in ('bases', 'params')})}; "
            f"EM: {({k: v for k, v in GP_EM.items() if k not in ('bases', 'params')})}\n")
    f.write(f"- OOS: {TEST_STARTS[0]} onwards, {n_oos} samples, always-long hit rate {float(np.mean(yt > 0)):.3f}\n\n")
    f.write("## Out-of-sample metrics (pooled)\n\n" + overall.round(3).to_markdown() + "\n\n")
    f.write("## OOS R² vs training mean, per test block\n\n" + per_fold.round(3).to_markdown() + "\n\n")
    f.write("## Selected models\n\n`tree_size`: symkit node count; `dag_size`: distinct sub-expressions (shared EW "
            "nodes counted once), kernel parameters excluded.\n\n")
    f.write(eqs.round(3).to_markdown(index=False) + "\n")
print(f"done in {time.time() - t0:.0f}s -> {OUT}")
