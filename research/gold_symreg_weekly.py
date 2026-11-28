# %% [markdown]
# # Gold, round 2: weekly kernels, momentum base and symbolic switching regression
#
# Same target as `gold_symreg.py` (forward H-month log change of the monthly average gold price) but:
#
# - **mixed frequency**: 19 channels on a weekly (Friday) grid: daily market data (bills, 10y, credit spread, WTI,
#   Nasdaq, USD basket), weekly NFCI and jobless claims, monthly macro and gold as-of their release. The model is
#   scored on the last Friday of each month, where the gold average of that month is not known yet.
# - **time-series kernels as leaves with learnt parameters** (`src/ts_leaves.py`): exponentially weighted signature
#   levels 1 and 2 (`ews1`, `ews2`, half-life), causal Haar wavelet (`haar`, scale), `vol` (window), `lag`. The GP
#   learns the parameters (mutation + memetic local search). Trending channels only enter through kernels.
# - **gold momentum**: as a channel (`ews1__gold__h` is EW momentum with a learnt half-life, seeded in the initial
#   population) and as a fixed *base regressor*: fitness is the partial R² over 26-week momentum, so SR only gets
#   credit for what it adds to it.
# - **symbolic switching regression** fitted by EM (`src/switching.py`):
#   `Piecewise((a1 + c1·mom + b1·f1, g > tau), (a2 + c2·mom + b2·f2, True))` with the gate `g` learnt by SR.
#
# Same walk-forward as round 1: 5-year test blocks from 2001, H-month embargo, last 60 training months for
# validation, coefficients refitted on the full training window, forecasts clipped to the training range.
#
# Run: `uv run python research/gold_symreg_weekly.py --horizon 3`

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

from src import ts_leaves as tl
from src.macro_data import PATH_CHANNELS, STATIONARY_CHANNELS, month_end_rows, weekly_panel
from src.switching import fit_switching
from src.symreg import LeafFrame, evolve_ts, fit_affine, hit_rate, ic, pareto_front, r2_oos

parser = argparse.ArgumentParser()
parser.add_argument("--horizon", type=int, default=3)
parser.add_argument("--population", type=int, default=800)
parser.add_argument("--generations", type=int, default=30)
parser.add_argument("--em-population", type=int, default=400)
parser.add_argument("--em-generations", type=int, default=20)
parser.add_argument("--em-iterations", type=int, default=3)
parser.add_argument("--em-max-complexity", type=int, default=12)
parser.add_argument("--gate-max-complexity", type=int, default=9)
parser.add_argument("--expert-parsimony", type=float, default=4e-3)
parser.add_argument("--recurrence", action="store_true",
                    help="gates must recur: both regimes in >= 3 of 4 chunks of the training window")
parser.add_argument("--tag", default="", help="suffix of the output folder, e.g. '_constrained'")
parser.add_argument("--seeds", type=int, default=4)
parser.add_argument("--val-months", type=int, default=60)
parser.add_argument("--out", default=str(ROOT / "research" / "gold_symreg_weekly"))
args, _ = parser.parse_known_args()

H = args.horizon
OUT = pathlib.Path(args.out) / f"h{H}{args.tag}"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = tuple(range(args.seeds))
GP = dict(population_size=args.population, generations=args.generations, max_complexity=15, seeds=SEEDS)
GP_EM = dict(population_size=args.em_population, generations=args.em_generations, max_complexity=args.em_max_complexity,
             seeds=SEEDS)
TEST_STARTS = ["2001-01-01", "2006-01-01", "2011-01-01", "2016-01-01", "2021-01-01"]
CHANNELS = PATH_CHANNELS + STATIONARY_CHANNELS

# %% data
weekly = weekly_panel()
me = month_end_rows(weekly, H).filter((pl.col("month") >= pl.date(1987, 7, 1)) & pl.col("y").is_not_null())
months = me["month"].to_numpy()
rows_all = me["row"].to_numpy().astype(int)
y_all = me["y"].to_numpy()
mom_all = weekly["mom"].to_numpy()[rows_all]
wdates = weekly["date"].to_numpy()
POOL = tl.pool(PATH_CHANNELS, STATIONARY_CHANNELS, anchor="gold")
GATE_POOL = [s for s in POOL if (tl.is_leaf(s) and tl.parse(s)[0] in ("ews1", "ews2", "haar", "vol"))
             or s.name in ("nfci", "credit", "term", "real3m", "cpi_yoy")]
SEED_EXPRS = [tl.leaf("ews1", ("gold",), h) for h in (4, 13, 26, 52)] + [tl.leaf("haar", ("gold",), s) for s in (4, 13)]
print(f"{len(y_all)} monthly samples {months.min()} -> {months.max()}, weekly grid {weekly.height} rows, "
      f"{len(CHANNELS)} channels, {len(POOL)} initial terminals ({len(GATE_POOL)} for gates), H={H}")


def months_before(d, k):
    return (pd.Timestamp(d) - pd.DateOffset(months=k)).to_datetime64()


def candidates(hof: pd.DataFrame, k: int = 60) -> pd.DataFrame:
    pen = hof.assign(score=hof.r2 - 2e-3 * hof.complexity).nlargest(k, "score")
    return pd.concat([pareto_front(hof), pen], ignore_index=True).drop_duplicates("expr").reset_index(drop=True)


def design(base):
    return np.c_[np.ones(len(base)), base] if base is not None else None


def select_and_predict(lf, hof, base_on, masks, clip):
    """Pick the expression with the best validation R² (coefs fitted on inner-train), refit on train, predict test."""
    itr, va, tr, te = masks
    cand = candidates(hof)
    exprs = list(cand.expr)
    P = lf.evaluate(exprs, rows_all)
    B = mom_all[:, None] if base_on else None
    _, b, beta = fit_affine(P[itr], y_all[itr], base=None if B is None else B[itr])
    Dva = np.c_[np.ones(va.sum()), B[va]] if base_on else np.ones((va.sum(), 1))
    val_pred = np.clip(Dva @ beta + P[va] * b, *clip)
    val = np.array([r2_oos(y_all[va], val_pred[:, j], y_all[itr].mean()) for j in range(len(exprs))])
    j = int(np.nanargmax(val))
    _, b, beta = fit_affine(P[tr][:, [j]], y_all[tr], base=None if B is None else B[tr])
    Dte = np.c_[np.ones(te.sum()), B[te]] if base_on else np.ones((te.sum(), 1))
    pred = np.clip(Dte @ beta[:, 0] + P[te, j] * b[0], *clip)
    return pred, exprs[j], float(val[j]), float(cand.r2[j]), int(cand.complexity[j])


# %% walk-forward
rows_out, eqs, gates = [], [], []
t0 = time.time()
for k, test_start in enumerate(TEST_STARTS):
    test_end = TEST_STARTS[k + 1] if k + 1 < len(TEST_STARTS) else "2100-01-01"
    ts, te_ = np.datetime64(test_start), np.datetime64(test_end)
    tr = months <= months_before(ts, H)
    va = tr & (months > months_before(ts, H + args.val_months))
    itr = tr & (months <= months_before(months[va].min(), H))
    te = (months >= ts) & (months < te_)
    masks = (itr, va, tr, te)

    # channels scaled to [1, 2] on the inner-training weeks; leaves normalised on the same weeks
    norm = wdates <= wdates[rows_all[itr].max()]
    lo = weekly.filter(pl.Series(norm)).select(CHANNELS).min().row(0, named=True)
    hi = weekly.filter(pl.Series(norm)).select(CHANNELS).max().row(0, named=True)
    frame = weekly.select("date", "mom", *[((pl.col(c) - lo[c]) / (hi[c] - lo[c]) + 1).alias(c) for c in CHANNELS])
    lf = LeafFrame(frame, norm)
    clip = (y_all[tr].min(), y_all[tr].max())

    preds = {"hist_mean": np.full(te.sum(), y_all[tr].mean())}
    D = design(mom_all)
    coef, *_ = np.linalg.lstsq(D[tr], y_all[tr], rcond=None)
    preds["momentum"] = np.clip(D[te] @ coef, *clip)

    for name, base_on in (("sr_ts_nobase", False), ("sr_ts", True)):
        hof = evolve_ts(lf, rows_all[itr], y_all[itr], base=mom_all[itr, None] if base_on else None,
                        pool=POOL, seed_exprs=SEED_EXPRS, **GP)
        preds[name], expr, val, tr_r2, cplx = select_and_predict(lf, hof, base_on, masks, clip)
        eqs.append(dict(fold=test_start, model=name, expr=str(expr), complexity=cplx, train_r2=tr_r2, val_r2=val,
                        leaves=[s.name for s in tl.leaves_of(expr)]))
        print(f"[{test_start}] {name}: {expr}  (val R2 {val:+.3f}, {time.time() - t0:.0f}s)")

    model, hist = fit_switching(
        lf, rows_all[itr], y_all[itr], mom_all[itr, None], rows_all[va], y_all[va], mom_all[va, None],
        POOL, GP_EM, gate_gp=dict(max_complexity=args.gate_max_complexity), gate_pool=GATE_POOL,
        seed_exprs=SEED_EXPRS, n_iter=args.em_iterations, expert_parsimony=args.expert_parsimony, clip=clip,
        recurrence=dict(n_chunks=4, min_chunks=3, min_chunk_share=0.1) if args.recurrence else None,
        log=lambda s: print(f"[{test_start}] {s}"),
    )
    model.fit(lf, rows_all[tr], y_all[tr], mom_all[tr, None])
    preds["sr_switch"] = model.predict(lf, rows_all[te], mom_all[te, None], clip)
    z_te = model.regime(lf, rows_all[te])
    best_it = max(hist, key=lambda h: h["val_r2"])
    eqs.append(dict(fold=test_start, model="sr_switch", expr=str(model.sympy(("mom",))),
                    complexity=None, train_r2=None, val_r2=best_it["val_r2"],
                    leaves=[s.name for s in tl.leaves_of(model.sympy(("mom",)))]))
    gates.append(pd.DataFrame({"fold": test_start, "month": months[te], "regime_1": z_te}))
    pd.DataFrame(hist).assign(fold=test_start).to_csv(OUT / f"em_history_{test_start[:4]}.csv", index=False)
    print(f"[{test_start}] sr_switch: {model.sympy(('mom',))}  (test share regime 1: {z_te.mean():.2f}, {time.time() - t0:.0f}s)")

    for m, yhat in preds.items():
        rows_out.append(pd.DataFrame({"fold": test_start, "month": months[te], "model": m, "y": y_all[te],
                                      "yhat": yhat, "train_mean": y_all[tr].mean()}))

oos = pd.concat(rows_out, ignore_index=True)
eqs = pd.DataFrame(eqs)
gates = pd.concat(gates, ignore_index=True)


# %% metrics
def metrics(g: pd.DataFrame) -> pd.Series:
    y, yhat = g.y.values, g.yhat.values
    return pd.Series({
        "R2_oos_vs_mean": r2_oos(y, yhat, g.train_mean.values),
        "R2_oos_vs_zero": r2_oos(y, yhat, 0.0),
        "IC": ic(y, yhat),
        "hit_rate": hit_rate(y, yhat),
        "signed_ret_ann": float(np.mean(np.sign(yhat) * y) * 12 / H),
    })


overall = oos.groupby("model").apply(metrics, include_groups=False).sort_values("R2_oos_vs_mean", ascending=False)
per_fold = oos.groupby(["model", "fold"]).apply(metrics, include_groups=False)["R2_oos_vs_mean"].unstack().loc[overall.index]
print(overall.round(3))
print(per_fold.round(3))
oos.to_csv(OUT / "oos_predictions.csv", index=False)
eqs.to_csv(OUT / "equations.csv", index=False)
gates.to_csv(OUT / "test_regimes.csv", index=False)

# learnt kernel parameters in the selected expressions
kern = pd.DataFrame([
    dict(fold=r.fold, model=r.model, kernel=k, channels=",".join(ch), param=p)
    for _, r in eqs.iterrows() for (k, ch, p) in map(tl.parse, r.leaves)
])
eqs = eqs.drop(columns="leaves")
kern.to_csv(OUT / "kernels.csv", index=False)

# %% plot
fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
piv = oos.pivot_table(index="month", columns="model", values="yhat")
yt = oos.query("model == 'hist_mean'").set_index("month").y
axes[0].plot(yt.index, yt, color="0.6", lw=1, label=f"realised {H}m log return")
for m in ["sr_ts", "sr_switch", "momentum"]:
    axes[0].plot(piv.index, piv[m], lw=1.2, label=m)
g = gates.set_index("month").regime_1
axes[0].fill_between(g.index, -0.25, 0.25, where=g.values, step="mid", color="C3", alpha=0.08, label="sr_switch regime 1")
axes[0].set_ylim(-0.25, 0.25)
axes[0].axhline(0, color="k", lw=0.5)
axes[0].legend(fontsize=8, ncol=5)
axes[0].set_title(f"Out-of-sample forecasts, gold {H}m forward log return (weekly kernels)")
cum = oos.assign(pnl=np.sign(oos.yhat) * oos.y / H).pivot_table(index="month", columns="model", values="pnl").cumsum()
cum["always_long"] = (yt / H).cumsum()
for m in ["always_long", "momentum", "sr_ts_nobase", "sr_ts", "sr_switch"]:
    axes[1].plot(cum.index, cum[m], lw=1.2, label=m)
axes[1].legend(fontsize=8, ncol=5)
axes[1].set_title("Cumulative sign(forecast) x realised (overlapping, diagnostic only)")
for s in TEST_STARTS:
    for ax in axes:
        ax.axvline(np.datetime64(s), color="k", lw=0.4, ls=":")
fig.tight_layout()
fig.savefig(OUT / "oos.png", dpi=120)

# %% report
with open(OUT / "results.md", "w") as f:
    n_oos = int((oos.model == "hist_mean").sum())
    f.write(f"# Gold {H}m forward log return: weekly kernels, momentum base, symbolic switching regression\n\n")
    f.write(f"- {len(y_all)} monthly samples ({months.min()} to {months.max()}), weekly grid of {weekly.height} Fridays, "
            f"{len(CHANNELS)} channels, {len(POOL)} initial terminals\n")
    f.write(f"- GP: {GP}; EM: {GP_EM}, {args.em_iterations} iterations, gate max complexity "
            f"{args.gate_max_complexity}, expert parsimony {args.expert_parsimony}, recurrence {args.recurrence}\n- OOS: {TEST_STARTS[0]} onwards, {n_oos} months, "
            f"always-long hit rate {float(np.mean(yt > 0)):.3f}\n\n")
    f.write("## Out-of-sample metrics (pooled)\n\n" + overall.round(3).to_markdown() + "\n\n")
    f.write("## OOS R² vs training mean, per test block\n\n" + per_fold.round(3).to_markdown() + "\n\n")
    f.write("## Selected models\n\n" + eqs.round(3).to_markdown(index=False) + "\n\n")
    if len(kern):
        f.write("## Learnt kernel parameters in the selected models\n\n" + kern.to_markdown(index=False) + "\n")
print(f"done in {time.time() - t0:.0f}s -> {OUT}")
