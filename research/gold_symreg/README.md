# Gold vs macro: symbolic regression with symkit

Can a short `+ - * /` formula over lagged macro indicators forecast the (smoothed) change in the gold price?

**Short answer: not robustly at 3 to 6 months.** In a 2001–2026 walk-forward, no symbolic-regression variant beats the
historical-mean forecast out of sample. The only thing that does is gold's own 6-month momentum, and only just (+3.4%).
SR does keep coming back to a few inputs (CPI volatility, geopolitical risk), but the fitted relationships do not
survive from one 5-year block to the next. The regime diagnostics below explain why, and point to what regime
identification would need to deliver.

> **Conclusions across the three rounds: `../gold_symreg_conclusions.md`.**
>
> **Round 2** (`../gold_symreg_weekly/README.md`) adds weekly mixed-frequency inputs, EW-signature and wavelet
> kernels with learned parameters, gold momentum as a base regressor, and a symbolic switching regression
> (`Piecewise` with a learned gate) fitted by EM.

## Setup

| | |
|---|---|
| **Target** | `log(G[t+H]) - log(G[t])`, with `G` the monthly *average* gold price and `H` = 3 (also 6). The average price and the H-month sum both smooth the target. |
| **Inputs** | 17 macro series, made stationary and shifted by their publication lag (`src/macro_data.py`): M2 and monetary base YoY, fed funds, 3m T-bill, 10y, term spread, BAA–AAA, CPI YoY, real T-bill, WTI 3m change, S&P 500 3m change, S&P 500 / nominal GDP (valuation), USD basket 3m change, unemployment, industrial production YoY, log EPU, log GPR |
| **Terminals** | each series shifted by 0..6 months (`<name>_l<k>`), plus rolling std of its monthly changes over 3 and 6 months (`<name>_vol<w>`): 153 features |
| **Operators** | `+ - * /` only (protected division) |
| **Search** | symkit GP (`populate`, subtree mutation, crossover with Pareto donors), 4 seeds × 1000 individuals × 40 generations, max complexity 15, linear-scaled fitness (`corr(f, y)^2`), features min-max scaled to [1, 2] on the training window |
| **Protocol** | expanding walk-forward, 5-year test blocks from 2001. Training targets end `H` months before the test block (embargo). The last 60 training months are an embargoed validation block that picks one expression from the hall of fame; its affine coefficients are then refitted on the full training window. Forecasts are clipped to the training range. |
| **Baselines** | zero (random walk), training mean, momentum (affine on the past `H`-month return), ridge on the same 153 features (penalty chosen by time-series CV with a gap) |

Data comes from FRED, `datasets/gold-prices` and `datasets/s-and-p-500` (GitHub mirrors), policyuncertainty.com (EPU)
and matteoiacoviello.com (GPR). There are 487 monthly samples, 1986-01 to 2026-07.

## Results, H = 3 months (`h3/`)

Pooled out-of-sample metrics, 2001-01 to 2026-07 (307 months). `R2_oos_vs_mean` is the Campbell–Thompson R² against
the training-mean forecast. `signed_ret_ann` is `mean(sign(forecast) × realised) × 12/H`; always-long earns 0.11 on
this scale and is right 64% of the time.

| model           |   R2_oos_vs_mean |   R2_oos_vs_zero |     IC |   hit_rate |   signed_ret_ann |
|:----------------|-----------------:|-----------------:|-------:|-----------:|-----------------:|
| ridge           |            0.009 |            0.039 | -0.006 |      0.599 |            0.077 |
| hist_mean       |            0     |            0.03  | -0.146 |      0.557 |            0.051 |
| momentum        |           -0.028 |            0.002 | -0.102 |      0.521 |            0.027 |
| zero            |           -0.031 |            0     |  0     |    nan     |            0     |
| sr_global       |           -0.085 |           -0.053 |  0.054 |      0.521 |            0.014 |
| sr_robust_vol   |           -0.085 |           -0.053 |  0.054 |      0.521 |            0.014 |
| sr_top5         |           -0.097 |           -0.064 |  0.095 |      0.596 |            0.059 |
| sr_robust_infl  |           -0.105 |           -0.072 |  0.008 |      0.554 |            0.044 |
| sr_experts_vol  |           -0.105 |           -0.072 |  0.005 |      0.577 |            0.05  |
| sr_experts_infl |           -0.741 |           -0.69  | -0     |      0.511 |            0.007 |

Per-block results, all selected equations and the forecast plot are in `h3/results.md`, `h3/equations.csv` and
`h3/oos.png`.

![h3](h3/oos.png)

What the selected expressions show:

- The selected global expressions have in-sample linear-scaled R² of 0.09–0.21 (the full Pareto fronts reach about
  0.3), and the regime experts reach up to 0.8. Validation R² is negative in 3 of 5 blocks and test R² in 4 of 5. The
  search finds structure in ~160 effective observations (overlapping 3m targets) that does not carry forward.
- The validation step usually picks very short expressions: `oil_l3`, `cpi_vol6`, `cpi_vol6*gpr_l2` (chosen in 2 of 5
  blocks). CPI volatility and geopolitical risk are the most recurrent inputs. They are worth a closer look, but
  their fitted coefficient is not stable across blocks.
- Ridge only matches the mean forecast because time-series CV shrinks it almost to a constant.

## Results, H = 6 months (`h6/`)

Pooled out-of-sample metrics, 2001-01 to 2026-04 (304 months). Always-long earns 0.11 on the `signed_ret_ann` scale
and is right 70% of the time.

| model           |   R2_oos_vs_mean |   R2_oos_vs_zero |     IC |   hit_rate |   signed_ret_ann |
|:----------------|-----------------:|-----------------:|-------:|-----------:|-----------------:|
| momentum        |            0.034 |            0.077 | -0.098 |      0.546 |            0.048 |
| hist_mean       |            0     |            0.044 | -0.214 |      0.556 |            0.047 |
| ridge           |           -0.011 |            0.033 | -0.046 |      0.549 |            0.043 |
| zero            |           -0.046 |            0     |  0     |    nan     |            0     |
| sr_robust_vol   |           -0.102 |           -0.053 |  0.006 |      0.507 |            0.031 |
| sr_experts_vol  |           -0.139 |           -0.088 | -0.077 |      0.562 |            0.052 |
| sr_top5         |           -0.355 |           -0.295 |  0.169 |      0.52  |            0.022 |
| sr_experts_infl |           -0.374 |           -0.313 |  0.118 |      0.53  |            0.028 |
| sr_robust_infl  |           -0.467 |           -0.402 |  0.089 |      0.493 |            0.011 |
| sr_global       |           -0.495 |           -0.429 |  0.103 |      0.507 |            0.008 |

- CPI volatility (`cpi_vol3` or `cpi_vol6`, alone or times GPR) is again in the selected global expression in
  4 of 5 blocks.
- Plain validation selection fails badly in two blocks: 2001 (−1.09) and 2021 (−0.83, with a complexity-15
  expression). There, **worst-regime selection (`sr_robust_vol`) is clearly better: −0.22 and −0.04.** Pooled, it
  scores −10% against −50% for `sr_global`. This is the one result here in favour of the invariance idea, even though
  it is still below the mean forecast.
- Gold's own 6-month momentum is positive in 4 of 5 blocks, but small.

Details are in `h6/results.md`, `h6/equations.csv` and `h6/oos.png`.

## Regimes: what was tried, and what the data says

Two regime definitions, both 2-state Markov-switching models fitted on the training window only. Out of sample they
are run as a filter (`P(regime_t | data up to t)`), never smoothed (`src/regimes.py`):

- `vol`: gold monthly returns, switching mean and variance (calm vs turbulent),
- `infl`: published CPI YoY, switching mean and variance (low vs high inflation).

They guided SR in two ways:

1. **Experts** (`sr_experts_*`): one GP per regime, with each sample weighted by its regime probability. The forecast
   is `p·f_high + (1-p)·f_low`. The weighted fitness is the same linear-scaled R², so `evolve(X, y, w)` works for any
   soft partition of the sample.
2. **Robust selection** (`sr_robust_*`): a single global search, but the expression kept is the one with the best
   *worst-regime* validation R², rather than the best pooled R².

Neither helped:

- The inflation experts failed badly (−74%). High-inflation months are rare in every training window, so the "high"
  expert is fitted on a handful of effective observations. From 2021 the filter then sits in the high-inflation
  regime, and that overfitted expert drives every forecast.
- Robust selection picked the same expression as the global search in 5 of 5 blocks for `vol` and 3 of 5 for
  `infl`. A 60-month validation block rarely contains enough of both regimes to rank candidates.
- The `vol` regime flickers month to month (bottom panel of `h3/oos.png`), so it is closer to noise than to a state.

**Are the macro→gold relationships even changing?** `research/gold_regime_diagnostics.py` computes the rolling
60-month correlation of each driver with the 3m forward return (`rolling_corr.png`, `rolling_corr.md`). Every
driver swings between about −0.5 and +0.5. For example, real T-bill rates have been strongly *positively* correlated
with forward gold returns since 2022, against the textbook sign. However, the script also simulates the same
statistic for an *independent* AR(1) regressor with the driver's persistence. Overlapping 3m targets leave about 20
independent points per window, and persistent regressors (AR(1) ≈ 0.9–0.98) inflate the spread further. Under no
relationship at all, |corr| reaches about 0.5 in the median path, and the observed correlations are outside the
null 95% band only 3–10% of the time (5% expected by chance).

![rolling](rolling_corr.png)

So, at monthly frequency, the variation in single-driver relationships cannot be told apart from noise. Any regime
method that looks for "when the mapping changed" must pool information across drivers and across time, or it will
chase noise.

### Ways forward on regime identification for SR

1. **Estimate regimes and equations jointly, instead of regimes first.** This is a *symbolic switching regression*
   fitted by EM:
   - E-step: a Hamilton filter whose emission mean in regime k is the current equation `a_k + b_k·f_k(X)`,
   - M-step: a weighted symkit GP per regime, which is exactly `evolve(X, y, w=responsibilities)`.

   The regimes are then defined as "where a different equation fits", which is what SR needs. To stay out of the
   noise found above, it needs strong priors: 2 regimes, high persistence (fixed or tightly bounded transition
   probabilities), and a minimum effective sample per regime.
2. **Use invariance in the fitness, not just in selection.** At 6 months, worst-regime selection already beat
   pooled selection (−10% vs −50%); pushing the same criterion into the search itself is the natural next step.
   Score each candidate by its worst R² across environments (regimes, or simply 5-year blocks of the training
   window), or penalise disagreement in the per-block linear-scaling slope `b`. This is the invariant-causal-prediction idea: keep equations that hold in every regime.
   With linear scaling, computing per-block `b` costs one extra matrix product per generation.
3. **Get more independent information per regime.** About 160 independent 3-month observations since 1986, spread
   over 153 candidate terminals, is the binding constraint, and splitting by regime halves it. Options are a
   theory-led shortlist of drivers (real rates, USD, inflation surprises, central-bank buying, ETF flows); weekly data
   for the regime filter (regimes found at weekly frequency, the equation fitted on monthly data); and more
   "environments" for the invariance test (gold priced in EUR, JPY or CHF, silver).

## symkit: what had to change (upstream candidates)

`src/symreg.py` uses symkit's GP primitives unchanged, apart from one runtime patch, and replaces the evaluation layer:

- `population.add_in` returns right after inspecting the first `Pow` node, so *every* expression containing a power
  is rejected (including `x*x` and divisions sympy rewrites as `x*y**-1`). It is patched to reject non-integer
  exponents only.
- `core.sympy_to_polars` and `SymbolicRegression` target polars 0.12 (`select_at_idx`, `DataFrame(columns=...)`,
  `pl.Expr.add` called with n-ary sympy args). They are replaced by `to_polars`, which evaluates the whole population
  in one lazy query so polars eliminates common subexpressions. Two operator tests, the estimator tests and the
  sklearn checks fail on polars 1.x.
- Raw R² fitness is scale-dependent, and there is no constant optimisation. It is replaced by linear scaling
  (`a + b·f`), so the search only has to find the shape.
- `random_expr_grow` builds nodes with `type(op)(...)`. Since `x - y` is a sympy `Add`, grown trees never contain a
  direct subtraction; only `random_expr_full` and mutations do.
- The `pyproject.toml` build requirements pin `polars==0.12.5`.

## Caveats

- FRED serves the latest data vintage, so M2, industrial production, unemployment and GDP include later revisions.
  ALFRED vintages would remove this.
- Monthly *average* prices induce some autocorrelation in returns (the Working effect). This helps any forecaster a
  little but is not tradeable as is. The sign-based return column is a diagnostic, not a backtest.
- PySR was not used: its Julia package downloads go through `storage.julialang.net`, which this environment does not
  allow.

## Reproduce

```bash
uv sync
uv run python research/gold_symreg.py --horizon 3        # ~10 min on 4 cores; writes research/gold_symreg/h3/
uv run python research/gold_symreg.py --horizon 6
uv run python research/gold_regime_diagnostics.py
uv run python -m src.test_symreg                          # engine + regime filter sanity checks
```
