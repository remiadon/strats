# Gold × macro symbolic regression: conclusions

Three rounds of symbolic regression (symkit GP, `+ − × /`) tried to forecast the smoothed forward change of the gold
price from macro indicators. All rounds used the same honest protocol:

- walk-forward test blocks of 5 years from 2001;
- an embargo matching the target horizon;
- validation on the last 60 training months;
- every input lagged to its publication date.

| round | what was searched | details |
|---|---|---|
| 1 | 17 monthly macro series × lags 0–6, plus 3- and 6-month vol; Markov-switching regimes | `gold_symreg/` |
| 2 | weekly mixed-frequency channels; EW-signature / Haar / vol / lag kernels as leaves with learned parameters; momentum base; EM switching regression with a symbolic `Piecewise` gate | `gold_symreg_weekly/` |
| 3 | the same kernels as plain sympy algebra (`EW`, `Lag`), nestable and simplifiable | `gold_symreg_kernels/` |

## 1. There is no robust macro signal for gold at 3 to 6 months

Out-of-sample R² against the historical-mean forecast, 2001–2026:

| | 3 months | 6 months |
|---|---:|---:|
| gold's own momentum | −3% to −0.6% | **+2.5% to +3.4%** (positive in 4 of 5 blocks) |
| best linear model on the same inputs (ridge) | +0.9% | −1% |
| global SR (rounds 1 / 2 / 3) | −8.5% / −10% / −20% | −50% / −13% / n.a. |
| SR with regimes (EM switching, best variant) | −13% | −28% |

- **No symbolic-regression variant beats the historical mean.** Neither does anything else, except gold's own
  6-month momentum, and only marginally.
- **In-sample fits are not small.** Partial R² is 0.1–0.3 over momentum, and up to 0.8 inside a regime. They are
  overfits: with overlapping 3-month targets there are only about 160 independent observations since 1986,
  against hundreds of candidate terminals and kernels.
- **More expressiveness made things worse:** −8.5%, then −10%, then −20% as the search space grew. The binding
  constraint is information, not expressiveness.
- **The 2011–15 block breaks every SR model** (−0.3 to −0.96). Trained on the 2001–2011 bull market, every model
  kept forecasting gains through the 2013 crash.

## 2. Regimes: what we learned

- **A single driver's relationship with gold cannot be shown to change.** Rolling 5-year correlations swing
  between about −0.5 and +0.5, e.g. real rates are positively correlated with forward gold returns since 2022. But
  a regressor with *no* link to gold swings just as much, given persistent inputs and overlapping targets: observed
  correlations leave the null 95% band only 3–10% of the time (5% by chance).
- **The EM symbolic switching regression works on planted data but never on gold.** It recovers a planted
  `Piecewise((2a, g > 1.4), (−2b, True))` almost exactly. On gold, its validation R² was negative in all 60 EM
  iterations of round 2.
- **Unconstrained gates turn into time dummies.** They gravitate to slow variables (2-year EW signatures, rate
  levels) that split the sample into "before" and "after", then stay in one regime for whole test blocks. Two
  constraints help:
  - *regimes must recur*: both sides of the gate in at least 3 of 4 chunks of the training window;
  - *gates must be fast*: half-lives of at most 26 weeks.

  Even with both, levels that drift over decades (real rate, NFCI) still stall gates, so gates should be built from
  increments only.
- **The one encouraging result is invariance.** Choosing the expression with the best *worst-regime* validation fit
  beat pooled selection at 6 months (−10% vs −50%). Regimes are more useful as a *robustness criterion* (keep
  equations that hold in every regime) than as a switch between separately fitted experts, which get too few
  observations.

## 3. Variables that kept coming back

These are worth a theory-led, small model rather than a wide search:

- inflation volatility (`cpi_vol6`, `vol__cpi_yoy__13`): selected or used as a gate in rounds 1 and 2;
- geopolitical risk (GPR), often multiplied by inflation volatility;
- USD momentum at 2–4 months (Haar or EW, about 15 weeks);
- real rates, with an unstable sign;
- gold's own momentum, with an EW half-life of about 9 weeks when learned.

## 4. Tools built along the way (reusable)

- `src/macro_data.py`:
  - monthly and weekly (Friday) macro panels from FRED, EPU, GPR and gold, with publication lags and as-of
    release dates;
  - a daily-gold loader and a weekly target, ready for a data source.
- `src/symreg.py`, a modern evaluation layer over symkit's GP:
  - a polars ≥ 1 transpiler and linear-scaling or partial-R² fitness (Frisch–Waugh base regressors);
  - sample weights, `Piecewise` support, and parameter learning (mutation plus memetic search).
- `src/kernels.py`: EW signature levels 1 and 2, EW Haar and EW quadratic variation as sympy algebra. They match
  `signatures.ew_signature` to 1e-9 and simplify symbolically, including the shuffle identity.
- `src/switching.py`: symbolic switching regression fitted by EM, with a learned gate, threshold scan and recurrence
  rule.
- `src/regimes.py`: causal Markov-switching filter, with parameters fitted on training data only.
- symkit fixes, applied as runtime patches in `src/symreg.py` and candidates for upstream:
  - `add_in` rejected every expression containing a power;
  - `random_expr_grow` never produced subtraction and broke template operators;
  - crossover through `subs` can recurse forever (replaced by `xreplace`);
  - set-based populations depend on the process hash seed, so use `PYTHONHASHSEED=0`;
  - the evaluator and sklearn wrapper do not work on polars ≥ 1.

## 5. If this is picked up again

1. **More independent data, not more search:** daily gold for the weekly target (`data/gold_daily.csv`), or more
   "environments" for invariance (gold in EUR, JPY or CHF, silver).
2. **A smaller hypothesis space:** 5–10 theory-led channels, kernel half-lives fixed to a few values, max
   complexity around 7.
3. **Invariance inside the fitness:** score each candidate by its worst R² across regimes or 5-year blocks of the
   training window, instead of using regimes to fit separate experts.
4. **If regimes switch at all, share structure:** one expression with regime-specific coefficients, gates built from
   increments only.

## Caveats

- FRED serves the latest data vintage, so M2, industrial production, unemployment and GDP include revisions.
- Monthly *average* gold prices add some autocorrelation to returns (the Working effect). The sign-based return
  columns are diagnostics, not a backtest.
- The 6-month run of round 3 was stopped before completion.
