# Gold, round 2: weekly kernels with learned parameters, momentum, and EM symbolic switching regression

This round follows up on round 1 (`../gold_symreg/README.md`). It keeps the same target (forward H-month log change
of the monthly average gold price), the same walk-forward protocol (5-year test blocks from 2001, H-month embargo,
60-month validation, refit on the full training window) and the same `+ - * /` symkit GP. On top of that it adds:

| idea | implementation |
|---|---|
| **weekly resolution, mixed frequencies** | 19 channels on a Friday grid (`weekly_panel` in `src/macro_data.py`). Daily FRED market data: T-bill, 10y, BAA–10y spread, WTI, Nasdaq, USD basket. Weekly NFCI and jobless claims, from the Friday after their release. Monthly macro and the gold average, from the month in which they are published. The model is scored on the last Friday of each month, before that month's gold average is known. |
| **time-series kernels whose parameters SR learns** | `src/ts_leaves.py`: EW signature level 1 (`ews1`, half-life), level 2 (`ews2`, half-life, i.e. EW lead-lag between two channels, built on `signatures.ew_signature`), causal Haar wavelet (`haar`, scale), `vol` (window), `lag`. Each kernel is a sympy Symbol leaf such as `ews1__gold__13`, so symkit's crossover and mutation never break one. Parameters are learned by log-normal mutation plus a memetic coordinate search on the 8 best individuals of every generation; better parameters then become terminals. Trending channels (log prices, M2, CPI, IP, claims) only enter through increment kernels. |
| **gold momentum** | as a channel (`ews1__gold__h` is EW momentum with a learned half-life, seeded in the initial population) and as a fixed **base regressor**. With the base, fitness is the partial R² over 26-week momentum (`fit_affine`, Frisch–Waugh), so SR only gets credit for what it adds to it. |
| **regime switch inside sympy, fitted by EM** | `src/switching.py`: `Piecewise((a1 + c1·mom + b1·f1, g > tau), (a2 + c2·mom + b2·f2, True))`. The gate `g` is a symbolic expression of observables at t, so it works out of sample with no filtering lag. A Hamilton filter on y would learn the regime H months late, since y is a forward return. EM alternates three steps: weighted GP per expert; an E-step labelling which expert explains each month better, weighted by how much it wins; and a gate GP on those labels followed by a threshold scan. The whole model exports as a sympy `Piecewise`, and `to_polars` evaluates it. |

The new pieces are checked on synthetic data in `src/test_symreg.py`:

- From a pool with half-lives {4, 13, 52}, `evolve_ts` finds a planted EW-signature half-life of 20 (it returns `ews1__x__19.7 + ews1__x__20.3`).
- `fit_switching` recovers a planted `Piecewise((2a, g > 1.4), (−2b, True))` as `Piecewise((1.98a, g > 1.399), (−2.02b, True))`.

## Results

Pooled out-of-sample R² against the training-mean forecast, 2001 to 2026. "Constrained" caps EM experts at
complexity 7 with stronger parsimony, caps gates at complexity 5, and adds the recurrence rule described under
"What the gates learned". `sr_ts` and `sr_ts_nobase` use identical settings in both runs; their differences between
runs are pure run-to-run variance (see Caveats).

| model | 3m | 3m, constrained run | 6m | 6m, constrained run |
|---|---:|---:|---:|---:|
| hist_mean | 0 | 0 | 0 | 0 |
| momentum (26w, linear) | −0.6% | −0.6% | **+2.5%** | **+2.5%** |
| sr_ts_nobase (kernels, no momentum base) | −32.8% | −9.9% | −22.1% | −9.3% |
| sr_ts (kernels, partial R² over momentum) | −10.1% | −10.0% | −13.0% | −17.5% |
| sr_switch (EM Piecewise) | −23.7% | −12.8% | −28.6% | −28.4% |

Per-block results are in `h*/results.md`; the selected models (including the full `Piecewise`), the learned kernel
parameters (`kernels.csv`), the EM iterations (`em_history_*.csv`) and the out-of-sample regimes (`test_regimes.csv`)
are in each folder.

![h3](h3_constrained/oos.png)

### What worked, what didn't

- **Nothing beats the trivial benchmarks robustly.** Gold's own 26-week momentum is the best model at 6 months
  (+2.5%, positive in 4 of 5 blocks). At 3 months the historical mean is as good as anything.
- **The 2011–15 block breaks every SR model** (−0.3 to −0.96). Trained on the 2001–2011 bull market, every model
  kept forecasting gains through the 2013 crash. That is exactly the kind of regime change a gate would need to
  anticipate, and none learned from 1987–2010 did.
- **Partialling out momentum helps at 3 months, but not reliably.** In the first run, `sr_ts` lost 10% against 33%
  for the same search without the base. In the second run, the no-base search came in at −10% too, so the gap is
  within run-to-run variance.
- **The EM switching regression does what it should on planted data, but not on gold.** Validation R² is negative
  in all 60 EM iterations (4 runs × 5 folds × 3 iterations). Constraining experts and gates halves the 3-month loss (−24% → −13%,
  with +29% in 2001–05) but does nothing at 6 months.

### What the gates learned

Across runs, gates keep returning to a few inputs:

- **Inflation volatility** (`vol__cpi_yoy__13`, the 13-week volatility of CPI YoY) is the gate for 2006 and 2011 at
  3 months, in both runs. This is the same variable round 1 kept selecting (`cpi_vol6`).
- **USD Haar detail at 14–17 weeks** (`haar__usd__14`) is the gate for the first fold.
- **EW lead-lag between gold and Nasdaq** (`ews2__gold__nasdaq__17`, about 4 months) is the gate for 2021.

Without constraints, gates drift to *slow* variables, such as EW signatures with ~2-year half-lives on industrial
production, valuation, T-bills, oil and unemployment. These cut the training sample into "early" and "late" and act
as time dummies. Out of sample they then sit in one regime for whole 5-year blocks: the share of test months in
regime 1 was 0.00 or 1.00 in 3 of 5 folds at 6 months.

`switching.recurs` encodes the obvious fix: **a regime must recur.** Both regimes must hold at least 10% of the months
in at least 3 of 4 contiguous chunks of the training window. With it, the 3-month gates are recurring states
(inflation volatility, USD momentum), and no out-of-sample regime share is stuck at 0 or 1 (they range from 0.13 to
0.92). At 6 months,
gates on slow unemployment and industrial-production signatures still pass the rule and still fail out of sample.

### Learned kernel parameters (258 leaves in the selected models)

| kernel | median parameter | notes |
|---|---|---|
| `ews1` (half-life, weeks) | 34 | Gold EW momentum settles around **9 weeks**. USD and industrial production go to the 104-week upper bound: the search wants slow, trend-like inputs. |
| `ews2` (half-life, weeks) | 17 | Lead-lag of gold vs Nasdaq at ~19 weeks, vs GPR and EPU at ~8, vs CPI at ~15. |
| `haar` (scale, weeks) | 14 | |
| `vol` (window, weeks) | 26 | Close to your 3–6-month window. |

The parameters that hit their bounds are a warning sign, not a discovery. The same pull towards slow variables
shows up here as in the gates.

## Where this leaves the regime question

1. **The gate must be stationary *and* recurrent.** Increment kernels are not enough: a 2-year-half-life EW signature
   is a trend proxy. Requiring recurrence in the training window is cheap and removes the worst gates. A stronger
   version would score gates on how well the regime split holds in the validation block too.
2. **At this sample size, regime experts are the weak point.** With ~470 monthly targets overlapping by H months,
   each regime has a few dozen independent observations. Sharing structure between regimes would use them better:
   for example, one expression `f` with regime-specific coefficients only (`a_k + b_k·f`), which is cheap with
   linear scaling. An ITE operator *inside* the GP tree is another option: only one subtree switches, rather than
   the whole model.
3. **The data frequency is the hard limit.** The kernels run weekly, but the only gold series reachable here is
   monthly, so gold-specific kernels (EW momentum, gold-vs-X lead-lag) only see monthly steps. Weekly gold (and a
   weekly target) would give about 4× the observations for both the gate and the experts. It needs a new data host,
   such as stooq.com or Yahoo Finance (which `yfinance` in this repo already uses).
4. **Wavelets:** only the causal Haar detail is implemented. A smoother wavelet (Mexican hat, Daubechies à trous) is
   one more entry in `KERNELS` plus its polars expression.

## Caveats

- **Run-to-run variance:** symkit stores populations in `set`s of sympy expressions, whose iteration order depends on
  Python's per-process string-hash seed. Fixed GP seeds therefore do not fully pin results. Set `PYTHONHASHSEED=0`
  for reproducible runs; the loky worker processes inherit it.
- As in round 1, FRED serves the latest vintage, so revised series (M2, IP, unemployment, GDP) carry a mild
  look-ahead.

## Reproduce

```bash
export PYTHONHASHSEED=0
uv run python research/gold_symreg_weekly.py --horizon 3              # ~6 min on 4 cores
uv run python research/gold_symreg_weekly.py --horizon 3 --em-max-complexity 7 --gate-max-complexity 5 \
    --expert-parsimony 0.01 --recurrence --tag _constrained
uv run python -m src.test_symreg
```
