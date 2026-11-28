# Gold, round 3: time-series kernels as plain sympy

Follows rounds 1 (`../gold_symreg/`) and 2 (`../gold_symreg_weekly/`); the overall conclusions are in
`../gold_symreg_conclusions.md`.

## What changed

Kernels are no longer atomic leaves. They are sympy expressions over two primitives, defined in `src/kernels.py`:

- `EW(u, h)`: exponentially weighted sum with half-life h;
- `Lag(u, k)`: lag by k rows.

Each primitive carries algebraic rules in its `eval`:

- EW is linear;
- lags merge and are pulled out of EW (shift invariance);
- the shuffle identity of the EW signature, `EW(a·EW(a, 2h), h) = EW(a, 2h)²/2 + EW(a², h)/2`.

The kernels are templates over these primitives, and every template is a symkit operator:

| kernel | sympy | note |
|---|---|---|
| EW signature, level 1 | `EW(u, h)` | EW momentum |
| EW signature, level 2 | `EW(EW(u, h)·v − u·v/2, h/2)` | λ·S_{t−1} = S_t − u_t removes λ. The two half-lives may drift apart: the two-rate signature. |
| EW Haar | `EW(u, h) − EW(u, 2h)` | A difference of EW averages equals λ₁S₁ − λ₂S₂, which one row later is exactly this. It shares its EW nodes with any other kernel on `u`. |
| EW quadratic variation | `EW(u², h)` | |
| lag | `Lag(u, k)` | |

Because the kernels are ordinary sympy operators:

- the GP nests them and mutates inside them;
- half-lives and lags are learned by mutation plus a memetic coordinate search;
- equal kernels hash equal;
- the final expression is transpiled to polars, whose common-subexpression elimination computes each shared
  `EW(·)` once.

Fitness counts the **DAG** size (shared sub-expressions once), not the tree size.

Inputs are stationary weekly channels:

- `r_*`: weekly log changes of trending series;
- levels of stationary series (rates, spreads, NFCI, inflation, EPU, GPR, valuation);
- `d_*`: weekly changes of rates and spreads.

Checked in `src/test_symreg.py`:

- `ews1` and `ews2` (both word orders) match `signatures.ew_signature` to 1e-9;
- `haar(u,13) + ews1(u,26) == ews1(u,13)` and `ews2(u,u,h) == ews1(u,h)²/2` hold symbolically;
- the GP recovers a planted `EW(ru, 20)` from operators at half-lives 4, 13 and 52.

## Results (monthly target, H = 3 months; the 6-month run was stopped)

Out-of-sample R² against the training mean, 2001-01 to 2026-07 (`monthly_h3m/`):

| model | pooled | 2001–05 | 2006–10 | 2011–15 | 2016–20 | 2021–26 |
|---|---:|---:|---:|---:|---:|---:|
| momentum (26w) | −0.7% | −8.4% | +0.7% | +2.2% | −2.2% | +1.3% |
| `sr_k`: kernel GP, partial R² over momentum | −19.9% | −22% | −6.5% | −92% | +2.3% | +6.7% |
| `sr_switch`: EM `Piecewise`, kernel operators | −27.2% | −59% | −36% | −51% | −4.6% | +7.1% |

For comparison, the same models in round 2 (kernels as atomic leaves) scored −10% and −13%.

### What the selected models show

- **The algebra does its job.** Selected models are on average 1.35× larger as trees than as DAGs, up to 1.73×.
  For example, `EW(d_tb3, 26)` is shared between a gate and its experts.
- **The GP builds filters no template offered:**
  - band-passes with non-dyadic half-lives, such as `EW(d_real3m, 17.3) − EW(d_real3m, 26)` and
    `EW(r_usd, 5.3) − EW(r_usd, 14.1)` in a full-sample search;
  - a smoothed EW variance of T-bill momentum, `EW(EW(EW(d_tb3, 34.6)², 104), 11.6)`;
  - industrial-production momentum with a 60-week half-life, `EW(r_indpro, 59.5)`.
- **Gates still stall on drifting levels.** The 2011 and 2016 gates use levels of the real rate and NFCI. These
  are stationary in principle but drift over 40 years, so out of sample those two gates never switch on (regime
  share 0.00).
- **More expressiveness made things worse.** The richer, nestable search space overfits more than round 2's leaves
  did. The bottleneck is information, not the expressiveness of the search space.

## Weekly target: ready, waiting for data

`--target weekly` scores every Friday on the forward H-week change of the *weekly* average gold price. It needs daily
gold, through `macro_data.gold_daily`, which takes a local CSV (`data/gold_daily.csv` or `$GOLD_DAILY_CSV`) or
network access to an LBMA or stooq feed. Neither feed was reachable from this environment:

- LBMA is behind a Cloudflare bot check;
- stooq connections dropped mid-transfer through the proxy.

A smoke test with a synthetic, interpolated daily series confirmed the code path. Its numbers mean nothing.

```bash
PYTHONHASHSEED=0 uv run python research/gold_symreg_kernels.py --target monthly --horizon 3
GOLD_DAILY_CSV=path/to/gold_daily.csv PYTHONHASHSEED=0 uv run python research/gold_symreg_kernels.py --target weekly --horizon 13
```
