"""
Sanity tests for `src/symreg.py` and `src/regimes.py`.

Run from the project root::

    python -m src.test_symreg      # or: pytest src/test_symreg.py

Checks
------
1. ``to_polars`` agrees with sympy's own numeric evaluation, including protected division.
2. ``linear_scaling`` recovers the affine map and returns corr^2 as fitness (also with weights).
3. ``evolve`` recovers a planted ratio-and-lag formula out of distractor features.
4. ``ms_filtered_prob`` flags a planted high-volatility block and only uses the past (filtering).
"""
import numpy as np
import polars as pl
import sympy as sp

from . import symreg as sr
from .regimes import ms_filtered_prob


def test_to_polars_matches_sympy():
    rng = np.random.default_rng(0)
    df = pl.DataFrame({"x": rng.uniform(1, 2, 50), "y": rng.uniform(1, 2, 50), "z": rng.normal(size=50)})
    x, y, z = sp.symbols("x y z")
    exprs = [x + y * z, x - 0.5 * y, (x * y) ** 2, x ** -2, sr.pdiv(x, y - x), sr.pdiv(z, z * 0 + 1e-6)]
    P = sr.evaluate(exprs, df)
    for j, e in enumerate(exprs):
        if isinstance(e, sr.pdiv) and e.args[1].is_Number:  # sympy already folded the protected branch
            continue
        f = sp.lambdify((x, y, z), e.replace(sr.pdiv, lambda a, b: a / b), "numpy")
        expected = f(*(df[c].to_numpy() for c in "xyz")) * np.ones(df.height)
        if isinstance(e, sr.pdiv):
            den = sp.lambdify((x, y, z), e.args[1], "numpy")(*(df[c].to_numpy() for c in "xyz"))
            expected = np.where(np.abs(den) > sr.EPS, expected, 1.0)
        np.testing.assert_allclose(P[:, j], expected, rtol=1e-10, err_msg=str(e))
    print("to_polars OK")


def test_linear_scaling():
    rng = np.random.default_rng(1)
    f = rng.normal(size=500)
    y = 0.3 - 2.0 * f + 0.1 * rng.normal(size=500)
    r2, a, b = sr.linear_scaling(np.c_[f, np.ones(500), np.full(500, np.nan)], y)
    assert abs(a[0] - 0.3) < 0.02 and abs(b[0] + 2.0) < 0.02, (a, b)
    np.testing.assert_allclose(r2[0], np.corrcoef(f, y)[0, 1] ** 2, rtol=1e-10)
    assert r2[1] == 0 and r2[2] == 0  # constant / invalid columns score zero
    w = (np.arange(500) < 250).astype(float)
    r2w, aw, bw = sr.linear_scaling(f[:, None], np.where(w > 0, y, 0.0), w)
    np.testing.assert_allclose(r2w[0], np.corrcoef(f[:250], y[:250])[0, 1] ** 2, rtol=1e-10)
    print("linear_scaling OK")


def test_evolve_recovers_planted_formula():
    rng = np.random.default_rng(2)
    n = 300
    cols = {f"v{i}": rng.uniform(1, 2, n) for i in range(8)}
    df = pl.DataFrame(cols)
    y = 1.0 + 3.0 * (cols["v1"] - cols["v4"]) / cols["v2"] + 0.01 * rng.normal(size=n)
    hof = sr.evolve(df, y, population_size=300, generations=25, seeds=(0, 1), n_jobs=2)
    best = hof.iloc[0]
    assert best.r2 > 0.99, best
    assert {s.name for s in best.expr.free_symbols} == {"v1", "v2", "v4"}, best.expr
    print(f"evolve OK         : {best.expr}  (r2={best.r2:.4f})")


def test_ms_filter_is_causal():
    rng = np.random.default_rng(3)
    x = rng.normal(scale=1.0, size=400)
    x[250:300] *= 5  # turbulent block
    train = np.arange(400) < 200
    train[250:300] = True
    p = ms_filtered_prob(x, train)
    assert p[255:300].mean() > 0.8 and p[:240].mean() < 0.2, (p[255:300].mean(), p[:240].mean())
    # filtering: changing the (non-training) future must not change past probabilities
    x2 = x.copy()
    x2[320:] = 50.0
    p2 = ms_filtered_prob(x2, train)
    assert np.allclose(p[:320], p2[:320])
    print("ms_filtered_prob OK")


# ------------------------------------------------------------------------------------------- time-series leaves
def _ts_frame(n=600, seed=4):
    rng = np.random.default_rng(seed)
    return pl.DataFrame({
        "x": np.cumsum(rng.normal(size=n)), "u": np.cumsum(rng.normal(size=n)),
        "z": rng.normal(size=n).cumsum() * 0.05 + np.sin(np.arange(n) / 25),
    })


def test_leaves_match_definitions():
    from . import ts_leaves as tl

    df = _ts_frame()
    x = df["x"].to_numpy()
    dx = np.r_[0.0, np.diff(x)]
    lam = 0.5 ** (1 / 13)
    z = np.zeros_like(x)
    for t in range(1, len(x)):
        z[t] = lam * z[t - 1] + dx[t]
    got = df.select(tl.to_polars("ews1__x__13")).to_series().to_numpy()
    np.testing.assert_allclose(got, z, atol=1e-9)
    haar = df.select(tl.to_polars("haar__x__4")).to_series().to_numpy()
    np.testing.assert_allclose(haar[20], x[17:21].mean() - x[13:17].mean())
    vol = df.select(tl.to_polars("vol__x__8")).to_series().to_numpy()
    np.testing.assert_allclose(vol[30], np.std(np.diff(x)[22:30], ddof=1))
    s = tl.leaf("ews1", ("x",), 13.0)
    assert tl.parse(s) == ("ews1", ("x",), 13.0) and all(tl.is_leaf(v) for v in tl.neighbours(s))
    print("ts leaves OK")


def test_fit_affine_partial_r2():
    rng = np.random.default_rng(5)
    base, f = rng.normal(size=400), rng.normal(size=400)
    y = 1.0 + 2.0 * base + 3.0 * f + 0.1 * rng.normal(size=400)
    r2, b, beta = sr.fit_affine(np.c_[f, base], y, base=base[:, None])
    assert abs(b[0] - 3) < 0.02 and np.allclose(beta[:, 0], [1, 2], atol=0.02), (b, beta)
    assert r2[0] > 0.99 and r2[1] == 0.0  # the base itself adds nothing over the base
    print("fit_affine OK")


def test_evolve_ts_learns_half_life():
    """Pool only has half-lives 4, 13, 52: the memetic search has to find ~20."""
    from . import ts_leaves as tl

    df = _ts_frame()
    lf = sr.LeafFrame(df, np.ones(df.height, bool))
    target = sp.Symbol("ews1__x__20")
    rows = np.arange(100, df.height)
    y = lf.evaluate([target], rows)[:, 0] + 0.002 * np.random.default_rng(6).normal(size=len(rows))
    pool = [tl.leaf("ews1", (c,), h) for c in "xu" for h in (4, 13, 52)] + [sp.Symbol("z")]
    hof = sr.evolve_ts(lf, rows, y, pool=pool, population_size=150, generations=12, seeds=(0, 1), n_jobs=2)
    best = hof.iloc[0]
    hl = [tl.parse(s)[2] for s in tl.leaves_of(best.expr)]
    assert best.r2 > 0.999 and any(abs(h - 20) / 20 < 0.15 for h in hl), (best.expr, best.r2)
    print(f"evolve_ts OK      : {best.expr} (r2={best.r2:.5f})")


def test_switching_recovers_gate():
    from . import ts_leaves as tl
    from .switching import fit_switching

    rng = np.random.default_rng(7)
    n = 500
    df = pl.DataFrame({"a": rng.uniform(1, 2, n), "b": rng.uniform(1, 2, n), "g": rng.uniform(1, 2, n),
                       "c": rng.uniform(1, 2, n)})
    on = df["g"].to_numpy() > 1.4
    y = np.where(on, 2 * df["a"].to_numpy(), -2 * df["b"].to_numpy()) + 0.05 * rng.normal(size=n)
    lf = sr.LeafFrame(df, np.ones(n, bool))
    pool = [sp.Symbol(c) for c in "abgc"]
    tr, va = np.arange(0, 350), np.arange(350, n)
    gp = dict(population_size=100, generations=8, seeds=(0, 1), n_jobs=2)
    model, hist = fit_switching(lf, tr, y[tr], None, va, y[va], None, pool, gp, n_iter=2, log=lambda *_: None)
    assert model.gate.free_symbols == {sp.Symbol("g")}, model.gate
    assert hist[-1]["val_r2"] > 0.95 or max(h["val_r2"] for h in hist) > 0.95, hist
    pw = model.sympy(base_names=(), digits=15)
    pred = sr.evaluate([pw], df[350:])[:, 0]
    np.testing.assert_allclose(pred, model.predict(lf, va, None), rtol=1e-6)
    print(f"switching OK      : {pw}")


def test_recurrence():
    from .switching import recurs

    early_late = np.r_[np.ones(100, bool), np.zeros(100, bool)]
    alternating = np.tile(np.r_[np.ones(10, bool), np.zeros(10, bool)], 10)
    assert not recurs(early_late) and recurs(alternating)
    print("recurrence OK")


# ------------------------------------------------------------------------------------------- kernels in sympy
def test_sympy_kernels_match_ew_signature():
    from . import kernels as K
    from .signatures import ew_signature

    rng = np.random.default_rng(8)
    df = pl.DataFrame({"u": rng.normal(size=300), "v": rng.normal(size=300)})
    u, v = sp.symbols("u v")
    for h in (3.0, 13.0):
        ref = df.select(**{"/".join(k): e for k, e in
                           ew_signature(pl.col("u"), pl.col("v"), decays=np.log(2) / h, level=2).items()})
        got = sr.evaluate([K.ews1(u, h), K.ews2(u, v, h), K.ews2(v, u, h)], df)
        np.testing.assert_allclose(got[:, 0], ref["u"].to_numpy(), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(got[:, 1], ref["u/v"].to_numpy(), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(got[:, 2], ref["v/u"].to_numpy(), rtol=1e-9, atol=1e-9)
        # shuffle identity, numerically: S^uu = (S^u)^2 / 2
        P = sr.evaluate([K.ews2(u, u, h), K.ews1(u, h) ** 2 / 2], df)
        np.testing.assert_allclose(P[:, 0], P[:, 1], rtol=1e-9, atol=1e-9)
    print("sympy kernels OK  : ews1 / ews2 match signatures.ew_signature, shuffle identity holds")


def test_sympy_kernel_algebra():
    from . import kernels as K

    u, v = sp.symbols("u v")
    EW, Lag = K.EW, K.Lag
    h = K.h_(13)
    assert K.haar(u, 13) + K.ews1(u, 26) == K.ews1(u, 13)            # EW Haar is a difference of two signatures
    assert EW(u + 2 * v, h) == EW(u, h) + 2 * EW(v, h)                 # linear
    assert EW(Lag(u, 2), h) == Lag(EW(u, h), 2)                        # shift invariant, lags pulled out
    assert Lag(Lag(u, 1), sp.Integer(3)) == Lag(u, 4) and Lag(u, 0) == u
    assert K.ews1(u, 13) - K.ews1(u, 13) == 0
    assert K.ews2(u, u, 13) == K.ews1(u, 13) ** 2 / 2                 # shuffle identity, symbolically
    # kernels sharing EW nodes are cheaper than the sum of their parts
    a, b = K.haar(u, 13), K.ews2(u, v, 13)
    assert K.complexity(a + b) < K.complexity(a) + K.complexity(b)
    # the polars plan of a population shares the EW nodes
    df = pl.DataFrame({"u": np.random.default_rng(9).normal(size=50), "v": np.zeros(50)})
    P = sr.evaluate([a, b, K.ews1(u, 13)], df)
    assert np.isfinite(P).all()
    print("kernel algebra OK : haar(u,13) + ews1(u,26) == ews1(u,13), EW linear / shift-invariant")


def test_evolve_with_kernel_operators_learns_half_life():
    from . import kernels as K

    rng = np.random.default_rng(10)
    n = 600
    df = pl.DataFrame({"ru": rng.normal(size=n), "rv": rng.normal(size=n), "z": rng.normal(size=n)})
    target = K.ews1(sp.Symbol("ru"), 20)
    rows = np.arange(150, n)
    sf = sr.SeriesFrame(df)
    y = sf.evaluate([target], rows)[:, 0] + 0.01 * rng.normal(size=len(rows))
    ops = list(sr.BASES) + K.operators(ews=(4, 13, 52), ews2_h=(), haar_h=(), qv_h=(), lags=(1,))
    hof = sr.evolve_ts(sf, rows, y, pool=[sp.Symbol(c) for c in df.columns], bases=ops, params=K.KernelParams(),
                       population_size=150, generations=12, max_complexity=12, seeds=(0, 1), n_jobs=2)
    best = hof.iloc[0]
    hs = [float(n.args[1]) for n in K.kernel_nodes(best.expr) if isinstance(n, K.EW)]
    assert best.r2 > 0.99 and any(abs(h - 20) / 20 < 0.15 for h in hs), (best.expr, best.r2)
    print(f"kernel GP OK      : {best.expr} (r2={best.r2:.4f})")


if __name__ == "__main__":
    test_to_polars_matches_sympy()
    test_linear_scaling()
    test_evolve_recovers_planted_formula()
    test_ms_filter_is_causal()
    test_leaves_match_definitions()
    test_fit_affine_partial_r2()
    test_evolve_ts_learns_half_life()
    test_switching_recovers_gate()
    test_recurrence()
    test_sympy_kernels_match_ew_signature()
    test_sympy_kernel_algebra()
    test_evolve_with_kernel_operators_learns_half_life()
    print("\nALL SYMREG TESTS PASSED")
