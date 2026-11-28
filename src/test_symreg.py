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


if __name__ == "__main__":
    test_to_polars_matches_sympy()
    test_linear_scaling()
    test_evolve_recovers_planted_formula()
    test_ms_filter_is_causal()
    print("\nALL SYMREG TESTS PASSED")
