"""
Symbolic regression on tabular (lagged) features, built on symkit's genetic-programming primitives.

symkit (https://github.com/remiadon/symkit) provides random expression generation, subtree mutation,
crossover and a complexity/fitness skyline, all on sympy expressions. Its sympy -> polars translation and its
sklearn wrapper target polars 0.12, so this module brings:

- ``to_polars``: a polars>=1 translation of sympy expressions (protected division / negative powers),
- linear scaling (Keijzer, 2003): an expression ``f`` is scored by the best affine fit ``a + b * f`` to ``y``.
  The search then only has to find the *shape* of the relationship and the fitness reduces to a (weighted)
  ``corr(f, y)^2`` — the squared information coefficient, a natural fit for return forecasting,
- per-generation evaluation of the whole population in a single lazy polars query (polars does the
  common-subexpression elimination across individuals, which is the whole point of symkit),
- a hall of fame across generations and a complexity / fitness Pareto front,
- sample weights, used to fit regime-specific "experts".
"""
from __future__ import annotations

import operator
from dataclasses import dataclass, field
from functools import lru_cache, reduce

import numpy as np
import pandas as pd
import polars as pl
import sympy as sp
from sklearn.utils import check_random_state

import symkit.expression as skexpr
import symkit.population as skpop
from symkit.expression import arity, complexity
from symkit.operators import add2, div2, mul2, pdiv, sub2

from . import kernels

BASES = (add2, sub2, mul2, div2)
EPS = 1e-3
MAX_POW = 3  # x*x*x is fine, x**16 (crossover duplicating a factor) is numerical bloat


def _add_in(population: set, element: sp.Expr) -> None:
    """
    Replacement for ``symkit.population.add_in``: upstream returns after inspecting the first ``Pow`` node,
    so every expression containing a power (``x * x``, ``x / y`` once sympy rewrites it ...) gets rejected.
    Here only non-integer exponents and powers beyond ``MAX_POW`` are rejected, nested protected divisions stay
    capped, and time-series kernels must be valid (``kernels.is_valid``).
    """
    if not isinstance(element, sp.Basic) or not element.free_symbols:
        return
    if any(not p.args[1].is_Integer or abs(int(p.args[1])) > MAX_POW for p in element.find(sp.Pow)):
        return
    if element.count(pdiv) > 2:
        return
    if not kernels.is_valid(element):
        return
    population.add(element)


def _random_expr_grow(operators, symbols, size, random_state, p_float=0.2):
    """
    Replacement for ``symkit.expression.random_expr_grow``, which builds nodes with ``type(op)(expr, *symbols)``:
    that turns ``x - y`` into an addition, and breaks operators that are templates (``EW(x, 13)`` would get a
    symbol as half-life). Here the operator's placeholders are substituted instead.
    """
    expr = symbols[random_state.randint(len(symbols))]
    ops = [o for o in operators if arity(o) < size]
    while ops:
        p = np.array([arity(o) ** 2 for o in ops], dtype=float)
        op = ops[random_state.choice(len(ops), p=p / p.sum())]
        ph = sorted(op.free_symbols, key=str)
        expr = op.xreplace({ph[0]: expr, **{s: symbols[random_state.randint(len(symbols))] for s in ph[1:]}})
        ops = [o for o in ops if arity(o) <= size - complexity(expr)]
    return expr


def _random_expr_full(operators, symbols, size, random_state, p_float=0.2):
    """``symkit.expression.random_expr_full`` with placeholders substituted by ``xreplace`` and operators drawn
    from a list (upstream draws from a ``set``, whose order changes with the process hash seed)."""
    ops = [o for o in dict.fromkeys(operators) if arity(o) < size]
    if size <= 1 or not ops:
        if random_state.random_sample() < p_float:
            return sp.Float(random_state.random_sample())
        return symbols[random_state.randint(len(symbols))]
    op = ops[random_state.randint(len(ops))]
    placeholders = sorted(op.free_symbols, key=str)
    d, rem = divmod(size - 1, arity(op))
    subs = {}
    for ph in placeholders:
        subs[ph] = _random_expr_full(ops, symbols, d + rem if ph == placeholders[-1] else d, random_state, p_float)
    return op.xreplace(subs)


def _subtree_mutation(expr, functions, symbols, random_state, p_float=0.2):
    """``symkit.expression.subtree_mutation`` with ``xreplace`` instead of ``subs`` (see ``_crossover``)."""
    if not expr or not expr.args:
        return symbols[random_state.randint(len(symbols))]
    to_replace = expr.args[random_state.randint(len(expr.args))]
    size = complexity(to_replace)
    meth = _random_expr_full if random_state.randint(2) else _random_expr_grow
    try:
        new = meth(functions, symbols, size=size, random_state=random_state, p_float=p_float)
        return expr.xreplace({to_replace: new})
    except (TypeError, ValueError, RecursionError):  # e.g. a kernel parameter replaced by a sub-tree
        return expr


def _crossover(donor, receiver, random_state):
    """
    ``symkit.expression.crossover`` with ``xreplace`` (exact structural replacement) instead of ``subs``.
    sympy's ``Mul._eval_subs`` re-applies a substitution to its own result when a product has a denominator; once
    kernel rules (EW linearity) turn that result into a sum, a donor subtree containing the replaced subtree makes
    ``subs`` recurse forever.
    """
    to_replace = skexpr.get_subtree(receiver, start=1, random_state=random_state)
    replace = skexpr.get_subtree(donor, start=0, random_state=random_state)
    try:
        return receiver.xreplace({to_replace: replace})
    except (TypeError, ValueError, RecursionError):  # e.g. a kernel parameter replaced by a sub-tree
        return receiver


skpop.add_in = _add_in
for _mod in (skexpr, skpop):
    _mod.random_expr_grow = _random_expr_grow
    _mod.random_expr_full = _random_expr_full
    _mod.subtree_mutation = _subtree_mutation
    _mod.crossover = _crossover
skexpr.is_op = lambda expr: bool(expr.args)  # kernel parameters (numbers) are leaves, not operators


# --------------------------------------------------------------------------------------------- sympy -> polars
@lru_cache(maxsize=200_000)
def to_polars(expr: sp.Expr) -> pl.Expr:
    k = kernels.to_polars(expr, to_polars)
    if k is not None:
        return k
    if expr.is_Number:
        return pl.lit(float(expr))
    if expr.is_Symbol:
        return pl.col(expr.name)
    if isinstance(expr, pdiv):
        x, y = map(to_polars, expr.args)
        return pl.when(y.abs() > EPS).then(x / y).otherwise(pl.lit(1.0))
    if expr.is_Add:
        return reduce(operator.add, map(to_polars, expr.args))
    if expr.is_Mul:
        return reduce(operator.mul, map(to_polars, expr.args))
    if expr.is_Pow:
        base, exp = expr.args
        b, n = to_polars(base), int(exp)
        if n >= 0:
            return b.pow(n)
        return pl.when(b.abs() > EPS).then(b.pow(n)).otherwise(pl.lit(1.0))
    if isinstance(expr, sp.Piecewise):  # regime switches: Piecewise((f1, g > tau), (f2, True))
        out = None
        for value, cond in reversed(expr.args):
            v = to_polars(value)
            out = v if cond == sp.true else pl.when(to_polars(cond)).then(v).otherwise(out)
        return out
    if isinstance(expr, sp.core.relational.Relational):
        lhs, rhs = to_polars(expr.lhs), to_polars(expr.rhs)
        return {">": lhs > rhs, ">=": lhs >= rhs, "<": lhs < rhs, "<=": lhs <= rhs}[expr.rel_op]
    raise NotImplementedError(f"no polars translation for {type(expr).__name__}: {expr}")


def evaluate(exprs: list[sp.Expr], X: pl.DataFrame, batch: int = 400) -> np.ndarray:
    """Evaluate expressions on ``X``; returns an (n_samples, n_exprs) float array (non-finite -> nan)."""
    out = []
    lf = X.lazy()
    for i in range(0, len(exprs), batch):
        chunk = exprs[i:i + batch]
        res = lf.select([to_polars(e).cast(pl.Float64).alias(str(j)) for j, e in enumerate(chunk)]).collect()
        out.append(res.to_numpy())
    P = np.hstack(out) if out else np.empty((X.height, 0))
    P[~np.isfinite(P)] = np.nan
    return P


def fit_affine(P: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, base: np.ndarray | None = None):
    """
    For every column ``f`` of ``P``, weighted least squares of ``y`` on ``[1, base, f]``.

    ``base`` (n x q) holds fixed regressors every expression is fitted *on top of* (e.g. gold momentum).
    By Frisch-Waugh, the fitness returned is the partial r2 of ``f`` given ``[1, base]``: the squared correlation
    between the residuals of ``y`` and of ``f`` on the base. An expression only scores if it adds to the base.

    Returns ``(r2, b, beta)``: partial r2 and slope on ``f`` (k,), and ``beta`` ((q+1) x k) the intercept and base
    coefficients, so that ``yhat = [1, base] @ beta[:, j] + b[j] * f_j``. Invalid (nan) or constant columns get 0.
    """
    n, k = P.shape
    w = np.ones(n) if w is None else np.asarray(w, dtype=float)
    w = w / w.sum()
    B = np.ones((n, 1)) if base is None else np.c_[np.ones(n), np.asarray(base, dtype=float).reshape(n, -1)]
    bad = np.isnan(P).any(axis=0)
    Pz = np.where(np.isnan(P), 0.0, P)
    BW = B * w[:, None]
    G = np.linalg.pinv(B.T @ BW)
    cy = G @ (BW.T @ y)
    cP = G @ (BW.T @ Pz)
    yr = y - B @ cy
    Pr = Pz - B @ cP
    cov = w @ (Pr * yr[:, None])
    varf = w @ (Pr ** 2)
    vary = w @ yr ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = (varf > 1e-12 * max(vary, 1e-300)) & ~bad
        b = np.where(ok, cov / varf, 0.0)
        r2 = np.where(ok, cov ** 2 / (varf * vary), 0.0)
    beta = cy[:, None] - cP * b[None, :]
    return r2, b, beta


def linear_scaling(P: np.ndarray, y: np.ndarray, w: np.ndarray | None = None):
    """
    Best weighted affine fit of each column of ``P`` to ``y``.

    Returns ``(r2, a, b)`` arrays; ``r2`` is the weighted squared correlation (0 for constant / invalid columns).
    """
    r2, b, beta = fit_affine(P, y, w)
    return r2, beta[0], b


# --------------------------------------------------------------------------------------------- scaling
@dataclass
class MinMax:
    """Maps every feature to [1, 2] on the training window: additive combinations are unit-free and
    denominators stay away from zero, which keeps protected division from producing spikes out-of-sample."""
    lo: dict = field(default_factory=dict)
    hi: dict = field(default_factory=dict)

    def fit(self, X: pl.DataFrame) -> "MinMax":
        self.lo = X.min().row(0, named=True)
        self.hi = X.max().row(0, named=True)
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        return X.select(
            [((pl.col(c) - self.lo[c]) / max(self.hi[c] - self.lo[c], 1e-12) + 1.0).alias(c) for c in X.columns]
        )

    def to_raw(self, expr: sp.Expr, digits: int = 4) -> sp.Expr:
        """Rewrite an expression of scaled features into raw units."""
        subs = {
            s: 1 + (s - self.lo[s.name]) / (self.hi[s.name] - self.lo[s.name])
            for s in expr.free_symbols
        }
        return sp.simplify(expr.xreplace(subs)).evalf(digits)


# --------------------------------------------------------------------------------------------- GP
def _evolve_one(
    X: pl.DataFrame,
    y: np.ndarray,
    w: np.ndarray | None,
    population_size: int,
    generations: int,
    max_complexity: int,
    parsimony: float,
    init_size: tuple[int, int],
    p_float: float,
    crossover_ratio: float,
    subtree_ratio: float,
    seed: int,
) -> pd.DataFrame:
    import warnings

    # symkit sorts sympy expressions inside pd.Index.difference, pandas warns they are not orderable
    warnings.filterwarnings("ignore", message="cannot determine truth value")
    rs = check_random_state(seed)
    symbols = list(sp.symbols(list(X.columns)))
    population = skpop.populate(
        BASES, symbols, random_state=rs, population_size=population_size,
        expression_size_bounds=init_size, p_float=p_float,
    )
    cache: dict[sp.Expr, tuple[float, float, float, int]] = {}  # expr -> (r2, a, b, complexity)
    for _ in range(generations):
        new = [e for e in population if e not in cache]
        if new:
            P = evaluate(new, X)
            r2, a, b = linear_scaling(P, y, w)
            for e, *vals in zip(new, r2, a, b):
                cache[e] = (*vals, complexity(e))
        fit = {}
        for e in population:
            r2, _, _, c = cache[e]
            fit[e] = r2 - parsimony * c if c <= max_complexity else -np.inf
        fitness = pd.Series(fit, dtype=float)
        population = skpop.get_next_generation(
            fitness, BASES, symbols, rs, crossover_ratio, subtree_ratio, size=population_size, p_float=p_float,
        )
    return pd.DataFrame(
        [(e, *v) for e, v in cache.items() if v[3] <= max_complexity],
        columns=["expr", "r2", "a", "b", "complexity"],
    )


def pareto_front(hof: pd.DataFrame) -> pd.DataFrame:
    """Best expression per complexity, kept only if it beats every simpler one."""
    best = hof.sort_values("r2", ascending=False).drop_duplicates("complexity").sort_values("complexity")
    keep = best["r2"] > best["r2"].cummax().shift(1, fill_value=-np.inf)
    return best[keep].reset_index(drop=True)


def evolve(
    X: pl.DataFrame,
    y: np.ndarray,
    w: np.ndarray | None = None,
    *,
    population_size: int = 400,
    generations: int = 30,
    max_complexity: int = 15,
    parsimony: float = 1e-3,
    init_size: tuple[int, int] = (2, 7),
    p_float: float = 0.05,
    crossover_ratio: float = 0.4,
    subtree_ratio: float = 0.3,
    seeds: tuple[int, ...] = (0, 1, 2, 3),
    n_jobs: int = 4,
) -> pd.DataFrame:
    """
    Run one GP per seed (in parallel) and merge their halls of fame.

    Returns every distinct evaluated expression with its train fitness (linear-scaled r2), affine coefficients
    and complexity. Use ``pareto_front`` to reduce it.
    """
    from joblib import Parallel, delayed

    y = np.asarray(y, dtype=float)
    kw = dict(
        population_size=population_size, generations=generations, max_complexity=max_complexity,
        parsimony=parsimony, init_size=init_size, p_float=p_float,
        crossover_ratio=crossover_ratio, subtree_ratio=subtree_ratio,
    )
    runs = Parallel(n_jobs=min(n_jobs, len(seeds)))(delayed(_evolve_one)(X, y, w, seed=s, **kw) for s in seeds)
    hof = pd.concat(runs, ignore_index=True)
    return hof.sort_values("r2", ascending=False).drop_duplicates("expr").reset_index(drop=True)


# --------------------------------------------------------------------------------------------- time-series leaves
class LeafFrame:
    """
    An ordered (e.g. weekly) frame of channels plus a cache of time-series leaves (see ``src.ts_leaves``).

    Leaves are computed once on the *whole* ordered frame (kernels are causal), then min-max scaled to [1, 2] using
    only the rows flagged by ``norm_mask`` (the training window), so additive combinations of leaves stay unit-free
    and denominators stay away from zero, like plain features under ``MinMax``.
    Expressions are then evaluated row-wise on any subset of rows (e.g. month-ends): mixed frequencies come for free.
    """

    def __init__(self, frame: pl.DataFrame, norm_mask: np.ndarray):
        self.frame = frame
        self.norm_mask = np.asarray(norm_mask, dtype=bool)
        self.cache: dict[str, np.ndarray] = {}

    def ensure(self, names) -> None:
        from .ts_leaves import is_leaf, to_polars as leaf_polars

        missing = sorted({n for n in names if n not in self.cache and n not in self.frame.columns})
        if not missing:
            return
        bad = [n for n in missing if not is_leaf(sp.Symbol(n))]
        if bad:
            raise KeyError(f"unknown columns / leaves: {bad[:5]}")
        vals = self.frame.select([leaf_polars(n).cast(pl.Float64).alias(n) for n in missing]).to_numpy()
        ref = vals[self.norm_mask]
        with np.errstate(all="ignore"):
            lo, hi = np.nanmin(ref, axis=0), np.nanmax(ref, axis=0)
        span = np.where(np.isfinite(hi - lo) & (hi - lo > 1e-12), hi - lo, 1.0)
        vals = (vals - lo) / span + 1.0
        for j, n in enumerate(missing):
            self.cache[n] = vals[:, j]

    def column(self, name: str) -> np.ndarray:
        if name in self.cache:
            return self.cache[name]
        return self.frame[name].to_numpy()

    def evaluate(self, exprs: list[sp.Expr], rows: np.ndarray) -> np.ndarray:
        names = sorted({s.name for e in exprs for s in e.free_symbols})
        self.ensure(names)
        df = pl.DataFrame({n: self.column(n)[rows] for n in names}) if names else pl.DataFrame({"_": np.zeros(len(rows))})
        return evaluate(exprs, df)


def complexity_ts(expr: sp.Expr) -> int:
    """symkit complexity, where a kernel leaf costs 2 (kernel + its parameter) instead of 1."""
    from .ts_leaves import leaves_of

    return complexity(expr) + len(leaves_of(expr))


class LeafParams:
    """Parameter-learning strategy for ``evolve_ts`` when kernels are atomic leaves (``src.ts_leaves``)."""

    complexity = staticmethod(complexity_ts)

    @staticmethod
    def is_valid(expr):
        return True

    @staticmethod
    def sites(expr):
        from .ts_leaves import leaves_of

        return leaves_of(expr)

    @staticmethod
    def variants(expr, leaf):
        from .ts_leaves import neighbours

        return [expr.xreplace({leaf: s}) for s in neighbours(leaf)]

    @staticmethod
    def mutate(expr, leaf, rs):
        from .ts_leaves import mutate_param

        return expr.xreplace({leaf: mutate_param(leaf, rs)})

    @staticmethod
    def new_terminals(expr):  # learnt leaves become terminals for later generations
        from .ts_leaves import leaves_of

        return leaves_of(expr)


class SeriesFrame:
    """
    Time-ordered frame for expressions that contain time-series operators (``src.kernels``): expressions are
    evaluated on the *whole* frame (EW / Lag need the past rows), then the requested rows are returned.
    """

    def __init__(self, frame: pl.DataFrame):
        self.frame = frame

    def ensure(self, names) -> None:
        pass

    def evaluate(self, exprs: list[sp.Expr], rows: np.ndarray) -> np.ndarray:
        return evaluate(exprs, self.frame)[rows]


def _evolve_ts_one(
    lf,
    rows: np.ndarray,
    y: np.ndarray,
    w: np.ndarray | None,
    base: np.ndarray | None,
    pool: list[sp.Symbol],
    seed_exprs: list[sp.Expr],
    bases: tuple,
    params,
    population_size: int,
    generations: int,
    max_complexity: int,
    parsimony: float,
    init_size: tuple[int, int],
    p_float: float,
    crossover_ratio: float,
    subtree_ratio: float,
    p_param: float,
    n_memetic: int,
    seed: int,
) -> pd.DataFrame:
    import warnings

    warnings.filterwarnings("ignore", message="cannot determine truth value")
    rs = check_random_state(seed)
    pool = list(pool)
    population = set(skpop.populate(
        list(bases), pool, random_state=rs, population_size=population_size,
        expression_size_bounds=init_size, p_float=p_float,
    )) | set(seed_exprs)
    cache: dict[sp.Expr, tuple[float, int]] = {}

    def score(exprs) -> None:
        new = [e for e in exprs if e not in cache]
        if new:
            r2, _, _ = fit_affine(lf.evaluate(new, rows), y, w, base)
            for e, r in zip(new, r2):
                cache[e] = (float(r), params.complexity(e))

    def fit(e) -> float:
        r2, c = cache[e]
        return r2 - parsimony * c if c <= max_complexity else -np.inf

    for _ in range(generations):
        score(population)
        # memetic step: coordinate search on the kernel parameters of the best individuals
        top = sorted(population, key=fit, reverse=True)[:n_memetic]
        variants = {e: [v for s in params.sites(e) for v in params.variants(e, s) if params.is_valid(v)] for e in top}
        score([v for vs in variants.values() for v in vs])
        for e, vs in variants.items():
            if vs:
                best = max(vs, key=fit)
                if fit(best) > fit(e):
                    population.add(best)
                    pool.extend(t for t in params.new_terminals(best) if t not in pool)
        fitness = pd.Series({e: fit(e) for e in population}, dtype=float)
        try:
            population = set(skpop.get_next_generation(
                fitness, list(bases), pool, rs, crossover_ratio, subtree_ratio, size=population_size, p_float=p_float,
            ))
        except (TypeError, ValueError, RecursionError) as exc:  # a sympy corner case must not kill a long run
            warnings.warn(f"generation skipped: {type(exc).__name__}: {exc}")
        # parameter mutation on a share of the offspring
        mutated = set()
        for e in population:
            sites = params.sites(e)
            if sites and rs.random_sample() < p_param:
                m = params.mutate(e, sites[rs.randint(len(sites))], rs)
                mutated.add(m if params.is_valid(m) else e)
            else:
                mutated.add(e)
        population = mutated
    score(population)
    return pd.DataFrame(
        [(e, r, c) for e, (r, c) in cache.items() if c <= max_complexity],
        columns=["expr", "r2", "complexity"],
    )


def evolve_ts(
    lf,
    rows: np.ndarray,
    y: np.ndarray,
    w: np.ndarray | None = None,
    base: np.ndarray | None = None,
    *,
    pool: list[sp.Symbol],
    seed_exprs: tuple[sp.Expr, ...] = (),
    bases: tuple = BASES,
    params=LeafParams,
    population_size: int = 600,
    generations: int = 25,
    max_complexity: int = 15,
    parsimony: float = 1e-3,
    init_size: tuple[int, int] = (2, 7),
    p_float: float = 0.05,
    crossover_ratio: float = 0.4,
    subtree_ratio: float = 0.3,
    p_param: float = 0.15,
    n_memetic: int = 8,
    seeds: tuple[int, ...] = (0, 1, 2, 3),
    n_jobs: int = 4,
) -> pd.DataFrame:
    """
    symkit GP whose time-series kernel parameters are learnt during the search, by mutation and by a memetic
    coordinate search on the ``n_memetic`` best individuals of every generation.

    Two kernel representations, selected by ``params`` (and the matching frame ``lf`` and operators ``bases``):

    - ``LeafParams`` + ``LeafFrame``: kernels are atomic terminals (``src.ts_leaves``), part of ``pool``;
    - ``kernels.KernelParams`` + ``SeriesFrame``: kernels are sympy operators (``src.kernels``), part of ``bases``,
      so they nest, simplify and share sub-expressions with the rest of the expression.

    Fitness: partial r2 of ``a + base @ c + b * f`` over ``base`` (see ``fit_affine``), on ``rows`` of ``lf``,
    with optional sample weights ``w``, minus ``parsimony`` x ``params.complexity``. ``seed_exprs`` are injected in
    every seed's initial population. Returns every distinct evaluated expression (merged over seeds).
    """
    from joblib import Parallel, delayed

    y = np.asarray(y, dtype=float)
    lf.ensure({s.name for s in pool} | {t.name for e in seed_exprs for t in params.new_terminals(e)})
    kw = dict(
        bases=tuple(bases), params=params,
        population_size=population_size, generations=generations, max_complexity=max_complexity,
        parsimony=parsimony, init_size=init_size, p_float=p_float, crossover_ratio=crossover_ratio,
        subtree_ratio=subtree_ratio, p_param=p_param, n_memetic=n_memetic,
    )
    runs = Parallel(n_jobs=min(n_jobs, len(seeds)))(
        delayed(_evolve_ts_one)(lf, rows, y, w, base, pool, list(seed_exprs), seed=s, **kw) for s in seeds
    )
    hof = pd.concat(runs, ignore_index=True)
    return hof.sort_values("r2", ascending=False).drop_duplicates("expr").reset_index(drop=True)


# --------------------------------------------------------------------------------------------- metrics
def r2_oos(y: np.ndarray, yhat: np.ndarray, benchmark: np.ndarray | float = 0.0, w: np.ndarray | None = None) -> float:
    """Campbell-Thompson out-of-sample R^2 against a benchmark forecast (0 or the training mean)."""
    w = np.ones_like(y) if w is None else w
    return 1 - np.sum(w * (y - yhat) ** 2) / np.sum(w * (y - benchmark) ** 2)


def ic(y: np.ndarray, yhat: np.ndarray) -> float:
    if np.std(yhat) < 1e-12:
        return 0.0
    return float(np.corrcoef(y, yhat)[0, 1])


def hit_rate(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.sign(y) == np.sign(yhat)))
