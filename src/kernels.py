"""
Time-series kernels as plain sympy.

Two linear, shift-invariant primitives on time-ordered series; everything else is ordinary sympy algebra::

    EW(u, h)    exponentially weighted sum, half-life h rows:   z_t = 2^(-1/h) z_{t-1} + u_t,  z_{-1} = 0
    Lag(u, k)   lag by k rows:                                   u_{t-k}

Kernels are *templates* over them, applied to increments u, v (e.g. weekly log returns)::

    ews1(u, h)    = EW(u, h)                       level-1 EW signature (EW momentum)
    ews2(u, v, h) = EW(EW(u, h)·v - u·v/2, h/2)    level-2 EW signature term S^(uv), one decay per channel
    haar(u, h)    = EW(u, h) - EW(u, 2h)           EW Haar detail: band-pass made of two level-1 signatures
    qv(u, h)      = EW(u·u, h)                     EW quadratic variation (EW variance up to 1 - 2^(-1/h))

Derivations, with λ = 2^(-1/h) and S^u = EW(u, h):

- level 2 (EW signature, diagonal decay as in ``signatures.ew_signature``):
  S^uv_t = λ² S^uv_{t-1} + λ S^u_{t-1} v_t + u_t v_t / 2, and λ S^u_{t-1} = S^u_t - u_t, hence
  S^uv = EW(S^u v - u v / 2, h/2) since λ² has half-life h/2. No λ appears outside EW, so the GP can move each
  half-life on its own: EW(EW(u, h1)·v - u·v/2, h2) with h2 <= h1 is the two-rate signature
  (r_u = ln2/h1, r_v = ln2/h2 - ln2/h1).
- Haar: x_t - EWMA_λ(x)_t = λ S^Δx_t, so EWMA_λ2(x) - EWMA_λ1(x) = λ1 S1_t - λ2 S2_t, and one row later
  (λ S_{t-1} = S_t - u_t) that is exactly EW(u, h1) - EW(u, h2). It shares its two EW nodes with any other
  kernel on the same channel instead of being an opaque rolling-mean operator.

Algebra (sympy ``eval``), so kernels blend with the rest of an expression and simplify with it:

- EW is linear: EW(a + b, h) = EW(a, h) + EW(b, h), EW(c·a, h) = c·EW(a, h), EW(c, h) = c / (1 - λ) for constants;
- lags merge and are pulled out of EW (shift invariance): Lag(Lag(a, j), k) = Lag(a, j + k),
  EW(Lag(a, k), h) = Lag(EW(a, h), k), Lag(c, k) = c, Lag(c·a, k) = c·Lag(a, k), Lag(a, 0) = a;
- shuffle identity: EW(a·EW(a, 2h), h) = EW(a, 2h)²/2 + EW(a², h)/2, so ews2(u, u, h) simplifies to ews1(u, h)²/2.

Canonical forms make equal kernels hash equal (GP deduplication), and every expression exposes the same EW(·)
sub-trees, which polars' common-subexpression elimination then computes once per population.
"""
import math

import numpy as np
import polars as pl
import sympy as sp
from sympy.abc import x as _X, y as _Y

H_BOUNDS = (0.5, 104.0)
LAG_BOUNDS = (1, 52)


def _lam(h) -> float:
    return 2.0 ** (-1.0 / float(h))


class EW(sp.Function):
    nargs = 2

    @classmethod
    def eval(cls, u, h):
        if not h.is_Number:
            return None
        if u.is_Number:
            return u / (1 - _lam(h))
        if u.is_Add:
            return sp.Add(*[cls(a, h) for a in u.args])
        if u.is_Mul:
            c, rest = u.as_coeff_Mul()
            if c != 1:
                return c * cls(rest, h)
            shuffled = _shuffle(u, h)
            if shuffled is not None:
                return shuffled
        if isinstance(u, Lag):
            return Lag(cls(u.args[0], h), u.args[1])
        return None


def _shuffle(u, h):
    """EW(a·EW(a, 2h), h) = EW(a, 2h)²/2 + EW(a², h)/2: the shuffle identity S^aa = (S^a)²/2 of the EW signature,
    exact under the recursions above (z_{-1} = 0), written as a rewrite of the single EW node it applies to."""
    if len(u.args) != 2:
        return None
    for a, e in (u.args, u.args[::-1]):
        if isinstance(e, EW) and e.args[1].is_Number and e.args[0] == a and abs(float(e.args[1]) - 2 * float(h)) < 1e-9:
            return e ** 2 / 2 + EW(a ** 2, h) / 2
    return None


class Lag(sp.Function):
    nargs = 2

    @classmethod
    def eval(cls, u, k):
        if not k.is_Integer:
            return None
        if k == 0:
            return u
        if u.is_Number:
            return u
        if isinstance(u, Lag):
            return cls(u.args[0], u.args[1] + k)
        if u.is_Mul:
            c, rest = u.as_coeff_Mul()
            if c != 1:
                return c * cls(rest, k)
        if u.is_Add:
            c, rest = u.as_coeff_Add()
            if c != 0:
                return c + cls(rest, k)
        return None


def h_(h: float) -> sp.Float:
    """Half-lives are kept to 3 significant digits: fewer near-duplicate kernels in the population."""
    return sp.Float(float(f"{min(max(float(h), H_BOUNDS[0]), H_BOUNDS[1]):.3g}"))


# --------------------------------------------------------------------------------------------- templates
def ews1(u, h):
    return EW(u, h_(h))


def ews2(u, v, h):
    return EW(EW(u, h_(h)) * v - u * v / 2, h_(h / 2))


def haar(u, h):
    return EW(u, h_(h)) - EW(u, h_(2 * h))


def qv(u, h):
    return EW(u * u, h_(h))


def lag(u, k):
    return Lag(u, sp.Integer(int(k)))


def operators(
    ews=(4, 13, 52), ews2_h=(13,), haar_h=(4, 13), qv_h=(13, 26), lags=(1, 4, 13),
) -> list[sp.Expr]:
    """Kernel templates as symkit operators (placeholders ``x``, ``y`` as in ``symkit.operators``)."""
    return (
        [ews1(_X, h) for h in ews]
        + [ews2(_X, _Y, h) for h in ews2_h]
        + [haar(_X, h) for h in haar_h]
        + [qv(_X, h) for h in qv_h]
        + [lag(_X, k) for k in lags]
    )


# --------------------------------------------------------------------------------------------- polars
def to_polars(expr, recurse) -> pl.Expr | None:
    """polars translation of EW / Lag nodes (``recurse`` translates the arguments); None for other nodes."""
    if isinstance(expr, EW):
        u = recurse(expr.args[0]).fill_null(0.0)
        a = 1.0 - _lam(expr.args[1])
        first = pl.int_range(pl.len()) == 0
        # ewm_mean(adjust=False) computes m_t = (1-a) m_{t-1} + a b_t, m_0 = b_0: feed b = u / a, and u alone on row 0
        return (u * pl.when(first).then(1.0).otherwise(1.0 / a)).ewm_mean(alpha=a, adjust=False)
    if isinstance(expr, Lag):
        return recurse(expr.args[0]).shift(int(expr.args[1]))
    return None


# --------------------------------------------------------------------------------------------- GP plumbing
def kernel_nodes(expr: sp.Expr) -> list[sp.Expr]:
    return sorted(expr.atoms(EW, Lag), key=sp.default_sort_key)


def tree_size(expr: sp.Expr, limit: int) -> int:
    """Node count of the expression *tree*, stopping early past ``limit``. The DAG complexity used for fitness
    counts shared sub-expressions once, so trees could otherwise grow exponentially deep under crossover."""
    n, stack = 0, [expr]
    while stack and n <= limit:
        e = stack.pop()
        n += 1
        stack.extend(e.args)
    return n


def is_valid(expr: sp.Expr, max_kernels: int = 8, h_max: float = H_BOUNDS[1], lag_max: int = LAG_BOUNDS[1],
             max_tree: int = 80) -> bool:
    if tree_size(expr, max_tree) > max_tree:
        return False
    if any(not p.args[1].is_Integer or abs(int(p.args[1])) > 3 for p in expr.atoms(sp.Pow)):
        return False
    nodes = kernel_nodes(expr)
    if len(nodes) > max_kernels:
        return False
    for n in nodes:
        p = n.args[1]
        if isinstance(n, EW) and not (p.is_Number and H_BOUNDS[0] <= float(p) <= h_max):
            return False
        if isinstance(n, Lag) and not (p.is_Integer and LAG_BOUNDS[0] <= int(p) <= lag_max):
            return False
    return True


def complexity(expr: sp.Expr) -> int:
    """Size of the expression *DAG*: distinct sub-expressions, kernel parameters not counted. Kernels that share
    EW nodes (haar + ews1 on the same channel, ews2 and qv on the same pair ...) are cheaper than their sum."""
    nodes = set(sp.preorder_traversal(expr))
    params = {n.args[1] for n in nodes if isinstance(n, (EW, Lag))}
    return len(nodes - params)


def _with_param(node, p, h_max=H_BOUNDS[1], lag_max=LAG_BOUNDS[1]):
    if isinstance(node, EW):
        return EW(node.args[0], h_(min(p, h_max)))
    k = int(round(min(max(p, LAG_BOUNDS[0]), lag_max)))
    return Lag(node.args[0], sp.Integer(k))


class KernelParams:
    """
    Parameter-learning strategy for ``symreg.evolve_ts``: the sites are the EW / Lag nodes of an expression.
    ``h_max`` / ``lag_max`` cap how slow kernels may get, e.g. for regime gates, where a 2-year half-life turns a
    gate into a time dummy.
    """

    def __init__(self, h_max: float = H_BOUNDS[1], lag_max: int = LAG_BOUNDS[1]):
        self.h_max, self.lag_max = h_max, lag_max

    complexity = staticmethod(complexity)

    def is_valid(self, expr):
        return is_valid(expr, h_max=self.h_max, lag_max=self.lag_max)

    @staticmethod
    def sites(expr):
        return kernel_nodes(expr)

    def variants(self, expr, node, factors=(0.5, 0.75, 1.33, 2.0)):
        p = float(node.args[1])
        out = []
        for f in factors:
            q = p * f if isinstance(node, EW) else p + round(np.sign(f - 1) * max(1, p * abs(f - 1)))
            new = _with_param(node, q, self.h_max, self.lag_max)
            if new != node:
                out.append(expr.xreplace({node: new}))
        return out

    def mutate(self, expr, node, rs, scale=0.35):
        p = float(node.args[1])
        new = p * math.exp(rs.normal(0.0, scale))
        if isinstance(node, Lag) and int(round(new)) == int(p):
            new = p + rs.choice([-1, 1])
        return expr.xreplace({node: _with_param(node, new, self.h_max, self.lag_max)})

    @staticmethod
    def new_terminals(expr):
        return []
