"""
Time-series kernels as parametrised *leaves* for symbolic regression.

A leaf is a sympy Symbol whose name encodes a kernel, its channel(s) and one parameter::

    ews1__gold__13        level-1 exponentially weighted signature of gold, half-life 13 rows   (EW momentum)
    ews2__gold__nfci__8   level-2 EW signature term S^(gold, nfci), half-life 8 rows              (EW lead-lag)
    haar__oil__4          causal Haar wavelet detail at scale 4: mean of the last 4 rows - mean of the 4 before
    vol__usd__26          rolling std of the increments over 26 rows
    lag__nfci__13         value 13 rows ago (stationary channels only)

symkit's GP treats leaves as ordinary terminals, so crossover and subtree mutation never break a kernel. Kernel
parameters are learnt on top of that: ``mutate_param`` perturbs one leaf, ``neighbours`` feeds the memetic local
search in ``symreg.evolve_ts``. All kernels are causal: the value at row t only uses rows <= t.

Trending channels (log prices, log money stock ...) are meant to enter *only* through increment-based kernels
(ews1, ews2, haar, vol): ``pool`` never exposes them as raw terminals.
"""
import math
from dataclasses import dataclass

import polars as pl
import sympy as sp

from .signatures import ew_signature

SEP = "__"


@dataclass(frozen=True)
class Kernel:
    n_channels: int
    lo: float
    hi: float
    integer: bool


KERNELS = {
    "ews1": Kernel(1, 1.0, 104.0, False),
    "ews2": Kernel(2, 1.0, 104.0, False),
    "haar": Kernel(1, 1, 26, True),
    "vol": Kernel(1, 4, 52, True),
    "lag": Kernel(1, 1, 26, True),
}
MAX_WARMUP = 52  # rows needed before every kernel in KERNELS is defined (haar: 2 * 26, vol: 52)


def leaf(op: str, channels: tuple[str, ...], param: float) -> sp.Symbol:
    k = KERNELS[op]
    p = min(max(float(param), k.lo), k.hi)
    txt = str(int(round(p))) if k.integer else f"{p:.3g}"
    return sp.Symbol(SEP.join([op, *channels, txt]))


def parse(sym: sp.Symbol | str) -> tuple[str, tuple[str, ...], float] | None:
    parts = (sym if isinstance(sym, str) else sym.name).split(SEP)
    if len(parts) < 3 or parts[0] not in KERNELS:
        return None
    return parts[0], tuple(parts[1:-1]), float(parts[-1])


def is_leaf(sym) -> bool:
    return isinstance(sym, sp.Symbol) and parse(sym) is not None


def leaves_of(expr: sp.Expr) -> list[sp.Symbol]:
    return sorted((s for s in expr.free_symbols if is_leaf(s)), key=str)


def to_polars(name: str) -> pl.Expr:
    op, ch, p = parse(name)
    if op == "ews1":
        return ew_signature(pl.col(ch[0]).diff().alias("a"), decays=math.log(2) / p, level=1)[("a",)]
    if op == "ews2":
        a, b = ch
        sig = ew_signature(pl.col(a).diff().alias("a"), pl.col(b).diff().alias("b"), decays=math.log(2) / p, level=2)
        return sig[("a", "b")]
    p = int(p)
    if op == "haar":
        m = pl.col(ch[0]).rolling_mean(p)
        return m - m.shift(p)
    if op == "vol":
        return pl.col(ch[0]).diff().rolling_std(p)
    if op == "lag":
        return pl.col(ch[0]).shift(p)
    raise ValueError(name)


def mutate_param(sym: sp.Symbol, rs, scale: float = 0.35) -> sp.Symbol:
    """Log-normal step on the parameter; integer kernels always move by at least one."""
    op, ch, p = parse(sym)
    new = p * math.exp(rs.normal(0.0, scale))
    if KERNELS[op].integer and int(round(new)) == int(p):
        new = p + rs.choice([-1, 1])
    return leaf(op, ch, new)


def neighbours(sym: sp.Symbol, factors=(0.5, 0.75, 1.33, 2.0)) -> list[sp.Symbol]:
    op, ch, p = parse(sym)
    return sorted({leaf(op, ch, p * f) for f in factors} - {sym}, key=str)


def pool(
    path_channels: list[str],
    stationary_channels: list[str],
    anchor: str | None = "gold",
    ews=(4, 13, 52),
    haar=(4, 13),
    vol=(13, 26),
    lags=(4, 13, 26),
    pair_half_life=(13,),
) -> list[sp.Symbol]:
    """Initial terminal set: stationary channels as-is, every channel through each kernel, and level-2 EW
    signatures between ``anchor`` and every other channel (both word orders)."""
    chans = [*path_channels, *stationary_channels]
    syms = [sp.Symbol(c) for c in stationary_channels]
    for c in chans:
        syms += [leaf("ews1", (c,), h) for h in ews]
        syms += [leaf("haar", (c,), s) for s in haar]
        syms += [leaf("vol", (c,), w) for w in vol]
    for c in stationary_channels:
        syms += [leaf("lag", (c,), k) for k in lags]
    if anchor is not None:
        for c in chans:
            if c != anchor:
                for h in pair_half_life:
                    syms += [leaf("ews2", (anchor, c), h), leaf("ews2", (c, anchor), h)]
    return syms
