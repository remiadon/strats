"""
Symbolic switching regression, fitted by (hard-gate) EM.

    y = Piecewise((a1 + c1·base + b1·f1(X), g(X) > tau),
                  (a2 + c2·base + b2·f2(X), True))

The regime indicator ``g(X) > tau`` is itself a symbolic expression, learnt by symkit GP: the switch lives in the
sympy model (``Switching.sympy``) and is evaluated out of sample from observables at time t. A Hamilton filter on
``y`` could not do that here: ``y`` is a *forward* return, so its regime would only be filtered H months late.

The gate gets its own terminal set (``gate_pool``): a threshold on a drifting level (rates, valuation) learnt in
sample tends to sit on one side for whole test periods, so gates are best built from stationary inputs.

EM, starting from the best one-leaf "stump" gate:
  M-step (experts) one weighted symkit GP per regime, weights = current regime membership, fitness = partial r2
                   over ``base`` (gold momentum), so experts must add to it;
  E-step           for every training month, which expert explains y better: label r_t = 1[expert 1 wins],
                   confidence |e_t| = |sq. error_2 - sq. error_1|;
  M-step (gate)    symkit GP regressing r_t on X with weights |e_t| (months where experts agree carry no
                   information), then a threshold scan for tau, each regime keeping >= ``min_share`` of the sample.
The iteration with the best validation R^2 is kept.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import sympy as sp

from .symreg import LeafFrame, evolve_ts, pareto_front, r2_oos

QUANTILES = np.arange(0.2, 0.81, 0.05)


def _design(base: np.ndarray | None, f: np.ndarray | None, n: int) -> np.ndarray:
    cols = [np.ones(n)]
    if base is not None:
        cols.append(np.asarray(base, dtype=float).reshape(n, -1))
    if f is not None:
        cols.append(np.asarray(f, dtype=float).reshape(n, -1))
    return np.column_stack(cols)


def _ols(D: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    coef, *_ = np.linalg.lstsq(D, y, rcond=None)
    return coef, float(np.sum((y - D @ coef) ** 2))


@dataclass
class Switching:
    gate: sp.Expr
    tau: float
    experts: tuple[sp.Expr, sp.Expr]
    coefs: tuple[np.ndarray, np.ndarray] = field(default=None)  # [a, c..., b] per regime

    def regime(self, lf: LeafFrame, rows: np.ndarray) -> np.ndarray:
        """True where regime 1 (gate > tau) is on."""
        g = lf.evaluate([self.gate], rows)[:, 0]
        return np.nan_to_num(g, nan=-np.inf) > self.tau

    def _features(self, lf, rows):
        return lf.evaluate(list(self.experts), rows)

    def fit(self, lf: LeafFrame, rows: np.ndarray, y: np.ndarray, base: np.ndarray | None) -> "Switching":
        z = self.regime(lf, rows)
        F = self._features(lf, rows)
        coefs = []
        for k, m in enumerate((z, ~z)):
            D = _design(None if base is None else base[m], F[m, k], m.sum())
            coefs.append(_ols(D, y[m])[0])
        self.coefs = tuple(coefs)
        return self

    def predict(self, lf: LeafFrame, rows: np.ndarray, base: np.ndarray | None, clip=None) -> np.ndarray:
        z = self.regime(lf, rows)
        F = self._features(lf, rows)
        n = len(rows)
        out = np.where(z, _design(base, F[:, 0], n) @ self.coefs[0], _design(base, F[:, 1], n) @ self.coefs[1])
        return out if clip is None else np.clip(out, *clip)

    def sympy(self, base_names: tuple[str, ...] = ("mom",), digits: int = 4) -> sp.Piecewise:
        branches = []
        for k in range(2):
            c = self.coefs[k]
            e = sp.Float(c[0], digits)
            for j, b in enumerate(base_names):
                e += sp.Float(c[1 + j], digits) * sp.Symbol(b)
            e += sp.Float(c[-1], digits) * self.experts[k]
            branches.append(e)
        return sp.Piecewise((branches[0], self.gate > sp.Float(self.tau, digits)), (branches[1], True))


def recurs(z: np.ndarray, n_chunks: int = 4, min_chunks: int = 3, min_chunk_share: float = 0.1) -> bool:
    """A regime must *recur*: both sides of the gate hold >= ``min_chunk_share`` of the months in at least
    ``min_chunks`` of ``n_chunks`` contiguous chunks of the (time-ordered) sample. A gate that only splits the
    sample into "early" and "late" is a time dummy, it says nothing about the next regime."""
    shares = np.array([c.mean() for c in np.array_split(z, n_chunks)])
    return int(np.sum(np.minimum(shares, 1 - shares) >= min_chunk_share)) >= min_chunks


def scan_threshold(g, F, y, base, min_share=0.3, quantiles=QUANTILES, refine=True, recurrence: dict | None = None):
    """Best tau for gate values ``g`` given expert values ``F`` (n x 2): returns (tau, sse) or (nan, inf).
    Coarse scan on ``quantiles``, then a finer one (0.5% steps) around the best coarse quantile.
    ``recurrence``: kwargs of ``recurs``; splits failing it are rejected (rows must be in time order)."""
    best = (np.nan, np.inf, None)
    if not np.all(np.isfinite(g)):
        return best[:2]

    def sse_at(tau):
        z = g > tau
        if min(z.mean(), 1 - z.mean()) < min_share:
            return np.inf
        if recurrence is not None and not recurs(z, **recurrence):
            return np.inf
        sse = 0.0
        for k, m in enumerate((z, ~z)):
            D = _design(None if base is None else base[m], None if F is None else F[m, k], m.sum())
            sse += _ols(D, y[m])[1]
        return sse

    for q in quantiles:
        s = sse_at(np.quantile(g, q))
        if s < best[1]:
            best = (float(np.quantile(g, q)), s, q)
    if refine and best[2] is not None:
        step = np.diff(quantiles).min() if len(quantiles) > 1 else 0.05
        for q in np.arange(best[2] - step, best[2] + step, 0.005):
            if 0 < q < 1:
                s = sse_at(np.quantile(g, q))
                if s < best[1]:
                    best = (float(np.quantile(g, q)), s, q)
    return best[:2]


def stump_gate(lf: LeafFrame, rows, y, base, candidates: list[sp.Symbol], min_share=0.3, recurrence=None):
    """One-leaf gate with base-only experts: the best single split of the sample, used to start EM."""
    G = lf.evaluate(list(candidates), rows)
    best = (None, np.nan, np.inf)
    for j, s in enumerate(candidates):
        tau, sse = scan_threshold(G[:, j], None, y, base, min_share, recurrence=recurrence)
        if sse < best[2]:
            best = (s, tau, sse)
    return best


def _pick(hof: pd.DataFrame, parsimony: float) -> sp.Expr:
    return hof.assign(s=hof.r2 - parsimony * hof.complexity).sort_values("s", ascending=False).expr.iloc[0]


def fit_switching(
    lf: LeafFrame,
    rows: np.ndarray, y: np.ndarray, base: np.ndarray | None,
    rows_val: np.ndarray, y_val: np.ndarray, base_val: np.ndarray | None,
    pool: list[sp.Symbol],
    gp: dict,
    gate_gp: dict | None = None,
    gate_pool: list[sp.Symbol] | None = None,
    seed_exprs=(),
    n_iter: int = 3,
    min_share: float = 0.3,
    expert_parsimony: float = 4e-3,
    n_gate_candidates: int = 25,
    recurrence: dict | None = None,
    clip=None,
    log=print,
) -> tuple[Switching, list[dict]]:
    gate_gp = {**gp, "max_complexity": 9, **(gate_gp or {})}
    gate_pool = pool if gate_pool is None else gate_pool
    bench = float(np.mean(y))
    gate, tau, _ = stump_gate(lf, rows, y, base, gate_pool, min_share, recurrence)
    if gate is None:  # no recurring single-leaf split: start from the best one regardless
        gate, tau, _ = stump_gate(lf, rows, y, base, gate_pool, min_share)
    log(f"  EM init stump gate: {gate} > {tau:.3f}")
    model = Switching(gate, tau, (gate, gate))
    history, best = [], None
    for it in range(n_iter):
        z = model.regime(lf, rows)
        experts = []
        for m in (z, ~z):
            hof = evolve_ts(lf, rows, y, w=m.astype(float), base=base, pool=pool, seed_exprs=seed_exprs, **gp)
            experts.append(_pick(hof, expert_parsimony))
        model = Switching(model.gate, model.tau, tuple(experts)).fit(lf, rows, y, base)

        # E-step: which expert explains each month better, if both applied everywhere
        F = lf.evaluate(experts, rows)
        n = len(rows)
        err = [(y - _design(base, F[:, k], n) @ model.coefs[k]) ** 2 for k in range(2)]
        e = err[1] - err[0]                       # > 0: expert of regime 1 (gate > tau) is better
        r = (e > 0).astype(float)
        # gate M-step
        hof_g = evolve_ts(lf, rows, r, w=np.abs(e) + 1e-12, base=None, pool=gate_pool, **gate_gp)
        cands = pd.concat([pareto_front(hof_g), hof_g.head(n_gate_candidates)]).drop_duplicates("expr")
        Gv = lf.evaluate(list(cands.expr), rows)
        scans = [scan_threshold(Gv[:, j], F, y, base, min_share, recurrence=recurrence) for j in range(Gv.shape[1])]
        j = int(np.argmin([s[1] for s in scans]))
        if np.isfinite(scans[j][1]):
            model = Switching(cands.expr.iloc[j], scans[j][0], tuple(experts)).fit(lf, rows, y, base)
        z_new = model.regime(lf, rows)
        val = r2_oos(y_val, model.predict(lf, rows_val, base_val, clip), bench)
        rec = dict(iteration=it, gate=str(model.gate), tau=model.tau, expert_1=str(experts[0]), expert_2=str(experts[1]),
                   share_regime_1=float(z_new.mean()), switched=float(np.mean(z_new != z)), val_r2=val)
        history.append(rec)
        log(f"  EM it{it}: gate {model.gate} > {model.tau:.3f} (share {z_new.mean():.2f}, {rec['switched']:.0%} relabelled), val R2 {val:+.3f}")
        if best is None or val > best[1]:
            best = (Switching(model.gate, model.tau, model.experts, model.coefs), val)
    return best[0], history
