"""
Regime probabilities that can be used out-of-sample.

A 2-state Markov-switching model is fitted on the training window only, then run as a *filter* (not a smoother)
over the whole history with those frozen parameters: P(regime_t | data up to t). Smoothed probabilities, or
parameters estimated on the full sample, would leak the future into the regime label.
"""
import numpy as np
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression


def ms_filtered_prob(
    x: np.ndarray,
    train_mask: np.ndarray,
    switching_mean: bool = True,
    switching_variance: bool = True,
    label_by: str = "sigma2",
    seed: int = 0,
) -> np.ndarray:
    """
    Filtered probability of the "high" regime (larger ``sigma2`` or larger ``const``, per ``label_by``).

    ``x`` must be gap-free; ``train_mask`` selects the observations used to estimate the parameters.
    """
    x = np.asarray(x, dtype=float)
    # standardise with training moments: same regimes, much better conditioned EM / BFGS
    x = (x - x[train_mask].mean()) / x[train_mask].std()
    kw = dict(k_regimes=2, trend="c", switching_trend=switching_mean, switching_variance=switching_variance)
    best = None
    for rep in range(10):
        try:
            res = MarkovRegression(x[train_mask], **kw).fit(search_reps=5 if rep else 0, rng=seed + rep, disp=False)
        except (np.linalg.LinAlgError, ValueError):
            continue
        if np.isfinite(res.llf) and (best is None or res.llf > best.llf):
            best = res
        if best is not None and rep >= 2:
            break
    if best is None:
        raise RuntimeError("Markov-switching fit failed")
    res = best
    filt = MarkovRegression(x, **kw).filter(res.params)
    names = list(res.model.param_names)
    key = [i for i, n in enumerate(names) if n.startswith(label_by)]
    high = int(np.argmax(np.asarray(res.params)[key]))
    return np.asarray(filt.filtered_marginal_probabilities)[:, high]
