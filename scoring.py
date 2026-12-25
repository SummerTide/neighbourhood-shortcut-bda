"""Class-wise product of experts, Eq. (1) of the paper.

A model gives one score per damage class and building, intact first. The scores of each model are normalised to sum to
one, a small constant is added, and the logarithms are summed class by class with unit weights. The damage classes are
never merged before the sum. The label is the most probable class of the product. The relocation test asks whether a
building is damaged at all, so there the probability of the product is summed over the damage classes afterwards.
"""
import numpy as np

EPS = 1e-6


def normalised(p):
    """Class scores scaled to sum to one along the last axis, equal scores where a building received none."""
    p = np.asarray(p, np.float64)
    if p.shape[-1] < 3:
        raise ValueError("expected one score per damage class, not a merged damaged class")
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("expected finite, non-negative scores")
    total = p.sum(-1, keepdims=True)
    return np.divide(p, total, out=np.full_like(p, 1 / p.shape[-1]), where=total > 0)


def log_scores(p):
    return np.log(normalised(p) + EPS)


def fuse(base, *experts, weights=None, keep=None):
    """Summed log scores of a base model and the experts. Buildings with keep set (floods) keep the base model."""
    if weights is not None and len(weights) != len(experts):
        raise ValueError(f"{len(weights)} weights for {len(experts)} experts")
    base = log_scores(base)
    z = base
    for e, w in zip(experts, [1.0] * len(experts) if weights is None else weights):
        e = log_scores(e)
        if e.shape != base.shape:
            raise ValueError("the experts must score the same buildings and classes as the base model")
        z = z + w * e
    return z if keep is None else np.where(np.asarray(keep, bool)[..., None], base, z)


def level(z):
    """Most probable class, the lower one if two are equal. A building without any score is thus intact here, while
    damaged() adds up its equal damage classes and calls it damaged."""
    return z.argmax(-1)


def p_damaged(z):
    """Probability of any damage, summed over the damage classes of the normalised product."""
    p = np.exp(z - z.max(-1, keepdims=True))
    return 1 - p[..., 0] / p.sum(-1)


def damaged(z):
    """Decision of the relocation test."""
    return p_damaged(z) > 0.5
