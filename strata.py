"""Neighbourhood strata of the evaluated buildings (Sec. 4.2 of the paper).

Neighbours are the other labelled buildings of the same tile whose centroids lie within `radius` of a building.
  isolated damage   damaged with fewer than 25 % damaged neighbours
  isolated intact   intact with at least 75 % damaged neighbours
  level discordant  damaged with at least 25 % damaged neighbours, while fewer than 25 % of the neighbours share its level
  concordant        at least 75 % of the neighbours share the level
  mixed             the remaining buildings with a neighbour
  no neighbour      buildings without a labelled neighbour
"""
import numpy as np
import pandas as pd


def neighbour_counts(te, radius, xy=None):
    """Per building the number of neighbours, of damaged neighbours and of neighbours of the same level.
    xy gives other coordinates than the pixel centroids, e.g. in metres."""
    xy = te[["cx", "cy"]].to_numpy() if xy is None else np.asarray(xy)
    y, out = te.label.to_numpy(), np.zeros((len(te), 3), int)
    for idx in pd.Series(np.arange(len(te))).groupby(te.scene_id.to_numpy()).indices.values():
        d = np.hypot(xy[idx, None, 0] - xy[None, idx, 0], xy[idx, None, 1] - xy[None, idx, 1])
        near = (d < radius) & ~np.eye(len(idx), dtype=bool)
        out[idx] = np.stack([near.sum(1), (near & (y[None, idx] > 0)).sum(1),
                             (near & (y[idx, None] == y[None, idx])).sum(1)], 1)
    return out.T


def categories(te, radius=64, xy=None, low=0.25, high=0.75):
    """Stratum of every building of the table te (columns scene_id, label, cx, cy)."""
    n, n_dmg, n_same = neighbour_counts(te, radius, xy)
    y = te.label.to_numpy()
    dmg, same = n_dmg / np.maximum(n, 1), n_same / np.maximum(n, 1)
    c = np.where(same >= high, "concordant", "mixed").astype(object)
    c[(y > 0) & (dmg < low)] = "isolated damage"
    c[(y == 0) & (dmg >= high)] = "isolated intact"
    c[(y > 0) & (dmg >= low) & (same < low)] = "level discordant"
    c[n == 0] = "no neighbour"
    return c
