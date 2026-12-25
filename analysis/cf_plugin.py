#!/usr/bin/env python
"""Relocation test with and without the plug-in (relocation columns of Table 4, Tables 8 and A.3).

The model and both experts are read with all damage classes at the original place and at the two sites of relocation.py.
At every place the plug-in fuses them class by class as in Eq. (1), and the probability of damage is summed over the
damage classes only after the fusion (scoring.py). A building is damaged when this probability exceeds 0.5.

For an intact building the intact site agrees with its state and the damaged site disagrees, for a damaged building the
reverse. Table 4 follows the buildings that a model classifies correctly in place to both sites, and gives the share of
the damaged ones that are still called damaged and of the intact ones that are then called damaged. Table 8 gives the same
shares at the disagreeing site for the buildings that the model alone and the plug-in both classify correctly in place, as
the mean over the three expert pairs. Table A.3 holds the changes, with intervals from 3,000 resamples of the tiles the
buildings come from.

python analysis/cf_plugin.py [--models changeos_r101] [--blend hard]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from common import EXPERTS, LIGHT, MODELS, choose_models, grouped, interval, p3, resamples, row, rows_of, signed
from scoring import damaged, fuse, log_scores

AGREE, DISAGREE = 1, 2  # position of the two sites after the original place


def read_sites(folder, targets, blend, run, ids):
    """Class scores (buildings, [intact site, damaged site], classes) in the order of ids."""
    files = sorted(glob.glob(os.path.join(folder, targets, blend, run, "[0-9]*.npz")))
    if not files:
        raise FileNotFoundError(f"no {blend} predictions of {run} for the {targets} buildings in {folder}")
    parts = [np.load(f) for f in files]
    have = pd.Index(np.concatenate([z["building_id"] for z in parts]))
    where = have.get_indexer(ids)
    if not have.is_unique or (where < 0).any():
        raise ValueError(f"{run}, {blend}: {(where < 0).sum()} of {len(ids)} buildings without a prediction")
    return np.concatenate([z["probs"] for z in parts])[where]


class Relocation:
    """Correct decisions of the models, alone and with the plug-in, at the original place and at both sites."""

    def __init__(self, t, folder, blend="rimkeep"):
        self.t, self.folder, self.blend = t, folder, blend
        self.b = pd.read_csv(os.path.join(folder, "concordant.csv"))
        self.row = rows_of(t.te, self.b.building_id)
        # a footprint hidden below other footprints receives no pixel in place and is left out for all models
        seen = np.all([t.pred(self.name(m))[self.row].sum(1) > 0 for m in MODELS], 0)
        print(f"{len(self.b)} buildings with both sites, {(~seen).sum()} without a score in place")
        self.b, self.row = self.b[seen].reset_index(drop=True), self.row[seen]
        self.is_damaged = (self.b.label > 0).to_numpy()
        self.right = {m: self.correct(self.name(m)) for m in MODELS}

    @staticmethod
    def name(m):
        return LIGHT.get(m, m)

    def places(self, run):
        """Class scores (buildings, [original place, agreeing site, disagreeing site], classes)."""
        p = read_sites(self.folder, "concordant", self.blend, run, self.b.building_id)
        p[self.is_damaged] = p[self.is_damaged, ::-1]
        return np.concatenate([self.t.pred(run)[self.row, None], p], 1)

    def correct(self, run):
        """(buildings, places, [alone, with each pair of experts])."""
        base = self.places(run)
        z = [log_scores(base)] + [fuse(base, self.places(a), self.places(b)) for a, b in EXPERTS]
        return np.stack([damaged(v) == self.is_damaged[:, None] for v in z], -1)

    def groups(self):
        """The intact, then the damaged buildings, with the tile of each building and the resamples of the tiles."""
        for g in (False, True):
            of = self.is_damaged == g
            tile, tiles = pd.factorize(self.b.scene_id[of])
            yield of, tile, resamples(len(tiles), 3000, np.random.default_rng(20261216 + g))


def share_wrong(right, at, site, tile, w):
    """Share (%) of the buildings `at` that are wrong at a site, for every row of tile weights and every last-axis item."""
    def total(v):
        return w @ np.stack([np.bincount(tile, weights=c, minlength=w.shape[1]) for c in v.T], 1)
    return 100 * total(at & ~right[:, site]) / total(at)


def before_and_after(right, tile, w):
    """Shares (%) of the buildings that a model gets wrong among disagreeing neighbours, alone and with the plug-in, as
    the mean over the expert pairs. Only buildings count that the model alone and the plug-in both classify correctly in
    place, so that an error is a changed decision. right has the shape (buildings, places, [alone, expert pairs])."""
    alone, plugin = right[..., :1], right[..., 1:]
    both = alone[:, 0] & plugin[:, 0]
    return [share_wrong(np.broadcast_to(v, plugin.shape), both, DISAGREE, tile, w).mean(1) for v in (alone, plugin)]


def columns(r):
    """Relocation columns of Table 4 by model, the damaged buildings called damaged among damaged and among intact
    neighbours, then the intact buildings called damaged among intact and among damaged neighbours."""
    out = {m: [] for m in MODELS}
    for m in MODELS:
        for group in (True, False):  # damaged, then intact buildings
            right = r.right[m][r.is_damaged == group][..., 0]
            still_right = right[right[:, 0]].mean(0)[[AGREE, DISAGREE]]
            out[m] += [p3(v) for v in (still_right if group else 1 - still_right)]
    return out


def tables(r):
    """Tables 8 and A.3."""
    shares, changes = {m: [] for m in MODELS}, {m: [] for m in MODELS}
    for of, tile, w in r.groups():
        for m in MODELS:
            wrong = before_and_after(r.right[m][of], tile, w)
            d, lo, hi = interval(wrong[1] - wrong[0])
            shares[m].append([v[0] / 100 for v in wrong])
            changes[m].append(f"{signed(d)} ({signed(lo)} to {signed(hi)})")
    lines = [[row(name, *(p3(1 - v) for v in shares[m][1]), *(p3(v) for v in shares[m][0]))] for m, name in MODELS.items()]
    return {"tab_cf_plugin": grouped(lines, 5),
            "tab_app_relocation": grouped([[row(name, *changes[m])] for m, name in MODELS.items()], 3)}


def natural_misses(t, folder, blend="rimkeep"):
    """Isolated damaged buildings that a model misses in place, and how many it detects after relocation (App. A.2)."""
    b = pd.read_csv(os.path.join(folder, "isolated.csv"))
    rows = []
    for m, name in MODELS.items():
        run = Relocation.name(m)
        missed = ~damaged(log_scores(t.pred(run)[rows_of(t.te, b.building_id)]))
        intact, dmg = damaged(log_scores(read_sites(folder, "isolated", blend, run, b.building_id))).T
        only = missed & dmg & ~intact
        rows.append({"model": name, "buildings": len(b), "missed": missed.sum(), "found_among_damaged": (missed & dmg).sum(),
                     "found_among_intact": (missed & intact).sum(), "found_only_among_damaged": only.sum(),
                     "share_pct": 100 * only.sum() / missed.sum()})
    return pd.DataFrame(rows)


def main():
    import xbd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--models", nargs="+", choices=list(MODELS), help="by default all that are scored on the xBD test set")
    ap.add_argument("--blend", choices=["rimkeep", "hard"], default="rimkeep")
    args = ap.parse_args()
    choose_models(args.results, args.models)
    t, folder = xbd.Test(args.data, args.results), os.path.join(args.results, "relocation")
    r = Relocation(t, folder, args.blend)
    print("relocation columns of Table 4", *(row(MODELS[m], *v) for m, v in columns(r).items()), sep="\n")
    for name, lines in tables(r).items():
        print(name, *lines, sep="\n")
    if args.blend == "rimkeep":
        print(natural_misses(t, folder).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
