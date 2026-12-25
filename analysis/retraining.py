"""Retraining experiments of Table 9, the context classifier with xFBD composites and ChangeOS R101 with a loss weight on
discordant buildings. Every configuration has three training seeds, and the runs of a pair differ in one factor.

results/xfbd_paired/<real|aug>_s<seed>/<best|last>_test.npz, best_xfbd_test.npz   written by train_xfbd.py
results/changeos_reweight/w<1|5>_s<seed>/harness_preds.npz   final checkpoints, trained as in baselines/changeos_reweight.py
"""
import numpy as np
import pandas as pd

from common import (EXPERTS, Predictions, bold_best, building_table, evaluate, heading, interval, resamples, row, sibling,
                    with_plugin)

SCORES = {"f1": "macro-F1", "det": "isolated damage detected", "kept": "isolated intact kept",
          "disc": "discordant balanced accuracy", "level": "level-discordant accuracy"}


def part(title, names, results):
    """One part of Table 9 with the best value of each column in bold."""
    columns = [bold_best(*(r[k][0] for r in results)) for k in SCORES]
    return [heading(title, 6)] + [row(name, *cells) for name, cells in zip(names, zip(*columns))]


def changes(comparison, a, b):
    """Changes from b to a in points with their intervals."""
    return [(comparison, name, *interval(100 * (a[k] - b[k]))) for k, name in SCORES.items()]


def composites(t, folder):
    """Upper part, without the flood rule. The plug-in joins every run with the expert pair of the same seed. The changes
    include the final checkpoint and the xFBD test buildings, which are resampled by the 27 tiles they come from."""
    rng = np.random.default_rng(20261216)
    tiles, cluster = np.unique(t.te.scene_id, return_inverse=True)
    w = resamples(len(tiles), 2000, rng)

    def scores(labels):
        return {k: v.mean(1) for k, v in evaluate(t.y, labels, t.masks, cluster, w).items()}
    rows, r = [], {}
    for checkpoint, name in (("best", "selected"), ("last", "final")):
        pred = Predictions(folder, t.te, checkpoint + "_test.npz")
        for arm in ("real", "aug"):
            r[arm] = scores([with_plugin(pred, f"{arm}_s{s}", ())[0] for s in range(3)])
        rows += changes(f"xFBD augmentation, {name} checkpoint", r["aug"], r["real"])
        if checkpoint == "best":
            plugin = scores([with_plugin(pred, f"real_s{s}", EXPERTS[s:s + 1], expert_pred=t.pred)[1] for s in range(3)])
            lines = part("Context crop classifier",
                         ("Existing model", "Retrained with xFBD augmentation", "With the plug-in (ours)"),
                         (r["real"], r["aug"], plugin))
            rows += changes("plug-in, selected checkpoint", plugin, r["real"])

    xf = building_table(sibling(t.data, "data_xfbd_test"), "xfbd_test")
    xf = xf[xf.dist_pasted <= 64].reset_index(drop=True)
    pasted, pred = xf.pasted.to_numpy(bool), Predictions(folder, xf, "best_xfbd_test.npz")
    sources, source = np.unique(xf.stem, return_inverse=True)
    w = resamples(len(sources), 2000, rng)
    for name, of, damaged in (("pasted buildings detected", pasted, True), ("intact neighbours kept intact", ~pasted, False)):
        def share(arm):
            hits = [of & ((pred(f"{arm}_s{s}").argmax(1) > 0) == damaged) for s in range(3)]
            hits, n = (w @ np.bincount(source, weights=v, minlength=len(sources)) for v in (np.mean(hits, 0), of))
            return hits / n
        rows.append(("xFBD augmentation, selected checkpoint", "xFBD, " + name, *interval(100 * (share("aug") - share("real")))))
    return lines, rows


def reweighting(t, folder):
    """Lower part, with the flood rule. The plug-in joins each of the three runs with each of the three expert pairs."""
    tiles, cluster = np.unique(t.te.scene_id, return_inverse=True)
    w = resamples(len(tiles), 2000, np.random.default_rng(42))
    pred, r = Predictions(folder, t.te), {}
    for weight in (1, 5):
        runs = [with_plugin(pred, f"w{weight}_s{s}", keep=t.flood, expert_pred=t.pred) for s in range(3)]
        for plugin, labels in ((False, [p[0] for p in runs]), (True, [q for p in runs for q in p[1:]])):
            r[weight, plugin] = {k: v.mean(1) for k, v in evaluate(t.y, labels, t.masks, cluster, w).items()}
    lines = part("ChangeOS (R101)", ("Existing model", "Retrained with a fivefold loss weight", "With the plug-in (ours)",
                                     "Retrained and with the plug-in"),
                 [r[key] for key in ((1, False), (5, False), (1, True), (5, True))])
    rows = (changes("fivefold loss weight", r[5, False], r[1, False]) + changes("plug-in", r[1, True], r[1, False])
            + changes("plug-in on the reweighted model", r[5, True], r[5, False]))
    return lines, rows


def tables(parts):
    """Table 9, and the changes behind it and App. A.4 in points with 95 % intervals. parts are the results above."""
    lines, rows = [], []
    for part_lines, part_rows in parts:
        lines += (["\\midrule"] if lines else []) + part_lines
        rows += part_rows
    return {"tab_mitigation": lines,
            "retraining_changes": pd.DataFrame(rows, columns=["comparison", "metric", "change", "lower", "upper"])}
