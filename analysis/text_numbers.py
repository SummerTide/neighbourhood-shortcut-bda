"""Three results that the paper gives in the text.

matched_threshold    the plug-in at the false-alarm rate of the model alone (Sec. 6.1 and App. A.3), from the validation
                     scores in results/harness_val
islahiye_models      the İslahiye scene for all pixel-wise models (App. A.5), of which Table 11 shows three
registration_shifts  İslahiye with the post-event image moved by one and two pixels (App. A.5), from the scores of
                     turkey_eval.py --post-shift in results/turkey_regint_shift/<dx>_<dy>
"""
import os

import numpy as np
import pandas as pd

import external
from common import EXPERTS, MODELS, Predictions, building_table, interval, pixel_models, resamples
from scoring import fuse, log_scores, p_damaged


def matched_threshold(t, folder):
    """The threshold of the plug-in on the damage probability is chosen on the intact non-flood validation buildings, so
    that it calls as many of them damaged as the model alone at 0.5. Both are compared on the non-flood test buildings,
    with the mean over the three expert pairs and intervals from 1,000 resamples of the test tiles."""
    va = building_table(t.data, "val")
    pred = Predictions(folder, va)
    reference = ((va.label == 0) & (va.disaster_type != "flooding")).to_numpy()
    groups = {"false_alarms": (t.y == 0) & ~t.flood, "isolated_damage_found": t.masks[1] & ~t.flood,
              "false_alarms_isolated": t.masks[2] & ~t.flood}
    tiles, cluster = np.unique(t.te.scene_id, return_inverse=True)
    w = resamples(len(tiles), 1000, np.random.RandomState(0))

    def p(source, m):
        base = source(m)
        return np.stack([p_damaged(log_scores(base))] + [p_damaged(fuse(base, *map(source, e))) for e in EXPERTS])

    def count(mask):
        return w @ np.bincount(cluster[mask], minlength=len(tiles))
    rows = []
    for m in pixel_models():
        v = p(pred, m)[:, reference]
        rate = (v[0] > 0.5).mean()
        called = p(t.pred, m) > np.r_[0.5, np.quantile(v[1:], 1 - rate, axis=1)][:, None]
        r = {"model": MODELS[m], "validation_rate": 100 * rate}
        for name, g in groups.items():
            share = 100 * np.stack([count(g & c) / count(g) for c in called], 1)
            r[name], r[name + "_plugin"] = share[0, 0], share[0, 1:].mean()
            r[name + "_change"], r[name + "_lo"], r[name + "_hi"] = interval(share[:, 1:].mean(1) - share[:, 0])
        rows.append(r)
    return pd.DataFrame(rows)


def islahiye_models(data, results, models):
    """Macro-F1 and recall of destroyed buildings in percent, in the whole scene and outside the two windows."""
    rows = []
    for name, v in external.islahiye(data, os.path.join(results, "turkey_regint"), models)[1].items():
        r = {"model": name}
        for k, area in enumerate(("scene", "outside")):
            for j, metric in ((0, "f1"), (2, "recall")):
                a, b = (100 * v[x][k][j] for x in ("alone", "+ plug-in"))
                r.update({f"{area}_{metric}": a, f"{area}_{metric}_plugin": b, f"{area}_{metric}_gain": b - a})
        rows.append(r)
    return pd.DataFrame(rows)


def registration_shifts(data, results, models=external.SCENE):
    """Whole-scene macro-F1 and recall of destroyed buildings in percent, and the gains of the plug-in in points."""
    shifted = os.path.join(results, "turkey_regint_shift")
    folders = {"0_0": os.path.join(results, "turkey_regint"),
               **{s: os.path.join(shifted, s) for s in sorted(os.listdir(shifted))}}
    rows = []
    for s, folder in folders.items():
        for name, v in external.islahiye(data, folder, models)[1].items():
            a, b = 100 * v["alone"][0], 100 * v["+ plug-in"][0]
            rows.append({"shift": s, "model": name, "f1": a[0], "f1_plugin": b[0], "f1_gain": b[0] - a[0],
                         "recall": a[2], "recall_plugin": b[2], "recall_gain": b[2] - a[2]})
    return pd.DataFrame(rows)
