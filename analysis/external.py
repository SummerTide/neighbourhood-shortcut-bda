"""BRIGHT and the İslahiye scene (Tables 10 and 11, and the BRIGHT panels of Tables A.4 and A.7).

On BRIGHT the models and newly trained experts give three classes, intact, damaged and destroyed. In İslahiye the models
and the experts trained on xBD give the four xBD levels. They are fused over these levels, and minor and major damage are
merged only in the label of the product.
"""
import os

import numpy as np
import pandas as pd

from common import (EXPERTS, METRICS, NAMES, SEEDS, Predictions, bold_best, building_table, evaluate, event_panel, gain,
                    gain_cell, heading, masks_of, resamples, row, with_plugin)

BRIGHT = {"bright_unet": "UNet", "bright_deeplabv3plus": "DeepLabV3+", "bright_siamattnunet": "SiamAttnUNet",
          "bright_siamcrnn": "SiamCRNN", "bright_damageformer": "DamageFormer"}
BRIGHT_EXPERTS = [("crop_brt2_rn50_pre_post_tight" + s, "crop_brt2_rn50_pre_post_pswap_dw5" + s) for s in SEEDS]
SCENE = ("changeos_r101", "mambabda_small", "xview2_first")  # models of Table 11
MERGE = np.array([0, 1, 1, 2])  # xBD level to intact, damaged, destroyed
TOWN, OUTSKIRTS = (8960, 8960, 1536), (6400, 8704, 1280)  # corner and side (px of 0.5 m) of the two windows


def bright(data, results):
    """Table 10, and the lines of the BRIGHT models in Table A.4 and of the BRIGHT events in Table A.7."""
    te = building_table(data)
    y, flood = te.label.to_numpy(), (te.disaster_type == "flooding").to_numpy()
    pred, masks = Predictions(os.path.join(results, "harness_bright"), te), masks_of(te)
    labels = {m: with_plugin(pred, m, BRIGHT_EXPERTS, flood) for m in BRIGHT}

    images, cluster = np.unique(te.scene_id, return_inverse=True)
    w = resamples(len(images), 5000, np.random.default_rng(20261214))
    table, gains = [], ["\\midrule", heading("BRIGHT", 6)]
    for m, name in BRIGHT.items():
        r = evaluate(y, labels[m], masks, cluster, w, 3)
        cells = [bold_best(r[k][0, 0], r[k][0, 1:].mean()) for k in METRICS]
        table += [row(name, "alone", *(a for a, _ in cells)), row("", "+ plug-in", *(b for _, b in cells))]
        gains.append(row(name, gain_cell(r["disc"]), "", "", "", ""))

    def changes(event):
        r = [evaluate(y[event], [p[event] for p in labels[m]], [s[event] for s in masks], n_classes=3) for m in BRIGHT]
        return lambda k: [100 * gain(v[k])[0] for v in r]
    events = []
    for e in np.unique(te.disaster):
        m = (te.disaster == e).to_numpy()
        place, hazard = e.rsplit("-", 1)
        name = place.replace("_", " ").title().replace("Turkey", 'T\\"{u}rkiye') + " " + hazard
        events.append((name, [m.sum()] + [(m & s).sum() for s in masks[1:]], (m & flood).any(), changes(m)))
    events.sort(key=lambda v: -v[1][1])
    return {"tab_bright": table}, gains, ["\\midrule"] + event_panel("BRIGHT, five models", events)


def islahiye(data, folder, models=SCENE):
    """Table 11, and per model the macro-F1, the level accuracy, the recall and the precision of destroyed buildings in
    the scene and outside the two windows. folder holds the turkey_preds.npz of turkey_eval.py, of the registered pair or
    of a shifted one. Models without scores there are left out."""
    scored = [m for m in models if os.path.exists(os.path.join(folder, m, "turkey_preds.npz"))]
    if not scored:
        raise FileNotFoundError(f"no scores of its models in {folder}")
    if len(scored) < len(models):
        print(f"{folder} holds no scores of {', '.join(NAMES[m] for m in models if m not in scored)}")
    te = pd.read_csv(os.path.join(data, "buildings.csv"))
    y, masks, pred = te.label.to_numpy(), masks_of(te), Predictions(folder, te, "turkey_preds.npz")

    def window(x0, y0, side):
        return (te.cx.between(x0, x0 + side) & te.cy.between(y0, y0 + side)).to_numpy()
    town, outskirts, everywhere = window(*TOWN), window(*OUTSKIRTS), np.ones(len(y), bool)
    outside = ~(town | outskirts)

    def scores(p, area):
        r = evaluate(y[area], [p[area]], [m[area] for m in masks], n_classes=3)
        hit, called, true = ((area & s).sum() for s in ((p == 2) & (y == 2), p == 2, y == 2))
        return r["f1"][0, 0], r["level"][0, 0], hit / true, hit / called if called else np.nan
    lines, summary = [], {}
    for m in scored:
        name = NAMES[m]
        preds = [MERGE[p] for p in with_plugin(pred, m, EXPERTS)]
        rows, cells = {"alone": preds[:1], "+ plug-in": preds[1:]}, {}
        for v, ps in rows.items():
            s, c = (np.mean([scores(p, a) for p in ps], 0) for a in (everywhere, town))
            false = np.mean([((p > 0) & outskirts & (y == 0)).sum() for p in ps])
            cells[v] = [*s, *c[:3]], f"{false:.1f}".removesuffix(".0")
            summary.setdefault(name, {})[v] = s, np.mean([scores(p, outside) for p in ps], 0)
        (alone, false), (plugin, false_plugin) = cells.values()
        pairs = [bold_best(a, b) for a, b in zip(alone, plugin)]
        fewer = float(false_plugin) < float(false)
        lines += [row(name, "alone", *(a for a, _ in pairs), false),
                  row("", "+ plug-in", *(b for _, b in pairs), f"\\textbf{{{false_plugin}}}" if fewer else false_plugin)]
    return {"tab_turkey": lines}, summary
