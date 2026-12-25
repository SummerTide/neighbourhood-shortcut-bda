"""xBD test set and xFBD: strata, diagnosis, plug-in, ablation, backbone, definitions, gains, sensitivity and results by
event (Tables 3 to 7, A.1, A.2 and A.4 to A.7 of the paper)."""
import functools
import os

import numpy as np
import pandas as pd

from common import (EXPERTS, LIGHT, METRICS, MODELS, SEEDS, STRATA, Predictions, bold_best, building_table, evaluate,
                    event_panel, gain_cell, grouped, heading, interval, masks_of, p3, pixel_models, resamples, row, rows_of,
                    sibling, signed, span, with_plugin)
from scoring import fuse, level, log_scores
from strata import categories, neighbour_counts

EVENTS = {"guatemala-volcano": "Guatemala volcano", "hurricane-florence": "Hurricane Florence",
          "hurricane-harvey": "Hurricane Harvey", "hurricane-matthew": "Hurricane Matthew",
          "hurricane-michael": "Hurricane Michael", "mexico-earthquake": "Mexico earthquake",
          "midwest-flooding": "Midwest flooding", "palu-tsunami": "Palu tsunami",
          "santa-rosa-wildfire": "Santa Rosa wildfire", "socal-fire": "Southern California wildfire"}
DINOV3 = [("crop_dinov3ft_pre_post_tight", "crop_dinov3ft_pre_post_pswap_dw5")]


class Test:
    """The xBD test set with its strata and the levels of the models."""

    def __init__(self, data, results):
        self.data, self.results = data, results
        self.te = building_table(data)
        self.y, self.event = self.te.label.to_numpy(), self.te.disaster.to_numpy()
        self.flood = (self.te.disaster_type == "flooding").to_numpy()
        self.masks = masks_of(self.te)
        self.pred = Predictions(os.path.join(results, "harness"), self.te)

    @functools.cached_property
    def labels(self):
        """Levels of every model, alone and with each pair of experts."""
        return {m: with_plugin(self.pred, m, keep=self.flood) for m in MODELS}

    def scores(self, preds, subset=None, masks=None):
        """Metrics of every prediction, over all buildings or a subset."""
        s = np.ones(len(self.y), bool) if subset is None else subset
        r = evaluate(self.y[s], [p[s] for p in preds], [m[s] for m in masks or self.masks])
        return {k: v[0] for k, v in r.items()}


def strata_sizes(tables):
    """Table 3, the number of buildings in every stratum of each dataset."""
    n = pd.DataFrame({name: pd.Series(categories(te)).value_counts() for name, te in tables.items()})
    n = n.reindex([*STRATA, "mixed", "no neighbour"])
    n.loc["all"] = n.sum()
    return n.rename_axis("stratum").reset_index()


def with_intervals(t):
    """Metrics of every model with 1,000 resamples of the test tiles."""
    tiles, cluster = np.unique(t.te.scene_id, return_inverse=True)
    w = resamples(len(tiles), 1000, np.random.RandomState(0))
    return {m: evaluate(t.y, p, t.masks, cluster, w) for m, p in t.labels.items()}


def diagnosis(boot, relocated, pasted):
    """Table 4. relocated holds the relocation columns by model (cf_plugin.py) and pasted the xFBD scores."""
    lines = [[row(MODELS[m], *(p3(r[k][0, 0]) for k in METRICS[:5]), *relocated.get(m, ["--"] * 4),
                  p3(pasted[m][0][0]) if m in pasted else "--")] for m, r in boot.items()]
    return grouped(lines, 11, " (pixel outputs averaged over each footprint)")


def intervals(boot):
    """Table A.2."""
    return grouped([[row(MODELS[m], *("--".join(map(p3, interval(r[k][:, 0])[1:])) for k in METRICS))]
                    for m, r in boot.items()], 7)


def ablation(t):
    """Tables 6 and A.5. Every row is the mean over three training seeds, on all test events and without the flood rule."""
    runs = {"ctx": "", "dw5": "_dw5", "swap": "_pswap_dw5", "mask32": "_mask32", "zoom8": "_zoom8", "tight": "_tight"}
    z = {k: [log_scores(t.pred(f"crop_rn50_pre_post{r}{s}")) for s in SEEDS] for k, r in runs.items()}
    ctx, tight, swap, dw5 = z["ctx"], z["tight"], z["swap"], z["dw5"]

    def cells(products, bold=False):
        r = t.scores([level(p) for p in products])
        return [f"\\textbf{{{p3(r[k].mean())}}}" if bold else p3(r[k].mean()) for k in METRICS]

    def product(*experts):
        return [sum(same_seed) for same_seed in zip(*experts)]
    ours = "\\textbf{Context $\\times$ tight $\\times$ swap-trained (ours)}", cells(product(ctx, tight, swap), bold=True)
    main = [row("Context crop", *cells(ctx)), row("Tight crop", *cells(tight)),
            row("Oversampled, without swaps", *cells(dw5)), row("Swap-trained", *cells(swap)), "\\midrule",
            row("Context $\\times$ context (control)", *cells(product(ctx, ctx[1:] + ctx[:1]))),
            row("Context $\\times$ context $\\times$ context (control)", *cells([sum(ctx)])), "\\midrule",
            row("Context $\\times$ tight", *cells(product(ctx, tight))),
            row("Swap-trained $\\times$ tight", *cells(product(swap, tight))), row(ours[0], *ours[1])]
    controls = [heading("Single classifiers", 11)]
    for k, name, *setting in (("ctx", "Context crop", 32, "Full", "Uniform", "No"),
                              ("dw5", "Oversampled context crop", 32, "Full", "Fivefold", "No"),
                              ("swap", "Swap-trained expert", 32, "Full", "Fivefold", "Yes"),
                              ("mask32", "Masked context crop", 32, "Masked", "Uniform", "No"),
                              ("zoom8", "Narrow crop", 8, "Full", "Uniform", "No"),
                              ("tight", "Tight-crop expert", 8, "Masked", "Uniform", "No")):
        controls.append(row(name, *setting, *cells(z[k])))
    controls += ["\\midrule", heading("Combinations as a product of experts", 11)]
    for name, values in (("Context $\\times$ tight $\\times$ oversampled", cells(product(ctx, tight, dw5))), ours):
        controls.append(row(f"\\multicolumn{{5}}{{l}}{{{name}}}", *values))
    return {"tab_resnet": main, "tab_app_crops": controls}


def plugin(boot, pasted):
    """Table 5, every model alone and with the plug-in, as the mean over the three expert pairs."""
    lines = []
    for m, r in boot.items():
        pairs = [(r[k][0, 0], r[k][0, 1:].mean()) for k in METRICS] + pasted.get(m, [])
        cells = [bold_best(*v) for v in pairs] + [("--", "--")] * (8 - len(pairs))
        lines.append([row(MODELS[m], "alone", *(a for a, _ in cells)), row("", "+ plug-in", *(b for _, b in cells))])
    return grouped(lines, 10)


def xfbd(t):
    """Detection of the pasted damaged buildings and share of intact neighbours kept, alone and with the plug-in, over
    the buildings within 64 px of the pasted one. Models without xFBD scores are left out."""
    folder, scored = sibling(t.data, "data_xfbd_test"), os.path.join(t.results, "harness_xfbd")
    if not os.path.exists(os.path.join(folder, "buildings.csv")):
        print(f"no xFBD columns, {folder} is missing")
        return {}
    te = building_table(folder, "xfbd_test")
    te = te[te.dist_pasted <= 64].reset_index(drop=True)
    pred, y = Predictions(scored, te), te.label.to_numpy()
    out = {}
    for m in pixel_models():
        try:
            p = with_plugin(pred, LIGHT.get(m, m))
        except FileNotFoundError as e:
            print(f"no xFBD columns for {m}, {e.filename} is missing")
            continue
        out[m] = [[f(v) for v in (p[0], *p[1:])] for f in (lambda v: (v[y > 0] > 0).mean(), lambda v: (v[y == 0] == 0).mean())]
        out[m] = [(v[0], np.mean(v[1:])) for v in out[m]]
    return out


def gains(t, boot, bright):
    """Table A.4, the gain in D with its interval, and macro-F1 and D on the events without floods. bright holds the
    lines of the BRIGHT models."""
    lines = []
    for m, r in boot.items():
        dry = t.scores(t.labels[m], ~t.flood)
        lines.append([row(MODELS[m], gain_cell(r["disc"]),
                          *(c for k in ("f1", "disc") for c in bold_best(dry[k][0], dry[k][1:].mean())))])
    return grouped(lines, 6, dataset="xBD") + bright


def backbone(t):
    """Table 7."""
    lines = []
    for m, name in MODELS.items():
        r = [t.scores(p) for p in (t.labels[m], with_plugin(t.pred, m, DINOV3, t.flood))]
        lines.append([row(name, *(c for k in ("f1", "disc")
                                  for c in bold_best(r[0][k][0], r[0][k][1:].mean(), r[1][k][1])))])
    return grouped(lines, 7)


def definitions(t, graph):
    """Table A.1. graph is the table of baselines/krgat/prep_graph.py with the building centroids in metres."""
    with np.load(graph) as z:
        g = pd.DataFrame({k: z[k] for k in ("building_id", "x", "y")})
    metres = g[["x", "y"]].to_numpy()[rows_of(g, t.te.building_id)]
    n = neighbour_counts(t.te, 64)[0]
    x, y = t.te.cx, t.te.cy
    inner = ((x >= 64) & (x < 960) & (y >= 64) & (y < 960)).to_numpy()
    lines = []
    for name, masks, subset in (("64 pixels, as in the main text", t.masks, None),
                                *((f"{r} m", masks_of(t.te, radius=r, xy=metres), None) for r in (20, 30, 50)),
                                ("64 pixels, at least two neighbours", t.masks, n >= 2),
                                ("64 pixels, at least four neighbours", t.masks, n >= 4),
                                ("64 pixels, away from tile edges", t.masks, inner),
                                ("64 pixels, without Hurricane Michael", t.masks, t.event != "hurricane-michael")):
        r = [t.scores(p, subset, masks) for p in t.labels.values()]
        size = [(m if subset is None else m & subset).sum() for m in masks[1:]]
        lines.append(row(name, *(f"{v:,}" for v in size), span([100 * (1 - v["det"][0]) for v in r]),
                         span([100 * (v["disc"][1:].mean() - v["disc"][0]) for v in r])))
    return lines


def sensitivity(t):
    """Table A.6, experts of seed 1. The columns vary the weight of the tight-crop expert, then that of the swap-trained
    one. The last column is the smallest change over these and the settings of the experts' training."""
    tight, swap = EXPERTS[1]
    trained = [(tight.replace("_s1", f"_m{v}_s1"), swap) for v in (0, 2, 8, 16)]  # rim kept, 4 px otherwise
    trained += [(tight, swap.replace("_s1", f"_p{v}_s1")) for v in (25, 75, 100)]  # swap probability, 0.5 otherwise
    trained += [(tight, swap.replace("dw5", f"dw{v}")) for v in (1, 2, 10)]  # sampling weight, 5 otherwise
    grid = [(w, 1.0) for w in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)] + [(1.0, w) for w in (0.25, 0.5, 0.75, 1.5, 2.0)]
    lines = []
    for m, name in MODELS.items():
        base = t.pred(m)
        z = [log_scores(base)] + [fuse(base, t.pred(tight), t.pred(swap), weights=w, keep=t.flood) for w in grid]
        z += [fuse(base, t.pred(a), t.pred(b), keep=t.flood) for a, b in trained]
        r = t.scores([level(v) for v in z])
        lines.append([row(first, label, *(p3(v) for v in r[k][:1 + len(grid)]), signed(100 * (r[k][1:].min() - r[k][0])))
                      for first, label, k in ((name, "Macro-F1", "f1"), ("", "Disc.", "disc"))])
    return grouped(lines, 15)


def by_event(t, bright):
    """Table A.7. bright holds the lines of the BRIGHT events."""
    def changes(event):
        r = [t.scores(p, event) for p in t.labels.values()]
        return lambda k: [100 * (v[k][1:].mean() - v[k][0]) for v in r]
    events = []
    for e, name in EVENTS.items():
        m = t.event == e
        size = [m.sum()] + [(m & s).sum() for s in t.masks[1:]]
        events.append((name, size, (m & t.flood).any(), changes(m)))
    return event_panel("xBD, nine models" if len(MODELS) == 9 else "xBD", events) + bright


def tables(t, graph, relocated, bright_table, bright_gains, bright_events):
    """Functions that compute every table. The last four are functions that read what other scripts and datasets add, the
    relocation columns by model, the building table of BRIGHT and its lines of Tables A.4 and A.7."""
    boot, pasted, crops = (functools.lru_cache(None)(f) for f in (lambda: with_intervals(t), lambda: xfbd(t),
                                                                  lambda: ablation(t)))
    return {"tab_strata": lambda: strata_sizes({"xBD": t.te, **bright_table()}),
            "tab_baselines": lambda: diagnosis(boot(), relocated(), pasted()),
            "tab_plugin": lambda: plugin(boot(), pasted()), "tab_resnet": lambda: crops()["tab_resnet"],
            "tab_backbone": lambda: backbone(t), "tab_app_definitions": lambda: definitions(t, graph),
            "tab_app_intervals": lambda: intervals(boot()), "tab_app_gain": lambda: gains(t, boot(), bright_gains()),
            "tab_app_crops": lambda: crops()["tab_app_crops"], "tab_app_sweep": lambda: sensitivity(t),
            "tab_app_events": lambda: by_event(t, bright_events())}
