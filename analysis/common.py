"""Shared pieces of the table scripts: runs, stored predictions, metrics, bootstrap and number formats.

A run is a folder of results/ with the predictions of harness.py, named after the model, crop_<run> for the classifiers
of train_bda.py. The plug-in multiplies a model with a tight-crop and a swap-trained expert of the same seed.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scoring import fuse, level, log_scores  # noqa: E402
from strata import categories  # noqa: E402

MODELS = {"changeos_r101": "ChangeOS (R101)", "changeos_swint": "ChangeOS (Swin-T)", "xview2_first": "xView2 1st place",
          "changestar_changen2": "ChangeStar (Changen2)", "strong_baseline": "Strong Baseline",
          "disasteradaptivenet": "DisasterAdaptiveNet", "mambabda_small": "MambaBDA-S",
          "damage_triageformer": "Damage-TriageFormer", "krgat": "KR-GAT"}
NAMES = dict(MODELS)  # choose_models() limits MODELS to the rows of the current tables
FOOTPRINT_INPUT = ("damage_triageformer", "krgat")  # the other models use the footprints for scoring only
LIGHT = {"xview2_first": "xview2_first_light"}  # one network per encoder of the 12-network ensemble, for the large tests
SEEDS = ("", "_s1", "_s2")
EXPERTS = [("crop_rn50_pre_post_tight" + s, "crop_rn50_pre_post_pswap_dw5" + s) for s in SEEDS]
STRATA = ("concordant", "isolated damage", "isolated intact", "level discordant")
METRICS = ("f1", "conc", "det", "kept", "disc", "level")  # macro-F1, concordant accuracy, R, S, D, level accuracy


def choose_models(results, names=None):
    """Limits MODELS, and so the rows of the xBD tables, to some models, by default to those scored on the xBD test set.
    If there is none, all stay and the tables with their scores are left out."""
    scored = [m for m in MODELS if os.path.exists(os.path.join(results, "harness", m, "harness_preds.npz"))]
    left_out = [m for m in MODELS if m not in (names or scored or MODELS)]
    for m in left_out:
        del MODELS[m]
    print("models:", ", ".join(MODELS) + (", without " + ", ".join(left_out) if left_out else ""))


def pixel_models():
    return [m for m in MODELS if m not in FOOTPRINT_INPUT]


def sibling(folder, name):
    """The folder `name` next to another folder."""
    return os.path.join(os.path.dirname(os.path.normpath(folder)), name)


def rows_of(te, building_id):
    """Positions of buildings in the table te."""
    i = pd.Index(te.building_id).get_indexer(building_id)
    if (i < 0).any():
        raise ValueError(f"{(i < 0).sum()} buildings are not in the table of the test set")
    return i


def building_table(data, split="test"):
    """The labelled buildings of a split in the order of harness.py, without the polygons."""
    columns = ("scene_id", "official", "disaster", "disaster_type", "stem")
    s = pd.read_csv(os.path.join(data, "scenes.csv"), usecols=lambda c: c in columns)
    b = pd.read_csv(os.path.join(data, "buildings.csv"), usecols=lambda c: not c.startswith("wkt"))
    b = b.merge(s, on="scene_id")
    return b[(b.official == split) & (b.label >= 0)].reset_index(drop=True)


class Predictions:
    """Stored class scores of the buildings of the table te, by run."""

    def __init__(self, folder, te, name="harness_preds.npz"):
        self.folder, self.name, self.cache = folder, name, {}
        self.key = te.building_id.to_numpy(), te.label.to_numpy()

    def __call__(self, run):
        if run not in self.cache:
            with np.load(os.path.join(self.folder, run, self.name)) as z:
                if not (np.array_equal(z["building_id"], self.key[0]) and np.array_equal(z["label"], self.key[1])):
                    raise ValueError(f"{self.folder}/{run} was scored on other buildings")
                self.cache[run] = z["probs"].astype(np.float64)
        return self.cache[run]


def with_plugin(pred, run, experts=EXPERTS, keep=None, expert_pred=None):
    """Labels of a model alone, followed by those with each pair of experts. Buildings with keep set are left alone.
    expert_pred reads the experts from another folder than the model."""
    base = pred(run)
    return [level(log_scores(base))] + [level(fuse(base, *map(expert_pred or pred, e), keep=keep)) for e in experts]


def masks_of(te, **kwargs):
    cat = categories(te, **kwargs)
    return [cat == c for c in STRATA]


def cluster_counts(y, pred, masks, cluster, n_classes):
    """Per cluster the confusion matrix, then the hits and the size of the four strata."""
    k = cluster.max() + 1
    cm = np.bincount(n_classes * (n_classes * cluster + y) + pred, minlength=k * n_classes ** 2).reshape(k, -1)
    hits = (pred == y, pred > 0, pred == 0, pred == y)
    return np.column_stack([cm] + [np.bincount(cluster[s], minlength=k)
                                   for m, ok in zip(masks, hits) for s in (m & ok, m)])


def evaluate(y, preds, masks, cluster=None, weights=None, n_classes=4):
    """Metrics of several predictions of the same buildings, {name: array (rows of weights, predictions)}. A row of
    weights counts every cluster as often as a bootstrap sample holds it. Without weights all buildings count once."""
    cluster = np.zeros(len(y), int) if cluster is None else cluster
    weights = np.ones((1, cluster.max() + 1)) if weights is None else weights
    c = np.stack([cluster_counts(y, p, masks, cluster, n_classes) for p in preds], 1)
    c = np.tensordot(weights, c, 1)
    cm, s = c[..., :n_classes ** 2].reshape(*c.shape[:-1], n_classes, n_classes), c[..., n_classes ** 2:]
    f1 = (2 * cm.diagonal(axis1=-2, axis2=-1) / np.maximum(cm.sum(-1) + cm.sum(-2), 1)).mean(-1)
    conc, det, kept, lev = (np.divide(s[..., i], s[..., i + 1], out=np.full(s.shape[:-1], np.nan), where=s[..., i + 1] > 0)
                            for i in (0, 2, 4, 6))
    return dict(zip(METRICS, (f1, conc, det, kept, (det + kept) / 2, lev)))


def resamples(n, reps, rng):
    """Bootstrap of n clusters. Row 0 counts every cluster once, every other row a sample of n clusters."""
    if isinstance(rng, np.random.RandomState):
        w = [np.bincount(d, minlength=n) for d in rng.choice(n, size=(reps, n))]
    else:
        w = rng.multinomial(n, np.full(n, 1 / n), size=reps)
    return np.vstack([np.ones(n), w])


def interval(v):
    """Estimate and pointwise 95 % percentile interval of values whose row 0 is the estimate."""
    return (v[0], *np.nanpercentile(v[1:], [2.5, 97.5]))


def gain(v):
    """Mean over the expert seeds minus the model alone, for values (rows, [alone, seeds])."""
    return v[:, 1:].mean(1) - v[:, 0]


# ------------------------------------------------------------------ LaTeX formats
def p3(x):
    return f"{x:.3f}"


def p1(x):
    return f"{x:.1f}"


def signed(x):
    """One decimal with sign, 0.0 without."""
    s = f"{x:+.1f}"
    return "0.0" if float(s) == 0 else s.replace("-", "$-$")


def span(v, fmt=p1):
    return f"{fmt(min(v))}--{fmt(max(v))}"


def signed_span(v):
    """Smallest to largest change, one value if they agree after rounding."""
    lo, hi = signed(min(v)), signed(max(v))
    return lo if lo == hi else f"{lo} to {hi}"


def gain_cell(v):
    """Gain in points with its interval, for values (rows, [alone, seeds])."""
    d, lo, hi = interval(100 * gain(v))
    return f"{signed(d)} ({p1(lo)} to {p1(hi)})"


def bold_best(*values, fmt=p3):
    """Formatted values, the highest after rounding in bold."""
    s = [fmt(v) for v in values]
    best = max(s, key=float)
    return [f"\\textbf{{{x}}}" if x == best else x for x in s]


def row(*cells):
    return re.sub("  +", " ", " & ".join(str(c) for c in cells) + " \\\\")


def heading(text, columns):
    return f"\\multicolumn{{{columns}}}{{l}}{{\\emph{{{text}}}}} \\\\"


def grouped(lines, columns, note="", dataset=""):
    """Lines of the models, one list per model in the order of MODELS, under the two headings of the footprint use."""
    out, first = [], f"{dataset}, footprints" if dataset else "Footprints"
    for text, as_input in ((f"{first} used for scoring only{note}", False), (f"{first} also used as input", True)):
        part = [x for m, model_lines in zip(MODELS, lines) if (m in FOOTPRINT_INPUT) == as_input for x in model_lines]
        if part:
            out += (["\\midrule"] if out else []) + [heading(text, columns)] + part
    return out


def event_panel(title, events):
    """Rows of Table A.7. Every event has a name, the numbers of its buildings, isolated damaged, isolated intact and
    level-discordant ones, whether it is a flood, and a function that gives the changes of a metric for all models."""
    lines, total = [heading(title, 8)], np.zeros(4, int)
    for name, size, flood, change in events:
        total += size
        if flood:
            cells = ["\\multicolumn{3}{c}{existing model used alone}"]
        else:  # the changes need isolated buildings of both kinds
            cells = [signed_span(change(k)) if size[1] and size[2] else "--" for k in ("det", "kept", "disc")]
        lines.append(row(name, *(f"{n:,}" for n in size), *cells))
    return lines + ["\\addlinespace", row("All test events", *(f"{n:,}" for n in total), "", "", "")]
