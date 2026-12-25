#!/usr/bin/env python
"""Per-building evaluation of damage models on common footprints.

Every labelled building of the split receives the mean class scores of a model over its pre-event footprint, or the
scores of a model that takes the footprint as input, and the label of the highest score among the damage classes.
Writes harness_preds.npz (building_id, label, probs) and harness_standard.csv, with macro-F1, QWK and the F1 of every
class over all buildings and the accuracy in every neighbourhood stratum (strata.py).

python harness.py --model changeos_r101 --out results/harness/changeos_r101
"""
import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd

import tile_models
from bda_data import IMG, ImageSource, load_tables, polygons
from bda_metrics import building_metrics
from strata import categories

LEVELS = {4: ("no", "minor", "major", "destroyed"), 3: ("intact", "damaged", "destroyed")}  # xBD and BRIGHT


def raster(polys, shift=(0, 0)):
    """Building index + 1 per pixel (0 = none) for a list of multi-part polygons."""
    canvas = np.zeros((IMG, IMG), np.int32)
    for k, parts in enumerate(polys):
        for p in parts:
            cv2.fillPoly(canvas, [np.round(p + np.asarray(shift)).astype(np.int32)], k + 1)
    return canvas


def footprint_probs(prob, ids, n):
    """Mean of the class maps prob (classes, H, W) over the pixels of each of the n buildings of the raster ids."""
    flat = ids.ravel()
    cnt = np.bincount(flat, minlength=n + 1)[1:].clip(min=1)
    sums = np.stack([np.bincount(flat, weights=prob[c].ravel(), minlength=n + 1)[1:] for c in range(prob.shape[0])], 1)
    return sums / cnt[:, None]


def run(model, pre, post, te, i):
    """Class maps of a tile. Models that set needs_meta also get the scene's disaster name and type."""
    if getattr(model, "needs_meta", False):
        return model(pre, post, disaster=te.disaster[i], disaster_type=te.disaster_type[i])
    return model(pre, post)


def score(model, pre, post, polys, te, i, shift=(0, 0), target=None):
    """(n, classes) scores of the buildings polys, displaced by shift, in a pre/post pair. Row i of te gives the scene
    metadata. Pixel models are averaged over each footprint. Models that take footprints as input (needs_footprints)
    receive the polygons. Graph models (needs_site) also receive the row i, the shift and the row of the target, to
    place the target among the buildings around the site."""
    if getattr(model, "needs_footprints", False):
        d = np.asarray(shift, np.float32)
        moved = [[p + d for p in parts] for parts in polys]
        if getattr(model, "needs_site", False):
            return model.predict_buildings(pre, post, moved, site=i, shift=shift, target=target)
        return model.predict_buildings(pre, post, moved)
    return footprint_probs(run(model, pre, post, te, i), raster(polys, shift), len(polys))


def standard(model, te, polys, pre_src, post_src):
    probs = None
    for k, (sid, idx) in enumerate(te.groupby("scene_id").indices.items()):
        p = score(model, pre_src[int(sid)], post_src[int(sid)], [polys[i] for i in idx], te, idx[0])
        if probs is None:  # four levels on xBD, three on BRIGHT
            probs = np.zeros((len(te), p.shape[1]), np.float32)
        probs[idx] = p
        if (k + 1) % 200 == 0:
            print(f"  {k + 1} tiles", flush=True)
    return probs


def standard_table(te, probs, cat):
    """Overall metrics and, per neighbourhood stratum, accuracy and the share of each damage level predicted intact.
    xFBD tables (prep_xfbd.py) add the pasted building and the other buildings of each sample."""
    y, pred, names = te.label.to_numpy(), probs.argmax(1), LEVELS[probs.shape[1]]
    m = building_metrics(y, probs, te.disaster.to_numpy())["overall"]
    rows = [{"stratum": "all", "n": len(y), **m}]
    strata = [(c, cat == c) for c in pd.unique(cat)]
    if "pasted" in te:
        pasted = te.pasted.to_numpy(bool)
        strata += [("xfbd pasted", pasted), ("xfbd others", ~pasted)]
    for c, s in strata:
        rows.append({"stratum": c, "n": int(s.sum()), "acc": float((pred[s] == y[s]).mean()),
                     **{f"missed_{names[l]}": float((pred[s & (y == l)] == 0).mean()) for l in range(1, len(names))
                        if (s & (y == l)).any()}})
    return pd.DataFrame(rows), m


def test_buildings(data, split="test"):
    """The labelled buildings of a split (the official xBD test set by default) with the scene's disaster type."""
    scenes, b = load_tables(data)
    b = b.merge(scenes[["scene_id", "disaster_type"]], on="scene_id")
    return scenes, b[(b.official == split) & (b.label >= 0)].reset_index(drop=True)


def image_sources(folder, n):
    return tuple(ImageSource(os.path.join(folder, f"{k}.u8"), n) for k in ("pre", "post"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, choices=tile_models.available())
    ap.add_argument("--data", default="data")
    ap.add_argument("--image-dir", default=None, help="folder of pre.u8 and post.u8, e.g. a copy in /dev/shm")
    ap.add_argument("--split", default="test", help="value of 'official' in scenes.csv, xfbd_test for prep_xfbd.py")
    ap.add_argument("--max-dist-pasted", type=float, default=None,
                    help="xFBD: score only the buildings within this distance (px) of the pasted one")
    ap.add_argument("--average", nargs="+", default=None,
                    help="score the mean of the harness_preds.npz of these folders instead of running --model")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if (args.model is None) == (args.average is None):
        ap.error("give either --model or --average")
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    scenes, te = test_buildings(args.data, args.split)
    if args.max_dist_pasted is not None:
        te = te[te.dist_pasted <= args.max_dist_pasted].reset_index(drop=True)
    if args.average:
        runs = [np.load(os.path.join(r, "harness_preds.npz")) for r in args.average]
        assert all((r["building_id"] == te.building_id.to_numpy()).all() for r in runs)
        probs = np.mean([r["probs"] for r in runs], 0)
    else:
        probs = standard(tile_models.build(args.model), te, polygons(te.wkt_pre),
                         *image_sources(args.image_dir or args.data, len(scenes)))
    np.savez_compressed(os.path.join(args.out, "harness_preds.npz"), building_id=te.building_id.to_numpy(),
                        label=te.label.to_numpy(), probs=probs)
    table, m = standard_table(te, probs, categories(te))
    table.to_csv(os.path.join(args.out, "harness_standard.csv"), index=False)
    print(f"{args.model or 'average'}: macro-F1 {m['macro_f1']:.3f} QWK {m['qwk']:.3f} ({time.time() - t0:.0f}s)")
    print(table[["stratum", "n", "acc", *(c for c in table if c.startswith("missed_"))]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
