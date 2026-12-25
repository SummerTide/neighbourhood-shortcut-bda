"""The crop classifiers of train_bda.py behind the interface of harness.py, as crop_<run> for every results/<run>/best.pt.

A building model sets needs_footprints and maps a pre/post tile pair and footprints, lists of polygon parts in tile pixels,
to the class scores of the buildings. The crops are cut around the bounding boxes of the polygons. The tables that the
training reads hold the boxes of the footprint pixels on BRIGHT, so that a window can differ from training by a pixel.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from shapely.geometry import MultiPolygon, Polygon

from tile_models import register

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


class CropModel:
    needs_footprints = True

    def __init__(self, run):
        from train_bda import build_model
        with open(os.path.join(run, "args.json")) as fh:
            self.args = argparse.Namespace(**{"separate_pre": False, **json.load(fh)})
        self.model = build_model(self.args).eval()
        self.model.load_state_dict(torch.load(os.path.join(run, "best.pt"), map_location="cuda"))

    @torch.inference_mode()
    def predict_buildings(self, pre, post, polys):
        from bda_data import BuildingDataset
        from train_bda import to_input
        geoms = [MultiPolygon([Polygon(p) for p in parts]) if len(parts) > 1 else Polygon(parts[0]) for parts in polys]
        b = pd.DataFrame({"scene_id": 0, "wkt_pre": [g.wkt for g in geoms], "label": 0,
                          **dict(zip(["minx", "miny", "maxx", "maxy"], np.array([g.bounds for g in geoms]).T))})
        ds = BuildingDataset(b, [post], [pre] if self.args.inputs == "pre+post" else None,
                             context_px=self.args.context_px, tight_margin=self.args.tight_margin)
        out = []
        for s in range(0, len(ds), 256):
            items = [ds[i] for i in range(s, min(s + 256, len(ds)))]
            batch = {k: torch.stack([it[k] for it in items]) for k in items[0] if k not in ("label", "index")}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(F.softmax(self.model(*to_input(batch, False)).float(), 1).cpu().numpy())
        return np.concatenate(out)


def _register(run):
    @register("crop_" + os.path.basename(run))
    class Crop(CropModel):
        def __init__(self):
            super().__init__(run)


for _f in sorted(glob.glob(os.path.join(RESULTS, "*", "args.json"))):
    if os.path.exists(os.path.join(os.path.dirname(_f), "best.pt")):
        _register(os.path.dirname(_f))
