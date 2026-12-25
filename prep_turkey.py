#!/usr/bin/env python
"""The İslahiye scene of the 2023 Türkiye earthquake from public files, at 0.5 m, for turkey_eval.py (Sec. 3.4).

--images     folder with pre.tif and post.tif, the visual products 2022-12-27/10300100E0287700-visual.tif and
             2023-02-07/1040010082698700-visual.tif under ard/37/031133012123 of the Maxar Open Data collection
             Kahramanmaras-turkey-earthquake-23. Both lie on the same grid.
--instances  instance labels of BRIGHT, turkey-earthquake_*_instance_damage.json with the georeference of their tile

The polygons are moved from the BRIGHT tiles onto the image grid. An instance is scored when it is complete:
  it is a single building with a valid polygon,
  it is cut neither by the edge of its tile nor by that of the scene,
  it holds at least one pixel centre, and all its pixels are valid in both images,
  no pixel belongs to a second instance or to the bounding box of an instance with an invalid polygon.
This keeps 2,496 of the 3,133 instances that touch the scene.

Writes <out>/
  pre.npy, post.npy   uint8 RGB (H, W, 3), resampled with cv2.INTER_AREA
  buildings.csv       the scored instances, with building_id (order by tile and instance), scene_id 0, label (0 intact,
                      1 damaged, 2 destroyed), polygon in resampled pixels, bounds, area and centroid
  ids.npy             int32 (H, W), row of buildings.csv plus one at every footprint pixel, 0 elsewhere
The paper used rasterio 1.4.4. Other versions of GDAL can decode the JPEG images with slightly different values.

python prep_turkey.py --images datasets/islahiye --instances datasets/BRIGHT/target_instance_level --out data_turkey
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.enums import MergeAlg
from rasterio.features import rasterize
from shapely.affinity import scale
from shapely.geometry import Polygon, box

PX = 0.5              # pixel size of the output (m)
EDGE = 0.01           # a polygon this close to the edge of its tile is cut (px)


def instances(folder, grid, epsg, size):
    """The instances that touch the scene, ordered by tile and instance, with polygons in pixels of the images."""
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, "turkey-earthquake_*_instance_damage.json"))):
        with open(f, encoding="utf-8-sig") as fh:
            d = json.load(fh)
        tile, geo = d["images"][0], d["images"][0]["geo_reference"]
        if geo["epsg"] != epsg:
            continue
        for a in sorted(d["annotations"], key=lambda a: a["id"]):
            ring = np.asarray(max(a["segmentation"], key=len), float).reshape(-1, 2)
            x = (geo["origin_lon"] + ring[:, 0] * geo["pixel_size_lon"] - grid.c) / grid.a
            y = (geo["origin_lat"] - ring[:, 1] * geo["pixel_size_lat"] - grid.f) / grid.e
            p = Polygon(np.stack([x, y], 1))
            x0, y0, x1, y1 = p.bounds
            if x1 <= 0 or y1 <= 0 or x0 >= size or y0 >= size:
                continue
            cut = ring.min() <= EDGE or ring.max() >= tile["width"] - EDGE or x0 < 0 or y0 < 0 or x1 > size or y1 > size
            rows.append({"building_id": len(rows) + 1, "label": a["category_id"] - 1, "polygon": p,
                         "single": not a["iscrowd"] and p.is_valid and not cut})
    return pd.DataFrame(rows)


def complete(b, valid):
    """The instances that meet all conditions of the docstring. valid marks the pixels that both images cover."""
    def paint(shapes, shape=valid.shape, x0=0, y0=0, **kwargs):
        return rasterize([(s, 1) for s in shapes], out_shape=shape, transform=Affine.translation(x0, y0), dtype="uint8", **kwargs)
    clear = valid & (paint(b.polygon, merge_alg=MergeAlg.add) == 1)
    clear &= paint([box(*p.bounds) for p in b.polygon if not p.is_valid]) == 0
    keep = b.single.to_numpy().copy()
    for i in np.flatnonzero(keep):
        x0, y0, x1, y1 = b.polygon[i].bounds
        x0, y0, x1, y1 = int(x0), int(y0), int(np.ceil(x1)), int(np.ceil(y1))
        inside = paint([b.polygon[i]], (y1 - y0, x1 - x0), x0, y0) > 0
        keep[i] = inside.any() and clear[y0:y1, x0:x1][inside].all()
    return b[keep].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default="datasets/islahiye")
    ap.add_argument("--instances", default="datasets/BRIGHT/target_instance_level")
    ap.add_argument("--out", default="data_turkey")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    grids, valid = [], True
    for k in ("pre", "post"):
        with rasterio.open(os.path.join(args.images, f"{k}.tif")) as src:
            grids.append((src.transform, src.crs.to_epsg(), src.width, src.height))
            valid = valid & (src.dataset_mask() > 0)
            image = np.ascontiguousarray(src.read().transpose(1, 2, 0))
        factor = grids[0][0].a / PX
        n = round(len(image) * factor)
        np.save(os.path.join(args.out, f"{k}.npy"), cv2.resize(image, (n, n), interpolation=cv2.INTER_AREA))
        print(f"{k}: {image.shape} to {n} x {n} pixels of {PX} m", flush=True)
        del image
    grid, epsg, size, height = grids[0]
    if grids[1] != grids[0] or size != height:
        raise ValueError("both images must be square and lie on the same grid")

    every = instances(args.instances, grid, epsg, size)
    b = complete(every, valid)
    g = [scale(p, factor, factor, origin=(0, 0)) for p in b.polygon]
    b = pd.DataFrame({"building_id": b.building_id, "scene_id": 0, "label": b.label, "wkt_pre": [p.wkt for p in g],
                      **dict(zip(("minx", "miny", "maxx", "maxy"), np.array([p.bounds for p in g]).T)),
                      "area": [p.area for p in g], "cx": [p.centroid.x for p in g], "cy": [p.centroid.y for p in g]})
    b.to_csv(os.path.join(args.out, "buildings.csv"), index=False)
    ids = np.zeros((n, n), np.int32)
    for k, p in enumerate(g):
        cv2.fillPoly(ids, [np.round(p.exterior.coords).astype(np.int32)], k + 1)
    np.save(os.path.join(args.out, "ids.npy"), ids)
    print(f"{len(every)} instances in the scene, {len(b)} complete, {b.label.value_counts().sort_index().tolist()} "
          "intact, damaged and destroyed")


if __name__ == "__main__":
    main()
