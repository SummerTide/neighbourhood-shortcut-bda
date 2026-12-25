#!/usr/bin/env python
"""Relocation test (Sec. 4.3 of the paper).

A building is moved with a 4 px rim, in the pre- and the post-event image, to two sites on open ground of other tiles
of its own event. All labelled buildings within 64 px of the first site are intact, all of the second are major-damage
or destroyed, at least four in both cases. The sites lie on a grid of 8 px, and the centre of the building is moved to
the pixel of the site. The building covers no footprint and no missing image data there, and flood tiles are neither a
source nor a site. The building and its rim stay unchanged, without the part of the rim beyond the edge of the source
tile. rimkeep hides the seam by fading the local colour offset into a 6 px band of the receiving ground, and hard pastes
without the band.

python relocation.py sites   --data data --out results/relocation
python relocation.py predict --data data --out results/relocation --model changeos_r101 --blend rimkeep

sites writes concordant.csv, the concordant buildings that have both sites, isolated.csv, the same for a random sample of
500 isolated damaged buildings, and moved_pixels.npz with the pixels of each of these buildings and its rim. It runs once,
with OpenCV 4.12 or later, because older versions draw the edges of the footprints differently and then draw other sites.
All models thus score the same composites, whichever OpenCV version their own environment has. predict scores every
building at both sites in blocks and can be stopped, restarted and split over several GPUs with --part i/n.
analysis/cf_plugin.py turns the scores into the tables.
"""
import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd

from bda_data import IMG, polygons, load_tables
from harness import image_sources, raster, score, test_buildings
from strata import categories

MARGIN = 4            # rim moved with the building (px)
RIM_BAND = 6          # band of the receiving ground over which the colour offset fades (px)
RADIUS = 64           # neighbourhood of a site (px)
STEP, MIN_NBRS, CLEAR, TRIES = 8, 4, 2, 400  # site grid (px), neighbours, clearance to footprints (px), draws per site
FIRST = 500           # buildings per group that are drawn before the remaining concordant ones
BLOCK = 32
SITES = ("intact", "damaged")  # order of the two sites in every table and prediction file


def moved_region(poly):
    """Pixels (ys, xs) of a building and its rim."""
    kernel = np.ones((2 * MARGIN + 1, 2 * MARGIN + 1), np.uint8)
    return np.nonzero(cv2.dilate((raster([poly]) > 0).astype(np.uint8), kernel))


def fade_offset(ground, pasted, inside):
    """The image `pasted` with the seam around the region `inside` hidden outside it. The colour offset across the seam,
    the difference of the Gaussian means (sigma 2 px) of the pasted pixels and of the ground at every boundary pixel, is
    added to the ground and fades linearly to zero over RIM_BAND px. No pixel of the region changes."""
    def blur(a):
        return cv2.GaussianBlur(a, (0, 0), 2)
    m = inside.astype(np.float32)
    ground = ground.astype(np.float32)
    own = blur(pasted.astype(np.float32) * m[..., None]) / np.maximum(blur(m), 1e-3)[..., None]
    around = blur(ground * (1 - m)[..., None]) / np.maximum(blur(1 - m), 1e-3)[..., None]
    offset = own - around
    dist, nearest = cv2.distanceTransformWithLabels((~inside).astype(np.uint8), cv2.DIST_L2, 5,
                                                    labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(inside)
    where = np.zeros((nearest.max() + 1, 2), int)  # label of a pasted pixel -> its position
    where[nearest[ys, xs]] = np.stack([ys, xs], 1)
    by, bx = np.nonzero(~inside & (dist <= RIM_BAND))
    ny, nx = where[nearest[by, bx]].T
    fade = (1 - dist[by, bx] / (RIM_BAND + 1))[:, None]
    out = pasted.copy()
    out[by, bx] = np.clip(ground[by, bx] + fade * offset[ny, nx], 0, 255).astype(out.dtype)
    return out


def paste(ground, image, region, dx, dy, blend):
    """Copy of the tile `ground` with the pixels `region` of `image` moved by (dx, dy) into it."""
    out = np.array(ground)
    ys, xs = region
    ty, tx = ys + dy, xs + dx
    out[ty, tx] = image[ys, xs]
    if blend == "rimkeep":  # a window around the region that holds the band and the support of the Gaussian
        pad = RIM_BAND + 10
        win = np.s_[max(0, ty.min() - pad):ty.max() + pad + 1, max(0, tx.min() - pad):tx.max() + pad + 1]
        inside = np.zeros((IMG, IMG), bool)
        inside[ty, tx] = True
        out[win] = fade_offset(np.asarray(ground[win]), out[win], inside[win])
    return out


class OpenGround:
    """Points of a STEP px grid on the test tiles without floods whose labelled neighbours are all intact or all
    major-damage or destroyed. The table is cached in <data>/open_ground.npz."""

    def __init__(self, data, te, event_of, sources):
        self.sources, self.event_of, self.checked = sources, event_of, set()
        cache = os.path.join(data, "open_ground.npz")
        if not os.path.exists(cache):
            self.build(data, te, cache)
        z = np.load(cache)
        self.occupied = {int(s): np.unpackbits(o)[:IMG * IMG].reshape(IMG, IMG).astype(bool)
                         for s, o in zip(z["scenes"], z["occupied"])}
        flood = set(te.scene_id[te.disaster_type == "flooding"])
        self.pool = {}
        for v in SITES:
            for s, x, y in z[v].tolist():
                if s not in flood:
                    self.pool.setdefault((v, event_of[s]), []).append((s, x, y))

    @staticmethod
    def build(data, te, cache):
        _, every = load_tables(data)  # also buildings without a damage label cover the ground
        every = every[every.scene_id.isin(set(te.scene_id))]
        y, cx, cy = te.label.to_numpy(), te.cx.to_numpy(), te.cy.to_numpy()
        gx, gy = (a.ravel() for a in np.meshgrid(*[np.arange(STEP // 2, IMG, STEP)] * 2))
        kernel = np.ones((2 * CLEAR + 1, 2 * CLEAR + 1), np.uint8)
        occupied, points = {}, {v: [] for v in SITES}
        for s, idx in te.groupby("scene_id").indices.items():
            occ = cv2.dilate((raster(polygons(every[every.scene_id == s].wkt_pre)) > 0).astype(np.uint8), kernel) > 0
            near = np.hypot(gx[:, None] - cx[idx][None], gy[:, None] - cy[idx][None]) < RADIUS
            n = near.sum(1)
            for v, fits in (("intact", y[idx] == 0), ("damaged", y[idx] >= 2)):
                ok = ~occ[gy, gx] & (n >= MIN_NBRS) & ((near & fits[None]).sum(1) == n)
                points[v] += [(s, a, b) for a, b in zip(gx[ok], gy[ok])]
                if ok.any():
                    occupied[s] = occ
        scenes = sorted(occupied)
        np.savez_compressed(cache, scenes=np.array(scenes), occupied=np.stack([np.packbits(occupied[s]) for s in scenes]),
                            **{v: np.array(points[v]) for v in SITES})

    def close_missing_data(self, s):
        """Black pixels of the pre- or the post-event image count as occupied."""
        if s not in self.checked:
            black = np.max([(np.asarray(src[s]).max(2) <= 2) for src in self.sources], 0).astype(np.uint8)
            self.occupied[s] = self.occupied[s] | (cv2.dilate(black, np.ones((9, 9), np.uint8)) > 0)
            self.checked.add(s)

    def draw(self, rng, v, region, cx, cy, own_scene):
        """A site of kind v on another tile of the building's event that is free for the whole region, or None."""
        pool = self.pool.get((v, self.event_of[own_scene]))
        if not pool:
            return None
        ys, xs = region
        for _ in range(TRIES):
            s, px, py = pool[int(rng.randint(len(pool)))]
            dx, dy = int(round(px - cx)), int(round(py - cy))
            yy, xx = ys + dy, xs + dx
            if s == own_scene or yy.min() < 0 or xx.min() < 0 or yy.max() >= IMG or xx.max() >= IMG:
                continue
            self.close_missing_data(s)
            if not self.occupied[s][yy, xx].any():
                return s, dx, dy
        return None


def choose_sites(args):
    """The order of the draws fixes the sites of the paper, with the footprints as OpenCV draws them since version 4.12.
    All groups contribute their first buildings, then the remaining concordant buildings follow, and every building draws
    its intact site before its damaged site."""
    if tuple(int(v) for v in cv2.__version__.split(".")[:2]) < (4, 12):
        raise SystemExit(f"the choice of the sites needs OpenCV 4.12 or later, this is {cv2.__version__}")
    scenes, te = test_buildings(args.data)
    event_of = scenes.set_index("scene_id").disaster.to_dict()
    ground = OpenGround(args.data, te, event_of, image_sources(args.image_dir or args.data, len(scenes)))
    polys, y, cat = polygons(te.wkt_pre), te.label.to_numpy(), categories(te)
    flood = (te.disaster_type == "flooding").to_numpy()
    rng = np.random.RandomState(0)
    groups = {"isolated damage": cat == "isolated damage", "concordant damage": (cat == "concordant") & (y > 0),
              "isolated intact": cat == "isolated intact", "concordant intact": (cat == "concordant") & (y == 0)}
    order = {g: rng.permutation(np.flatnonzero(m)) for g, m in groups.items()}
    queue = [(g, t) for g, ts in order.items() for t in ts[:FIRST]]
    queue += [(g, t) for g, ts in order.items() if g.startswith("concordant") for t in ts[FIRST:]]
    rows, regions = [], {}
    for g, t in queue:
        if flood[t]:
            continue
        r = {"building_id": te.building_id[t], "scene_id": te.scene_id[t], "label": y[t], "group": g,
             "event": te.disaster[t]}
        region = moved_region(polys[t])
        for v in SITES:
            r[f"{v}_scene"], r[f"{v}_dx"], r[f"{v}_dy"] = \
                ground.draw(rng, v, region, te.cx[t], te.cy[t], int(te.scene_id[t])) or (-1, 0, 0)
        rows.append(r)
        if r["intact_scene"] >= 0 and r["damaged_scene"] >= 0 and g != "isolated intact":
            regions[r["building_id"]] = np.stack(region).astype(np.int16)
        if len(rows) % 2000 == 0:
            print(f"  {len(rows)} buildings", flush=True)
    d = pd.DataFrame(rows)
    both = (d.intact_scene >= 0) & (d.damaged_scene >= 0)
    os.makedirs(args.out, exist_ok=True)
    for name, m in (("concordant", d.group.str.startswith("concordant")), ("isolated", d.group == "isolated damage")):
        # shuffled, so that the blocks of an unfinished run already form a random sample
        t = d[m & both].sample(frac=1, random_state=20261214)
        t.to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
        print(f"{name}: {m.sum()} candidates, {len(t)} with both sites")
    np.savez_compressed(os.path.join(args.out, "moved_pixels.npz"), building_id=np.array(list(regions)),
                        end=np.cumsum([p.shape[1] for p in regions.values()]), pixels=np.concatenate(list(regions.values()), 1))


def moved_pixels(folder):
    """{building_id: (ys, xs)} of moved_pixels.npz."""
    with np.load(os.path.join(folder, "moved_pixels.npz")) as z:
        parts = np.split(z["pixels"].astype(int), z["end"][:-1], 1)
        return dict(zip(z["building_id"].tolist(), parts))


def predict(args):
    import tile_models
    scenes, te = test_buildings(args.data)
    sources = image_sources(args.image_dir or args.data, len(scenes))
    t, regions = pd.read_csv(os.path.join(args.out, f"{args.targets}.csv")), moved_pixels(args.out)
    row = pd.Series(np.arange(len(te)), index=te.building_id)
    first = {int(s): int(i[0]) for s, i in te.groupby("scene_id").indices.items()}  # a table row of each tile
    folder = os.path.join(args.out, args.targets, args.blend, args.model)
    os.makedirs(folder, exist_ok=True)
    part, parts = (int(v) for v in args.part.split("/"))
    model, t0 = tile_models.build(args.model), time.time()
    for b in range(part, -(-len(t) // BLOCK), parts):
        f = os.path.join(folder, f"{b:05d}.npz")
        if os.path.exists(f):
            continue
        block = t.iloc[b * BLOCK:(b + 1) * BLOCK]
        probs = np.zeros((len(block), 2, 4))
        for k, r in enumerate(block.to_dict("records")):
            i = int(row[r["building_id"]])
            poly, region = polygons([te.wkt_pre[i]]), regions[r["building_id"]]
            for j, v in enumerate(SITES):
                s, dx, dy = r[f"{v}_scene"], r[f"{v}_dx"], r[f"{v}_dy"]
                pre, post = (paste(src[s], src[r["scene_id"]], region, dx, dy, args.blend) for src in sources)
                p = score(model, pre, post, poly, te, first[s], (dx, dy), target=i)[0]
                probs[k, j] = p / max(p.sum(), 1e-9)
        np.savez(f + ".tmp.npz", building_id=block.building_id.to_numpy(), probs=probs)
        os.replace(f + ".tmp.npz", f)
        print(f"block {b}: {len(block)} buildings ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["sites", "predict"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--image-dir", default=None, help="folder of pre.u8 and post.u8, e.g. a copy in /dev/shm")
    ap.add_argument("--out", default="results/relocation")
    ap.add_argument("--model", help="a model of tile_models.py")
    ap.add_argument("--blend", choices=["rimkeep", "hard"], default="rimkeep")
    ap.add_argument("--targets", choices=["concordant", "isolated"], default="concordant")
    ap.add_argument("--part", default="0/1", help="i/n scores every n-th block, starting with block i")
    args = ap.parse_args()
    if args.step == "sites":
        choose_sites(args)
    elif args.model is None:
        ap.error("predict needs --model")
    else:
        predict(args)


if __name__ == "__main__":
    main()
