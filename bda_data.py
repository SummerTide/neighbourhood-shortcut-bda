"""Building-level samples for footprint-conditioned damage assessment.

A sample is one building of the inventory. The crop is a square around the bounding box of its pre-event footprint with
context_px px at each end of the longer side, at least MIN_SIDE px wide. The sample holds the post-event crop, the
pre-event crop of the same window if the model takes it, and the footprint mask, all resized to SIZE x SIZE px.
"""
import os

import cv2
import numpy as np
import pandas as pd
import torch
from shapely import wkt as shapely_wkt

cv2.setNumThreads(0)  # no OpenCV thread pools inside DataLoader workers

IMG = 1024
SIZE = 224
CONTEXT_PX = 32
MIN_SIDE = 64
N_CLASSES = int(os.environ.get("BDA_N_CLASSES", 4))  # 3 for BRIGHT (intact, damaged, destroyed)


def load_tables(data):
    scenes = pd.read_csv(os.path.join(data, "scenes.csv"))
    buildings = pd.read_csv(os.path.join(data, "buildings.csv"))
    buildings = buildings.merge(scenes[["scene_id", "official", "disaster"]], on="scene_id")
    return scenes, buildings


def polygons(wkts):
    out = []
    for w in wkts:
        g = shapely_wkt.loads(w)
        geoms = getattr(g, "geoms", [g])
        out.append([np.asarray(p.exterior.coords, np.float32) for p in geoms if not p.is_empty])
    return out


class ImageSource:
    """uint8 images of shape (n, 1024, 1024, 3) in the order of scenes.csv."""

    def __init__(self, path, n):
        self.path, self.n, self.mm = path, n, None

    def __getitem__(self, scene_id):
        if self.mm is None:  # opened in each DataLoader worker
            self.mm = np.memmap(self.path, np.uint8, "r", shape=(self.n, IMG, IMG, 3))
        return self.mm[scene_id]


def crop(img, cx, cy, side):
    """Square window of `side` px around (cx, cy), zero beyond the tile, resized to SIZE px, and its corner."""
    c0, r0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    out = np.zeros((side, side, 3), np.uint8)
    rs, re, cs, ce = max(0, r0), min(IMG, r0 + side), max(0, c0), min(IMG, c0 + side)
    if re > rs and ce > cs:
        out[rs - r0:re - r0, cs - c0:ce - c0] = img[rs:re, cs:ce]
    interp = cv2.INTER_AREA if side > SIZE else cv2.INTER_LINEAR
    return cv2.resize(out, (SIZE, SIZE), interpolation=interp), c0, r0


class BuildingDataset(torch.utils.data.Dataset):
    """tight_margin (px) blanks every crop pixel farther than that from the footprint, as for the tight-crop expert.

    swap_p (training only) is the probability of a neighbourhood swap, as for the swap-trained expert. The building and a
    rim of a width drawn between swap_margin[0] and swap_margin[1] px are blended with Poisson blending into the
    surroundings of another building of the same event at the same scale, in the pre- and the post-event crop. The other
    building is a damaged one half of the time, and the label stays that of the building in the centre."""

    def __init__(self, buildings, post_src, pre_src=None, train=False, context_px=CONTEXT_PX, tight_margin=None,
                 swap_p=0.0, swap_margin=(2, 12)):
        b = buildings.reset_index(drop=True)
        self.polys = polygons(b.wkt_pre)
        self.scene = b.scene_id.to_numpy().astype(int)
        self.box = b[["minx", "miny", "maxx", "maxy"]].to_numpy(np.float32)
        self.labels = b.label.to_numpy().astype(int)
        self.post_src, self.pre_src, self.train = post_src, pre_src, train
        self.context_px, self.tight_margin = context_px, tight_margin
        self.swap_p, self.swap_margin = swap_p if train else 0.0, swap_margin
        if self.swap_p:
            self.event = pd.factorize(b.disaster)[0]
            self.of_event = [np.flatnonzero(self.event == e) for e in range(self.event.max() + 1)]
            self.damaged_of_event = [a[self.labels[a] >= 1] for a in self.of_event]

    def __len__(self):
        return len(self.labels)

    def _donor(self, i):
        damaged, every = self.damaged_of_event[self.event[i]], self.of_event[self.event[i]]
        return np.random.choice(damaged) if np.random.rand() < 0.5 and len(damaged) else np.random.choice(every)

    @staticmethod
    def _blend(own, other, keep):
        """own inside keep, blended into other."""
        x, y, w, h = cv2.boundingRect(keep.astype(np.uint8))
        try:  # seamlessClone centres the bounding box of the mask on the given point
            return cv2.seamlessClone(np.ascontiguousarray(own), np.ascontiguousarray(other), keep.astype(np.uint8) * 255,
                                     (x + w // 2, y + h // 2), cv2.NORMAL_CLONE)
        except cv2.error:  # the region touches the border of the crop
            return np.where(keep[..., None], own, other)

    def __getitem__(self, i):
        minx, miny, maxx, maxy = self.box[i]
        side = int(max(MIN_SIDE, np.ceil(max(maxx - minx, maxy - miny)) + 2 * self.context_px))
        cx, cy, scale = (minx + maxx) / 2, (miny + maxy) / 2, SIZE / side
        post, c0, r0 = crop(self.post_src[self.scene[i]], cx, cy, side)
        pre = None if self.pre_src is None else crop(self.pre_src[self.scene[i]], cx, cy, side)[0]
        mask = np.zeros((SIZE, SIZE), np.uint8)
        for p in self.polys[i]:
            cv2.fillPoly(mask, [np.round((p - np.array([c0, r0], np.float32)) * scale).astype(np.int32)], 255)

        def within(margin):  # crop pixels of the footprint and a rim of that many image pixels
            k = 2 * int(round(margin * scale)) + 1
            return cv2.dilate(mask, np.ones((k, k), np.uint8)) > 0
        if self.swap_p and np.random.rand() < self.swap_p:
            keep = within(np.random.uniform(*self.swap_margin))
            j = self._donor(i)
            jx, jy = self.box[j, [0, 2]].mean(), self.box[j, [1, 3]].mean()
            post = self._blend(post, crop(self.post_src[self.scene[j]], jx, jy, side)[0], keep)
            if pre is not None:
                pre = self._blend(pre, crop(self.pre_src[self.scene[j]], jx, jy, side)[0], keep)
        if self.tight_margin is not None:
            outside = ~within(self.tight_margin)
            post[outside] = 0
            if pre is not None:
                pre[outside] = 0
        out = {"post": torch.from_numpy(post), "mask": torch.from_numpy(mask), "label": int(self.labels[i]), "index": i}
        if pre is not None:
            out["pre"] = torch.from_numpy(pre)
        return out
