#!/usr/bin/env python
"""The post-event image of İslahiye shifted onto the pre-event image by whole pixels (Sec. 3.4).

The displacement field of register_turkey.py is rounded to whole pixels and applied with nearest-neighbour sampling, so
that the image is moved but not resampled. The remaining offset is then measured in the same windows of 256 px and
printed for the windows around the scored buildings. The paper used OpenCV 5.0. Version 4.12 rounds the interpolated
field to the other side in a few places, which changes 0.2 % of the pixel values.

Writes <out>/ with post.npy, registration_windows_after.csv and links to the other files of <data>.
python register_turkey_int.py --data data_turkey --field data_turkey_reg --out data_turkey_regint
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd

from register_turkey import WIN, grad, measure


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data_turkey")
    ap.add_argument("--field", default="data_turkey_reg")
    ap.add_argument("--out", default="data_turkey_regint")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    z = np.load(os.path.join(a.field, "registration_field.npz"))
    fx, fy, step = z["fx"], z["fy"], int(z["step"])
    post = np.load(os.path.join(a.data, "post.npy"))
    H, W = post.shape[:2]
    reg = np.empty_like(post)
    xs = np.arange(W, dtype=np.float32)
    for y0 in range(0, H, 1024):
        y1 = min(H, y0 + 1024)
        ys = np.arange(y0, y1, dtype=np.float32)
        u, v = np.meshgrid(xs / step, ys / step)
        mx = xs[None, :] + np.round(cv2.remap(fx, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        my = ys[:, None] + np.round(cv2.remap(fy, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        reg[y0:y1] = cv2.remap(post, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_REFLECT)
    np.save(os.path.join(a.out, "post.npy"), reg)
    for f in os.listdir(a.data):
        if f != "post.npy" and not os.path.exists(os.path.join(a.out, f)):
            os.symlink(os.path.realpath(os.path.join(a.data, f)), os.path.join(a.out, f))

    b = pd.read_csv(os.path.join(a.data, "buildings.csv"))
    w, _ = measure(grad(np.load(os.path.join(a.data, "pre.npy"))), grad(reg), 0.15)
    w = w[w.x.between(b.cx.min() - WIN / 2, b.cx.max() + WIN / 2) & w.y.between(b.cy.min() - WIN / 2, b.cy.max() + WIN / 2)]
    w.to_csv(os.path.join(a.out, "registration_windows_after.csv"), index=False)
    offset = np.hypot(w.dx, w.dy)
    print(f"remaining offset in {len(w)} windows: median {offset.median():.2f} px, "
          f"at most 2 px in {100 * (offset <= 2).mean():.0f} %")


if __name__ == "__main__":
    main()
