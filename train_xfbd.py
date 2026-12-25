#!/usr/bin/env python
"""Paired training of the context classifier with and without xFBD composites (upper part of Table 9 of the paper).

Both runs of a seed start from the same weights and make the same number of updates. The --arm aug run draws every sample
uniformly from the 304,370 xBD training buildings and the 77,682 xFBD buildings within 64 px of a pasted one. The
--arm real run replaces every xFBD draw by a random xBD building. best.pt has the highest validation macro-F1, last.pt is
the final checkpoint. Writes the class scores of both on the xBD test set and of the first on the xFBD test set.

python train_xfbd.py --arm aug --seed 0 --out results/xfbd_paired/aug_s0
"""
import argparse
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from bda_data import BuildingDataset, ImageSource, load_tables
from bda_metrics import building_metrics
from train_bda import build_model, param_groups, predict, to_input

BATCH, EPOCHS = 128, 8


def dataset(data, image_dir, split, train=False):
    scenes, b = load_tables(data)
    b = b[(b.label >= 0) & (b.official == split)]
    if "dist_pasted" in b:
        b = b[b.dist_pasted <= 64]
    b = b.reset_index(drop=True)
    post, pre = (ImageSource(os.path.join(image_dir or data, f"{k}.u8"), len(scenes)) for k in ("post", "pre"))
    return b, BuildingDataset(b, post, pre, train=train)


def draws(seed, epoch, n_real, n_extra, arm):
    """Sample indices of an epoch, xBD buildings first. Both arms share every draw of an xBD building."""
    rng = np.random.default_rng(120260000 + 100 * seed + epoch)
    pool = n_real + n_extra
    i = rng.integers(0, pool, size=pool // BATCH * BATCH)
    if arm == "real":
        extra = i >= n_real
        i[extra] = rng.integers(0, n_real, size=extra.sum())
    return i


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["real", "aug"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="data")
    ap.add_argument("--xfbd-train", default="data_xfbd_tier1")
    ap.add_argument("--xfbd-test", default="data_xfbd_test")
    ap.add_argument("--image-dir", default=None, help="folder of the xBD pre.u8 and post.u8, e.g. a copy in /dev/shm")
    ap.add_argument("--weights", default="external/checkpoints/resnet50-11ad3fa6.pth")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = True

    real, real_ds = dataset(args.data, args.image_dir, "train", train=True)
    extra, extra_ds = dataset(args.xfbd_train, None, "xfbd_tier1", train=True)
    val, val_ds = dataset(args.data, args.image_dir, "val")
    pool_ds = torch.utils.data.ConcatDataset([real_ds, extra_ds])
    steps = len(pool_ds) // BATCH

    def loader(ds):
        return torch.utils.data.DataLoader(ds, batch_size=256, num_workers=args.workers, pin_memory=True)
    config = argparse.Namespace(inputs="pre+post", backbone="resnet50", separate_pre=False, weights=args.weights, lr=1e-4,
                                head_lr_mult=1.0)
    model = build_model(config)
    groups = param_groups(model, config)
    opt = torch.optim.AdamW(groups, lr=config.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=EPOCHS * steps, pct_start=0.05)
    best = -1.0
    for ep in range(EPOCHS):
        train_dl = torch.utils.data.DataLoader(
            pool_ds, batch_size=BATCH, sampler=draws(args.seed, ep, len(real), len(extra), args.arm).tolist(), drop_last=True,
            num_workers=args.workers, pin_memory=True, generator=torch.Generator().manual_seed(7000 + 100 * args.seed + ep))
        for batch in train_dl:
            x, y = to_input(batch, True), batch["label"].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(*x).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        f1 = building_metrics(val.label.to_numpy(), predict(model, loader(val_ds)))["overall"]["macro_f1"]
        print(f"epoch {ep + 1}/{EPOCHS} loss {loss.item():.3f} val macro-F1 {f1:.4f}", flush=True)
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))
    torch.save(model.state_dict(), os.path.join(args.out, "last.pt"))

    test = dataset(args.data, args.image_dir, "test")
    for checkpoint, name, (b, ds) in (("last", "test", test), ("best", "test", test),
                                      ("best", "xfbd_test", dataset(args.xfbd_test, None, "xfbd_test"))):
        model.load_state_dict(torch.load(os.path.join(args.out, checkpoint + ".pt"), map_location="cuda"))
        np.savez_compressed(os.path.join(args.out, f"{checkpoint}_{name}.npz"), building_id=b.building_id.to_numpy(),
                            label=b.label.to_numpy(), probs=predict(model, loader(ds)))


if __name__ == "__main__":
    main()
