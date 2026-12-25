#!/usr/bin/env python
"""Train a crop classifier on xBD or BRIGHT, among them the two experts of the plug-in.

Trains on the official training split (train and tier3 of xBD), keeps the checkpoint with the highest macro-F1 on the
validation split (hold) as <out>/best.pt, and is then scored as model crop_<name of the out folder> with harness.py.

A Siamese ResNet-50 receives the crop of each date and the footprint mask as a fourth channel, and the head receives the
post-event feature and its difference from the pre-event one. --separate-pre gives the pre-event image its own encoder,
for BRIGHT with optical images before and SAR images after the event. --backbone dinov3_vitl16_sat fine-tunes DINOv3.

tight-crop expert     python train_bda.py --context-px 8 --tight-margin 4 --out results/rn50_pre_post_tight
swap-trained expert   python train_bda.py --swap-p 0.5 --discordance-weight 5 --out results/rn50_pre_post_pswap_dw5
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision

from bda_data import CONTEXT_PX, N_CLASSES, BuildingDataset, ImageSource, load_tables
from bda_metrics import building_metrics
from strata import categories

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
DINOV3_SAT = "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"


def with_mask_channel(conv):
    """The first convolution with a fourth input channel, the footprint mask, that starts with zero weights."""
    new = torch.nn.Conv2d(4, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=conv.bias is not None)
    with torch.no_grad():
        new.weight[:, :3] = conv.weight
        new.weight[:, 3:] = 0.0
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


def head(dim, n_classes):
    return torch.nn.Sequential(torch.nn.Linear(dim, 512), torch.nn.ReLU(), torch.nn.Dropout(0.2),
                               torch.nn.Linear(512, n_classes))


class CropNet(torch.nn.Module):
    """ResNet-50 on [RGB, footprint mask], shared between the dates unless separate_pre is set."""

    def __init__(self, weights, use_pre, n_classes=N_CLASSES, separate_pre=False):
        super().__init__()

        def encoder():
            net = torchvision.models.resnet50()
            net.load_state_dict(torch.load(weights, map_location="cpu"))
            net.conv1, net.fc = with_mask_channel(net.conv1), torch.nn.Identity()
            return net
        self.backbone, self.use_pre = encoder(), use_pre
        if use_pre and separate_pre:
            self.backbone_pre = encoder()
        self.head = head(2048 * (2 if use_pre else 1), n_classes)

    def forward(self, post, mask, pre=None):
        f_post = self.backbone(torch.cat([post, mask], 1))
        if not self.use_pre:
            return self.head(f_post)
        f_pre = getattr(self, "backbone_pre", self.backbone)(torch.cat([pre, mask], 1))
        return self.head(torch.cat([f_post, f_post - f_pre], 1))


class ViTCropNet(torch.nn.Module):
    """DINOv3 ViT on [RGB, footprint mask]. A crop is described by the class token and the mean patch token."""

    SAT_MEAN, SAT_STD = (0.430, 0.411, 0.296), (0.213, 0.156, 0.143)

    def __init__(self, hub_dir, repo, use_pre, n_classes=N_CLASSES):
        super().__init__()
        sys.path.insert(0, repo)
        from dinov3.hub import backbones
        net = backbones.dinov3_vitl16(pretrained=False, weights=DINOV3_SAT)
        net.load_state_dict(torch.load(os.path.join(hub_dir, "checkpoints", DINOV3_SAT), map_location="cpu"), strict=True)
        net.patch_embed.proj, net.patch_embed.in_chans = with_mask_channel(net.patch_embed.proj), 4
        self.backbone, self.use_pre = net, use_pre
        self.head = head(2 * net.embed_dim * (2 if use_pre else 1), n_classes)
        # to_input normalises with the ImageNet statistics, the satellite model expects its own
        self.register_buffer("scale", (STD.view(3) / torch.tensor(self.SAT_STD)).view(1, 3, 1, 1))
        self.register_buffer("shift", ((MEAN.view(3) - torch.tensor(self.SAT_MEAN)) / torch.tensor(self.SAT_STD)).view(1, 3, 1, 1))

    def embed(self, img, mask):
        out = self.backbone.forward_features(torch.cat([img * self.scale + self.shift, mask], 1))
        return torch.cat([out["x_norm_clstoken"], out["x_norm_patchtokens"].mean(1)], 1)

    def forward(self, post, mask, pre=None):
        f_post = self.embed(post, mask)
        if not self.use_pre:
            return self.head(f_post)
        return self.head(torch.cat([f_post, f_post - self.embed(pre, mask)], 1))


def build_model(args, n_classes=N_CLASSES):
    use_pre = args.inputs == "pre+post"
    if args.backbone == "resnet50":
        return CropNet(args.weights, use_pre, n_classes, args.separate_pre).cuda().to(memory_format=torch.channels_last)
    return ViTCropNet(args.hub_dir, args.dinov3_repo, use_pre, n_classes).cuda()


def param_groups(model, args):
    """Encoder(s) at lr, head at lr x head_lr_mult."""
    enc = [p for m in (model.backbone, getattr(model, "backbone_pre", None)) if m is not None for p in m.parameters()]
    return [{"params": enc, "lr": args.lr}, {"params": list(model.head.parameters()), "lr": args.lr * args.head_lr_mult}]


def to_input(batch, augment):
    """(post, mask, pre) on the GPU, with the same random rotation and flip for all of them when augment is set."""
    def img(x):
        x = x.cuda(non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
        return (x - MEAN.cuda()) / STD.cuda()
    post = img(batch["post"])
    mask = batch["mask"].cuda(non_blocking=True).float().div_(255).unsqueeze(1)
    pre = img(batch["pre"]) if "pre" in batch else None
    if augment:
        k = int(torch.randint(4, (1,)))
        flip = bool(torch.rand(1) < 0.5)

        def geo(x):
            if x is None:
                return None
            x = torch.rot90(x, k, dims=(2, 3))
            return x.flip(3) if flip else x
        post, mask, pre = geo(post), geo(mask), geo(pre)
    cl = torch.channels_last
    return post.contiguous(memory_format=cl), mask.contiguous(memory_format=cl), \
        None if pre is None else pre.contiguous(memory_format=cl)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs, idx = [], []
    for batch in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            probs.append(F.softmax(model(*to_input(batch, False)).float(), 1).cpu())
        idx.append(batch["index"])
    model.train()
    p = torch.cat(probs).numpy()
    out = np.zeros_like(p)
    out[torch.cat(idx).numpy()] = p
    return out


def sampling_weights(tr, weight):
    """`weight` for training buildings that disagree with their labelled neighbours, 1 for the others."""
    hard = np.isin(categories(tr.reset_index(drop=True)), ["isolated damage", "isolated intact", "level discordant"])
    print(f"{hard.sum()} of {len(tr)} training buildings are discordant and drawn {weight} times as often", flush=True)
    return torch.as_tensor(np.where(hard, weight, 1.0), dtype=torch.double)


def train(args, model, tr, va, post_src, pre_src):
    loader = torch.utils.data.DataLoader
    crops = {"context_px": args.context_px, "tight_margin": args.tight_margin}
    train_ds = BuildingDataset(tr, post_src, pre_src, train=True, swap_p=args.swap_p,
                               swap_margin=tuple(float(v) for v in args.swap_margin.split(",")), **crops)
    order = {"shuffle": True}
    if args.discordance_weight != 1:
        w = sampling_weights(tr, args.discordance_weight)
        order = {"sampler": torch.utils.data.WeightedRandomSampler(w, len(w))}
    train_dl = loader(train_ds, batch_size=args.batch, drop_last=True, num_workers=args.workers, pin_memory=True,
                      persistent_workers=True, **order)
    val_dl = loader(BuildingDataset(va, post_src, pre_src, **crops), batch_size=256, num_workers=args.workers, pin_memory=True)
    groups = param_groups(model, args)
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups],
                                                total_steps=args.epochs * len(train_dl), pct_start=0.05)
    best, t0, log = -1.0, time.time(), []
    for ep in range(args.epochs):
        for batch in train_dl:
            x, y = to_input(batch, True), batch["label"].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(*x).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        m = building_metrics(va.label.to_numpy(), predict(model, val_dl))["overall"]
        log.append({"epoch": ep + 1, "loss": loss.item(), **m})
        print(f"epoch {ep + 1}/{args.epochs} loss {loss.item():.3f} val macro-F1 {m['macro_f1']:.3f} "
              f"QWK {m['qwk']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if m["macro_f1"] > best:
            best = m["macro_f1"]
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))
    pd.DataFrame(log).to_csv(os.path.join(args.out, "val_log.csv"), index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--image-dir", default=None, help="folder of pre.u8 and post.u8, e.g. a copy in /dev/shm")
    ap.add_argument("--inputs", choices=["post", "pre+post"], default="pre+post")
    ap.add_argument("--context-px", type=int, default=CONTEXT_PX, help="margin around the footprint box (px)")
    ap.add_argument("--tight-margin", type=float, default=None, help="blank crop pixels farther than this from the footprint (px)")
    ap.add_argument("--swap-p", type=float, default=0.0, help="probability of a neighbourhood swap per training sample")
    ap.add_argument("--swap-margin", default="2,12", help="range of the rim that stays with the building in a swap (px)")
    ap.add_argument("--discordance-weight", type=float, default=1.0,
                    help="draw training buildings that disagree with their neighbours this many times as often")
    ap.add_argument("--backbone", choices=["resnet50", "dinov3_vitl16_sat"], default="resnet50")
    ap.add_argument("--separate-pre", action="store_true", help="separate ResNet-50 for the pre-event image")
    ap.add_argument("--weights", default="external/checkpoints/resnet50-11ad3fa6.pth", help="ImageNet weights of the ResNet-50")
    ap.add_argument("--hub-dir", default="external/torch_hub", help="holds checkpoints/ with the DINOv3 weights")
    ap.add_argument("--dinov3-repo", default="external/dinov3")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr-mult", type=float, default=1.0, help="learning rate of the head = lr x this")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="results/<name>")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as fh:
        json.dump(vars(args), fh, indent=1)

    scenes, b = load_tables(args.data)
    folder = args.image_dir or args.data
    post_src = ImageSource(os.path.join(folder, "post.u8"), len(scenes))
    pre_src = ImageSource(os.path.join(folder, "pre.u8"), len(scenes)) if args.inputs == "pre+post" else None
    tr, va = (b[(b.label >= 0) & (b.official == s)] for s in ("train", "val"))
    print(f"{len(tr)} training and {len(va)} validation buildings", flush=True)
    train(args, build_model(args), tr, va, post_src, pre_src)


if __name__ == "__main__":
    main()
