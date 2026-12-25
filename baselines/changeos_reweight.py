"""Loss weight on discordant buildings for ChangeOS R101 (lower part of Table 9 of the paper).

The two runs of a seed differ only in the weight, 1 or 5, that the damage loss gives to the pixels of discordant training
buildings. They share the initial weights, the order of the images, the crops, flips and rotations, and 60,000 updates.
This file holds the part in which they differ, the marking of the pixels and the loss.

The authors of ChangeOS (https://github.com/Z-Zheng/ChangeOS) release the model for inference. For the training the
network was rebuilt in PyTorch. With the released weights it gives every test building the same level as the released
model. The settings follow the ChangeOS paper where it states them:
  data        the 8,652 of the 9,168 image pairs of train and tier3 that come with a target image, with flips, rotations by
              90 degrees and random crops of 640 px
  model       ResNet-101 with ImageNet weights, the other layers from scratch
  optimiser   SGD with momentum 0.9, weight decay 1e-4 and gradients clipped at a norm of 35, an initial learning rate of
              0.03 with a poly schedule of power 0.9, two GPUs with 8 pairs each and synchronised batch normalisation
  loss        binary cross-entropy and a Tversky loss (0.9 on false negatives) for the localisation, damage_loss for the
              damage, computed on each GPU
  checkpoint  the last one

The checkpoints are scored per building like every other model and stored as
results/changeos_reweight/w<1|5>_s<seed>/harness_preds.npz for analysis/retraining.py.
"""
import os
import sys

import numpy as np
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bda_data import load_tables, polygons  # noqa: E402
from harness import raster  # noqa: E402
from strata import categories  # noqa: E402

IGNORE = 255


def discordant_buildings(data="data"):
    """The training buildings that disagree with their labelled neighbours, 13,265 of 304,370 in xBD. Those of a tile are
    the buildings to mark in its label tile."""
    _, b = load_tables(data)
    b = b[(b.official == "train") & (b.label >= 0)].reset_index(drop=True)
    return b[np.isin(categories(b), ["isolated damage", "isolated intact", "level discordant"])]


def mark(target, buildings):
    """Pixels of a post-event label tile (0 background, 1 intact to 4 destroyed, 255 ignored) that lie in the post-event
    polygon of a discordant building of the tile and carry its class."""
    index = raster(polygons(buildings.wkt_post))
    level = np.r_[-1, buildings.label.to_numpy() + 1]
    return (index > 0) & (target == level[index])


def damage_loss(logits, target, marked, weight):
    """Cross-entropy of the damage classes with `weight` on the marked pixels, normalised by the sum of the weights."""
    loss = F.cross_entropy(logits, target, ignore_index=IGNORE, reduction="none")
    w = target.ne(IGNORE).float() + (weight - 1) * marked.float()
    return (loss * w).sum() / w.sum().clamp_min(1.0)
