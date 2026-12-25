"""The two models with footprint input behind the interface of harness.py, for the relocation test.

damage_triageformer  Damage-TriageFormer in its crop mode, trained on xBD with baselines/damage_triageformer. Each
                     footprint is cut from the post-event tile as in training, with 32 px of context, resized to 224 px
                     and passed through a JPEG round trip of quality 90.
krgat                KR-GAT, trained with baselines/krgat, the seed with the best validation macro-F1. The target is a node
                     with the embedding of its patch in the given tiles and with its own area, perimeter and disaster
                     token. The site is mapped to UTM by an affine fit to the building centroids of the receiving tile, and
                     the target receives messages from the 16 nearest test buildings of the event, with the edge features
                     of prep_graph.py. The other nodes keep their stored embeddings and edges.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

from tile_models import register

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DTF_DIR = os.path.join(ROOT, "baselines", "damage_triageformer")
KRGAT_DIR = os.path.join(ROOT, "baselines", "krgat")


def _bounds(parts):
    xy = np.concatenate(parts, 0)
    return xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()


@register("damage_triageformer")
class DamageTriageFormer:
    needs_footprints = True

    def __init__(self, run="runs/dtf_lvd"):
        sys.path.insert(0, DTF_DIR)
        import dtf_xbd as D
        self.D = D
        run = os.path.join(DTF_DIR, run)
        cfg = json.load(open(os.path.join(run, "config.json")))
        D.set_precision(cfg["precision"])
        self.norm = D.NORM[cfg["weights"]]
        self.model = D.build_model(cfg["weights"])
        self.model.load_state_dict(torch.load(os.path.join(run, "best.pth"), map_location="cuda"))
        self.model.eval()

    @torch.no_grad()
    def predict_buildings(self, pre, post, polys):
        D = self.D
        b = pd.DataFrame([_bounds(p) for p in polys], columns=["minx", "miny", "maxx", "maxy"])
        crops = [D.dtf_crop(post, box) for box in D.pixel_boxes(b)]
        x = torch.stack([D.normalise(D.unjpeg(D.jpeg(c)), *self.norm) for c in crops]).cuda()
        return self.model(x).float().cpu().numpy()  # gated head: already probabilities


@register("krgat")
class KRGAT:
    needs_footprints = True
    needs_site = True

    def __init__(self, kind="krgat", feat="ppc_r50"):
        sys.path.insert(0, KRGAT_DIR)
        import krgat as K
        from common import K_NN, ppc_box, ppc_patch
        from scipy.spatial import cKDTree
        self.K, self.k, self.ppc_box, self.ppc_patch = K, K_NN, ppc_box, ppc_patch
        g, X = K.load_inputs(feat)
        self.G = G = K.SplitGraph(g, 2, X)  # official test, harness order
        summ = pd.read_csv(os.path.join(KRGAT_DIR, "results", feat, "val_summary.csv"))
        seed = int(summ[summ.kind == kind].sort_values("macro_f1", ascending=False).iloc[0].seed)
        self.model = K.Net(kind, X.shape[1]).to(K.DEV)
        self.model.load_state_dict(torch.load(os.path.join(KRGAT_DIR, "results", feat, f"{kind}_s{seed}", "best.pt"),
                                              map_location=K.DEV))
        self.model.eval()
        self.encode = K.frozen_encoder(feat)
        self.xy = np.stack([g["x"][G.idx], g["y"][G.idx]], 1)
        b = pd.read_csv(os.path.join(ROOT, "data", "buildings.csv"), usecols=["building_id", "cx", "cy"])
        pix = b.set_index("building_id").loc[g["building_id"][G.idx]]
        self.pix = pix[["cx", "cy"]].to_numpy(np.float64)
        self.trees = {e: (np.flatnonzero(G.event_np == e), cKDTree(self.xy[G.event_np == e])) for e in np.unique(G.event_np)}
        self.affine = {}
        print(f"  krgat wrapper: {kind} seed {seed}, {G.n} test nodes", flush=True)

    def _to_utm(self, scene, px):
        if scene not in self.affine:
            rows = np.flatnonzero(self.G.scene == scene)
            A = np.c_[self.pix[rows], np.ones(len(rows))]
            self.affine[scene] = np.linalg.lstsq(A, self.xy[rows], rcond=None)[0]
        return np.r_[px, 1.0] @ self.affine[scene]

    @torch.no_grad()
    def predict_buildings(self, pre, post, polys, site, shift, target):
        assert len(polys) == 1 and target is not None
        K, G, dev = self.K, self.G, self.K.DEV
        t, s = int(target), int(site)
        emb = self.encode(self.ppc_patch(pre, post, self.ppc_box(*_bounds(polys[0])))[None])
        xt = torch.cat([torch.from_numpy(emb).to(dev), G.x[t:t + 1, -2:]], 1).float()
        if s == t or (G.scene[s] == G.scene[t] and tuple(shift) == (0, 0)):
            pos, ev = self.xy[t], G.event_np[t]  # in place
        else:
            pos, ev = self._to_utm(G.scene[s], self.pix[t] + np.asarray(shift, np.float64)), G.event_np[s]
        rows, tree = self.trees[ev]
        _, j = tree.query(pos, k=self.k + 1)
        nb = [r for r in rows[j] if r != t][:self.k]
        nodes, nbr, cpos = K.ego_union(G, np.array(nb), hops=1)
        nodes_t = torch.from_numpy(nodes).to(dev)
        dxy = self.xy[nb] - pos
        dist = np.hypot(dxy[:, 0], dxy[:, 1])
        safe = np.maximum(dist, 1e-6)
        u_t = np.stack([dist / 100.0, dxy[:, 0] / safe, dxy[:, 1] / safe], -1).astype(np.float32)
        x = G.x[nodes_t].float()
        x[torch.from_numpy(nodes == t).to(dev)] = xt  # the target as a 2-hop node too (in place) carries its new embedding
        x = torch.cat([x, xt])
        nbr_all = np.concatenate([nbr, cpos[None]]).astype(np.int64)
        u = torch.cat([G.u[nodes_t], torch.from_numpy(u_t[None]).to(dev)])
        d = torch.cat([G.d[nodes_t], torch.from_numpy(dist[None].astype(np.float32)).to(dev)])
        r = torch.cat([G.rollup[nodes_t], G.rollup[t:t + 1]])
        lo = self.model(x, torch.from_numpy(nbr_all).to(dev), u, d, r)
        return torch.softmax(lo.float(), 1)[-1:].cpu().numpy()
