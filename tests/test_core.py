"""Checks of the fusion, the strata, the relocation test and the reweighting on small examples, without data or a GPU.

python tests/test_core.py    or    pytest tests
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis"), os.path.join(ROOT, "baselines")]
from cf_plugin import before_and_after  # noqa: E402
from changeos_reweight import IGNORE, damage_loss, mark  # noqa: E402
from relocation import IMG, RIM_BAND, OpenGround, moved_region, paste  # noqa: E402
from scoring import EPS, damaged, fuse, level, log_scores, normalised, p_damaged  # noqa: E402
from strata import categories  # noqa: E402

RNG = np.random.default_rng(0)


def test_fusion_is_the_product_of_every_class():
    p = RNG.dirichlet(np.ones(4), (3, 50))
    product = np.prod(p + EPS, 0)
    z = fuse(*p)
    assert np.array_equal(level(z), product.argmax(1))
    assert np.allclose(p_damaged(z), 1 - product[:, 0] / product.sum(1))


def test_classes_are_not_merged_before_the_fusion():
    # the model sees minor damage, both experts see destruction, so no damage class is supported by all three
    base, expert = np.array([[0.40, 0.58, 0.01, 0.01]]), np.array([[0.40, 0.01, 0.01, 0.58]])
    merged = np.prod([[q[0, 0], 1 - q[0, 0]] for q in (base, expert, expert)], 0)
    assert merged.argmax() == 1 and not damaged(fuse(base, expert, expert))[0]


def test_a_class_without_score_keeps_a_finite_logarithm():
    assert np.allclose(log_scores([[2, 0, 0, 0]]), np.log([[1 + 1e-6, 1e-6, 1e-6, 1e-6]]))


def test_scale_of_the_scores_does_not_matter():
    p = RNG.dirichlet(np.ones(4), 20)
    assert np.allclose(fuse(p, 3 * p), fuse(p, p))


def test_building_without_scores_follows_the_experts():
    nothing, expert = np.zeros((1, 4)), np.array([[0.1, 0.1, 0.1, 0.7]])
    assert np.allclose(normalised(nothing), 0.25)
    assert level(fuse(nothing, expert))[0] == 3


def test_flood_buildings_keep_the_model():
    base, expert = RNG.dirichlet(np.ones(4), (2, 30))
    flood = np.arange(30) < 10
    z = fuse(base, expert, keep=flood)
    assert np.array_equal(z[flood], log_scores(base)[flood]) and np.array_equal(z[~flood], fuse(base, expert)[~flood])


def test_weights_of_the_experts():
    p = RNG.dirichlet(np.ones(4), (3, 20))
    assert np.allclose(fuse(*p, weights=np.array([0.5, 2])), log_scores(p[0]) + 0.5 * log_scores(p[1]) + 2 * log_scores(p[2]))
    try:
        fuse(*p, weights=[0.5])
    except ValueError:
        return
    raise AssertionError("accepted one weight for two experts")


def test_merged_or_negative_scores_are_refused():
    for bad in (np.array([[0.4, 0.6]]), np.array([[0.5, 0.6, -0.1, 0.0]])):
        try:
            log_scores(bad)
        except ValueError:
            continue
        raise AssertionError("accepted")


def test_strata():
    def tile(scene, own, others, distance=10):
        """A building at the centre of a tile and its neighbours around it."""
        a = np.linspace(0, 2 * np.pi, len(others), endpoint=False)
        return pd.DataFrame({"scene_id": scene, "label": [own, *others], "cx": np.r_[500, 500 + distance * np.cos(a)],
                             "cy": np.r_[500, 500 + distance * np.sin(a)]})
    cases = [("isolated damage", 3, [0, 0, 0, 0], 63), ("no neighbour", 3, [0, 0, 0, 0], 65),
             ("isolated damage", 3, [0, 0, 0, 0]), ("isolated damage", 1, [0, 0, 0, 0, 3]),
             ("isolated intact", 0, [3, 2, 1, 0]), ("level discordant", 1, [3, 3, 3, 3]),
             ("concordant", 2, [2, 2, 2, 0]), ("concordant", 0, [0, 0, 0, 1]), ("mixed", 0, [0, 3]), ("no neighbour", 3, []),
             # exactly a quarter of the neighbours is damaged, with the level of the building or with another one
             ("mixed", 3, [0, 0, 0, 3]), ("level discordant", 3, [0, 0, 0, 1])]
    te = pd.concat([tile(i, *case[1:]) for i, case in enumerate(cases)], ignore_index=True)
    first = te.groupby("scene_id").head(1).index
    assert list(categories(te)[first]) == [case[0] for case in cases]


def test_relocation_keeps_the_pixels_of_the_building():
    image, ground = RNG.integers(0, 256, (2, IMG, IMG, 3), dtype=np.uint8)
    region = moved_region([np.array([[300, 300], [340, 300], [340, 330], [300, 330]], np.float32)])
    ys, xs = region
    dx, dy = 200, -100
    inside = np.zeros((IMG, IMG), bool)
    inside[ys + dy, xs + dx] = True
    far = np.ones((IMG, IMG), bool)
    d = RIM_BAND + 1
    far[ys.min() + dy - d:ys.max() + dy + d + 1, xs.min() + dx - d:xs.max() + dx + d + 1] = False
    for blend in ("hard", "rimkeep"):
        out = paste(ground, image, region, dx, dy, blend)
        assert np.array_equal(out[ys + dy, xs + dx], image[ys, xs])
        assert np.array_equal(out[far], ground[far])
        assert np.array_equal(out[~inside], ground[~inside]) == (blend == "hard")


def test_rim_of_4_px_and_band_of_6_px():
    region = moved_region([np.array([[300, 300], [340, 300], [340, 330], [300, 330]], np.float32)])
    ys, xs = region
    assert (ys.min(), ys.max(), xs.min(), xs.max(), len(ys)) == (296, 334, 296, 344, 39 * 49)
    ground, image = (np.full((IMG, IMG, 3), v, np.uint8) for v in (100, 170))
    for blend, band in (("rimkeep", [160, 150, 140, 130, 120, 110]), ("hard", [100] * 6)):
        out = paste(ground, image, region, 200, -100, blend)
        assert np.abs(out[215, 544:553, 0].astype(int) - [170, *band, 100, 100]).max() <= 1  # from the rim outwards


def example_tiles(folder):
    """Six test tiles of one event, the last one a flood, with buildings of 16 px, written as tables into the folder."""
    square, at = "POLYGON (({0} {1}, {2} {1}, {2} {3}, {0} {3}, {0} {1}))", [(482, 480), (540, 480), (480, 540), (540, 540), (510, 440)]
    labels = [0, 0, 0, 0, 0], [3, 2, 3, 3, 2], [3, 3, 3, 3, 0], [1, 1, 1, 1, 1], [3, 3, 3], [3, 3, 3, 3, 3]
    te = pd.DataFrame([{"scene_id": s, "label": y, "cx": cx, "cy": cy, "disaster_type": "flooding" if s == 5 else "wind",
                        "wkt_pre": square.format(cx - 8, cy - 8, cx + 8, cy + 8)}
                       for s, tile in enumerate(labels) for y, (cx, cy) in zip(tile, at)])
    te.to_csv(os.path.join(folder, "buildings.csv"))
    pd.DataFrame({"scene_id": range(6), "official": "test", "disaster": "event"}).to_csv(os.path.join(folder, "scenes.csv"))
    return te, dict.fromkeys(range(6), "event")


def test_sites_have_neighbours_of_one_kind_and_open_ground():
    with tempfile.TemporaryDirectory() as folder:
        te, event_of = example_tiles(folder)
        ground = OpenGround(folder, te, event_of, None)
    # no site beside minor damage, beside three buildings or on the flood tile, and one on tile 2 where its intact
    # building lies farther than 64 px
    tiles = {kind: {s for s, _, _ in ground.pool[kind, "event"]} for kind in ("intact", "damaged")}
    assert tiles == {"intact": {0}, "damaged": {1, 2}}
    for (kind, _), points in ground.pool.items():
        for s, x, y in points:
            b = te[te.scene_id == s]
            near = b[np.hypot(b.cx - x, b.cy - y) < 64]
            assert len(near) >= 4 and ((near.label == 0) if kind == "intact" else (near.label >= 2)).all()
            assert (np.maximum(abs(b.cx - x), abs(b.cy - y)) > 8 + 2).all()


def test_sites_are_free_and_on_another_tile():
    region = moved_region([np.array([[100, 100], [106, 100], [106, 106], [100, 106]], np.float32)])
    image = np.full((6, IMG, IMG, 3), 200, np.uint8)
    with tempfile.TemporaryDirectory() as folder:
        te, event_of = example_tiles(folder)
        ground = OpenGround(folder, te, event_of, [image, image])
        black = image.copy()
        black[0, 440:560, 440:560] = 0
        no_data = OpenGround(folder, te, event_of, [image, black])
    rng, b = np.random.RandomState(0), te[te.scene_id == 0]
    for _ in range(50):
        s, dx, dy = ground.draw(rng, "intact", region, 103, 103, 1)
        x, y = region[1] + dx, region[0] + dy
        assert s == 0 and (np.maximum(abs(x[:, None] - b.cx.to_numpy()), abs(y[:, None] - b.cy.to_numpy())) > 8 + 2).all()
    assert ground.draw(rng, "intact", region, 103, 103, 0) is None  # the only tile with intact neighbours is its own
    assert no_data.draw(rng, "intact", region, 103, 103, 1) is None


def test_buildings_wrong_in_place_do_not_count():
    # rows are buildings, with [alone, first expert pair, second pair] in place, at the agreeing and at the other site
    right = np.array([[[0, 0, 0], [1, 1, 1], [0, 0, 0]],    # wrong before and after the move, so no decision changes
                      [[1, 0, 1], [1, 1, 1], [0, 0, 1]],    # the first pair is wrong in place
                      [[1, 1, 1], [1, 1, 1], [0, 0, 1]],
                      [[1, 1, 1], [1, 1, 1], [0, 1, 1]],
                      [[1, 1, 1], [0, 0, 0], [1, 1, 0]]], bool)
    alone, plugin = before_and_after(right, np.zeros(5, int), np.ones((1, 1)))
    assert np.allclose(alone, 100 * (2 / 3 + 3 / 4) / 2) and np.allclose(plugin, 100 * (1 / 3 + 1 / 4) / 2)


def test_reweighting_counts_marked_pixels_five_times():
    b = pd.DataFrame({"wkt_post": ["POLYGON ((10 10, 19 10, 19 19, 10 19, 10 10))"], "label": [3]})
    target = np.zeros((IMG, IMG), np.uint8)
    target[10:20, 10:15], target[10:20, 15:20], target[30:40, 30:40], target[50:60, 50:60] = 4, 2, 4, IGNORE
    marked = mark(target, b)  # the pixels of the building that carry its class
    assert marked.sum() == 50 and marked[10:20, 10:15].all()
    y, m = torch.from_numpy(target[:64, :64]).long(), torch.from_numpy(marked[:64, :64])
    logits = torch.randn(5, 64, 64, generator=torch.Generator().manual_seed(0))
    loss = torch.nn.functional.cross_entropy(logits.flatten(1).T, y.flatten(), ignore_index=IGNORE, reduction="none")
    for weight in (1, 5):
        times = torch.where(m.flatten(), weight, 1)[y.flatten() != IGNORE]
        repeated = loss[y.flatten() != IGNORE].repeat_interleave(times)
        assert torch.isclose(damage_loss(logits[None], y[None], m[None], weight), repeated.mean())


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("passed", name)
