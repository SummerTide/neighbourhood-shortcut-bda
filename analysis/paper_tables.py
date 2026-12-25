#!/usr/bin/env python
"""Tables of the paper from the stored predictions, on the CPU.

  xbd          Tables 3 to 7, A.1, A.2 and A.4 to A.7
  relocation   Tables 8 and A.3 and the relocated isolated buildings of App. A.2
  external     Table 10 (BRIGHT) and Table 11 (İslahiye)
  retraining   Table 9 and the changes of App. A.4
  text         matched false-alarm rate of Sec. 6.1, all models in İslahiye and the registration shifts of App. A.5
The .tex files hold the rows as they are printed in the paper, the .csv files hold numbers. The rows are those of the models
that are scored on the xBD test set, or of --models. Without the scores of the relocation test or of xFBD, their columns of
Tables 4 and 5 hold dashes, and without BRIGHT, Tables 3, A.4 and A.7 hold xBD only. A table whose own scores are missing is
left out, and the last lines name everything that is missing.

python analysis/paper_tables.py --out tables [--only xbd relocation external retraining text] [--models changeos_r101]
"""
import argparse
import functools
import os

import cf_plugin
import external
import retraining
import text_numbers
import xbd
from common import FOOTPRINT_INPUT, NAMES, building_table, choose_models

PARTS = ("xbd", "relocation", "external", "retraining", "text")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=PARTS, default=PARTS)
    ap.add_argument("--models", nargs="+", choices=list(NAMES), help="by default all that are scored on the xBD test set")
    ap.add_argument("--data", default="data", help="xBD tables, with data_xfbd_test in the same folder")
    ap.add_argument("--bright", default="data_bright")
    ap.add_argument("--islahiye", default="data_turkey_regint")
    ap.add_argument("--results", default="results")
    ap.add_argument("--graph", default="baselines/krgat/data/graph.npz",
                    help="building centroids in metres of baselines/krgat/prep_graph.py, for Table A.1")
    ap.add_argument("--out", default="tables")
    args = ap.parse_args()
    choose_models(args.results, args.models)
    os.makedirs(args.out, exist_ok=True)
    relocated, scene = os.path.join(args.results, "relocation"), os.path.join(args.results, "turkey_regint")
    cached = functools.lru_cache(None)
    test = cached(lambda: xbd.Test(args.data, args.results))
    relocation = cached(lambda: cf_plugin.Relocation(test(), relocated))
    bright = cached(lambda: external.bright(args.bright, args.results))
    chosen = args.models or list(NAMES)
    in_scene, pixel = [m for m in external.SCENE if m in chosen], [m for m in chosen if m not in FOOTPRINT_INPUT]
    missing = []

    def optional(what, compute, instead):
        """A part of a table that comes from other scores than the rest."""
        try:
            return compute()
        except FileNotFoundError as e:
            missing.append(f"{what}, " + (f"{e.filename} is missing" if e.filename else str(e)))
            return instead

    def write(names, compute):
        """Writes the tables that compute returns, lists of LaTeX lines as .tex and data frames as .csv."""
        for name, table in optional(names, compute, {}).items():
            f = os.path.join(args.out, name + (".tex" if isinstance(table, list) else ".csv"))
            if isinstance(table, list):
                with open(f, "w", encoding="utf-8") as fh:
                    fh.write("\n".join(table) + "\n")
                print(f"{f}: {len(table)} lines", flush=True)
            else:
                table.to_csv(f, index=False)
                print(f, table.round(1).to_string(index=False), sep="\n", flush=True)

    if "xbd" in args.only:
        tables = xbd.tables(
            test(), args.graph,
            relocated=lambda: optional("relocation columns of tab_baselines", lambda: cf_plugin.columns(relocation()), {}),
            bright_table=lambda: optional("BRIGHT column of tab_strata", lambda: {"BRIGHT": building_table(args.bright)}, {}),
            bright_gains=lambda: optional("BRIGHT rows of tab_app_gain", lambda: bright()[1], []),
            bright_events=lambda: optional("BRIGHT rows of tab_app_events", lambda: bright()[2], []))
        for name, table in tables.items():
            write(name, lambda: {name: table()})
    if "relocation" in args.only:
        write("tab_cf_plugin and tab_app_relocation", lambda: cf_plugin.tables(relocation()))
        write("natural_misses", lambda: {"natural_misses": cf_plugin.natural_misses(test(), relocated)})
    if "external" in args.only:
        write("tab_bright", lambda: bright()[0])
        write("tab_turkey", lambda: external.islahiye(args.islahiye, scene, in_scene)[0])
    if "retraining" in args.only:
        parts = [optional(f"{name} of tab_mitigation", lambda: compute(test(), os.path.join(args.results, folder)), None)
                 for name, compute, folder in (("upper part", retraining.composites, "xfbd_paired"),
                                               ("lower part", retraining.reweighting, "changeos_reweight"))]
        if any(parts):
            write("tab_mitigation", lambda: retraining.tables([p for p in parts if p]))
    if "text" in args.only:
        write("matched_threshold", lambda: {"matched_threshold": text_numbers.matched_threshold(
            test(), os.path.join(args.results, "harness_val"))})
        write("islahiye_models", lambda: {"islahiye_models": text_numbers.islahiye_models(
            args.islahiye, args.results, pixel)})
        write("registration_shifts", lambda: {
            "registration_shifts": text_numbers.registration_shifts(args.islahiye, args.results, in_scene)})
    for m in missing:
        print("missing:", m)


if __name__ == "__main__":
    main()
