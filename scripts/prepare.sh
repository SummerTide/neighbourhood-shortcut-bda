#!/bin/bash
# Tables and image files of the datasets, on the CPU. The downloads are expected in datasets/ as listed in README.md.
#   bash scripts/prepare.sh xbd         xBD, enough to train the experts and to test a model on xBD
#   bash scripts/prepare.sh xfbd        xFBD, needs the tables of xBD
#   bash scripts/prepare.sh bright
#   bash scripts/prepare.sh islahiye    0.5 m grid, displacement field between the two dates, post-event image shifted by whole pixels
#   bash scripts/prepare.sh             all of them
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || set -- xbd xfbd bright islahiye

for part in "$@"; do
  case $part in
    xbd)
      python prep_official.py --root datasets/xBD --out data
      python baselines/krgat/prep_graph.py ;;  # building centroids in metres, for KR-GAT and Table A.1
    xfbd)
      python prep_xfbd.py --xfbd datasets/xFBD --split tier1 --out data_xfbd_tier1
      python prep_xfbd.py --xfbd datasets/xFBD --split test --out data_xfbd_test ;;
    bright)
      python prep_bright.py --root datasets/BRIGHT --splits external/BRIGHT/bda_benchmark/dataset/splitname/standard_ML \
        --out data_bright ;;
    islahiye)
      python prep_turkey.py --out data_turkey
      python register_turkey.py --data data_turkey --out data_turkey_reg
      python register_turkey_int.py --data data_turkey --field data_turkey_reg --out data_turkey_regint ;;
    *) echo "unknown dataset $part" >&2; exit 1 ;;
  esac
done
