#!/bin/bash
# Score models of tile_models.py with every test of the paper that they take part in, on one GPU.
#   bash scripts/score.sh real changeos_r101 mambabda_small       xBD test and validation set (Tables 4 to 7, Sec. 6.1)
#   bash scripts/score.sh xfbd changeos_r101 crop_rn50_pre_post_tight   xFBD (Tables 4 and 5)
#   bash scripts/score.sh relocation changeos_r101 krgat          relocation test with both compositing schemes (Tables 4, 8 and A.3)
#   bash scripts/score.sh bright bright_unet                      BRIGHT (Table 10)
#   bash scripts/score.sh islahiye changeos_r101                  İslahiye with eight registration shifts (Table 11)
# The experts of the plug-in, crop_rn50_pre_post_tight and crop_rn50_pre_post_pswap_dw5 with their seeds _s1 and _s2, are
# scored like the models. The wrapped models run in the environments of their own repositories.
set -euo pipefail
cd "$(dirname "$0")/.."
test=$1
IMG="--image-dir ${IMAGES:-data}"
# the sites are chosen once, in an environment with OpenCV 4.12 or later
if [ "$test" = relocation ] && [ ! -f results/relocation/moved_pixels.npz ]; then python relocation.py sites $IMG; fi

for m in "${@:2}"; do
  case $test in
    real)
      python harness.py --model "$m" $IMG --out "results/harness/$m"
      python harness.py --model "$m" $IMG --split val --out "results/harness_val/$m" ;;
    xfbd)
      python harness.py --model "$m" --data data_xfbd_test --split xfbd_test --max-dist-pasted 64 --out "results/harness_xfbd/$m" ;;
    relocation)
      for blend in rimkeep hard; do python relocation.py predict --model "$m" $IMG --blend $blend; done
      python relocation.py predict --model "$m" $IMG --targets isolated ;;
    bright)
      BDA_N_CLASSES=3 python harness.py --model "$m" --data data_bright --out "results/harness_bright/$m" ;;
    islahiye)
      python turkey_eval.py --model "$m"
      for d in 1,0 -1,0 0,1 0,-1 2,0 -2,0 0,2 0,-2; do
        python turkey_eval.py --model "$m" --post-shift="$d" --out "results/turkey_regint_shift/${d/,/_}"
      done ;;
    *) echo "unknown test $test" >&2; exit 1 ;;
  esac
done
