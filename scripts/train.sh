#!/bin/bash
# Train the crop classifiers of the paper one after another on one GPU and score them on the test buildings.
#   bash scripts/train.sh experts       the tight-crop and the swap-trained expert, three seeds
#   bash scripts/train.sh controls      the other classifiers of Tables 6 and A.5, three seeds
#   bash scripts/train.sh sensitivity   the other settings of the experts in Table A.6, seed 1
#   bash scripts/train.sh dinov3        the DINOv3 experts of Table 7
#   bash scripts/train.sh bright        the experts for BRIGHT, three seeds
#   bash scripts/train.sh xfbd          the paired runs of Table 9, three seeds
# IMAGES=/dev/shm/xbd reads pre.u8 and post.u8 from a copy of data/ in memory, which needs about 70 GB.
set -euo pipefail
cd "$(dirname "$0")/.."
TIGHT="--context-px 8 --tight-margin 4"
SWAP="--swap-p 0.5 --discordance-weight 5"

run() {  # name, options of train_bda.py
  python train_bda.py --data data --image-dir "${IMAGES:-data}" "${@:2}" --out "results/$1"
  python harness.py --model "crop_$1" --data data --image-dir "${IMAGES:-data}" --out "results/harness/crop_$1"
}
run_bright() {
  BDA_N_CLASSES=3 python train_bda.py --data data_bright --separate-pre "${@:2}" --out "results/$1"
  BDA_N_CLASSES=3 python harness.py --model "crop_$1" --data data_bright --out "results/harness_bright/crop_$1"
}

for part in "$@"; do
  case $part in
    experts) for s in 0 1 2; do
        n=$([ $s = 0 ] || echo _s$s)
        run "rn50_pre_post_tight$n" $TIGHT --seed $s
        run "rn50_pre_post_pswap_dw5$n" $SWAP --seed $s
      done ;;
    controls) for s in 0 1 2; do
        n=$([ $s = 0 ] || echo _s$s)
        run "rn50_pre_post$n" --seed $s
        run "rn50_pre_post_dw5$n" --discordance-weight 5 --seed $s
        run "rn50_pre_post_mask32$n" --tight-margin 4 --seed $s
        run "rn50_pre_post_zoom8$n" --context-px 8 --seed $s
      done ;;
    sensitivity)
      # the crop ends 8 px beyond the longer side of the footprint, which also ends a rim of 16 px there
      for m in 0 2 8 16; do run "rn50_pre_post_tight_m${m}_s1" --context-px 8 --tight-margin $m --seed 1; done
      for p in 25 75 100; do
        run "rn50_pre_post_pswap_dw5_p${p}_s1" --swap-p "$(python -c "print($p / 100)")" --discordance-weight 5 --seed 1
      done
      for w in 1 2 10; do run "rn50_pre_post_pswap_dw${w}_s1" --swap-p 0.5 --discordance-weight $w --seed 1; done ;;
    dinov3)
      VIT="--backbone dinov3_vitl16_sat --batch 64 --lr 2e-5 --head-lr-mult 10 --weight-decay 0.05"
      run dinov3ft_pre_post_tight $VIT $TIGHT
      run dinov3ft_pre_post_pswap_dw5 $VIT $SWAP ;;
    bright) for s in 0 1 2; do
        n=$([ $s = 0 ] || echo _s$s)
        run_bright "brt2_rn50_pre_post_tight$n" $TIGHT --seed $s
        run_bright "brt2_rn50_pre_post_pswap_dw5$n" $SWAP --seed $s
      done ;;
    xfbd) for s in 0 1 2; do for arm in real aug; do
        python train_xfbd.py --arm $arm --seed $s --image-dir "${IMAGES:-data}" --out "results/xfbd_paired/${arm}_s$s"
      done; done ;;
    *) echo "unknown part $part" >&2; exit 1 ;;
  esac
done
