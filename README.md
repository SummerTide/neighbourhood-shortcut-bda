# Neighbourhood shortcuts in building damage assessment

Code for the paper *Neighbourhood shortcuts in building damage assessment from very-high-resolution satellite imagery: diagnosis and a building-evidence plug-in* (submitted to Remote Sensing of Environment).

**Authors:** JianChong Guo, YuTing Wan, Kefan Li, AiLong Ma, and YanFei Zhong.

**Preprint:** [arXiv:2610.38162](https://arxiv.org/abs/2610.38162) (2026).

| File | Content |
|---|---|
| `scoring.py` | The plug-in as a class-wise product of experts, Eq. (1) of the paper |
| `strata.py` | Strata of the buildings by their agreement with their neighbours |
| `harness.py` | Scores of any damage model per building on the same footprints |
| `relocation.py` | Relocation test, with the choice of the sites, the compositing and the scoring |
| `train_bda.py`, `bda_data.py` | Training of the tight-crop and the swap-trained expert |
| `train_xfbd.py`, `baselines/changeos_reweight.py` | The two retraining experiments of Table 9, the paired training with xFBD composites, and the marking of the pixels and the loss of the reweighted ChangeOS |
| `turkey_eval.py` | Scores of the models and the experts in the İslahiye scene |
| `tile_models.py`, `tile_models_ext/` | Wrappers of the evaluated models |
| `baselines/` | Training of evaluated models without released weights |
| `analysis/` | Tables of the paper from the stored scores |
| `prep_*.py`, `register_turkey*.py` | Preparation of the datasets |
| `scripts/` | Commands for the preparation of the data, the training and the scoring |
| `tests/` | Checks that need neither data nor a GPU |

## Use the plug-in with another model

The plug-in needs the class scores of the existing model and of the two experts for the same buildings. The damage classes are fused one by one, and flood buildings keep the scores of the existing model.

```python
from scoring import fuse, level

# arrays of shape (buildings, 4) with the scores of no, minor and major damage and destroyed
z = fuse(existing_model, tight_crop_expert, swap_trained_expert, keep=in_flood)
labels = level(z)
```

`harness.py` produces these scores. It accepts every model that is registered in `tile_models_ext/` as a class that maps a pre- and a post-event tile, both uint8 arrays of 1024 x 1024 x 3, to class maps of shape (4, 1024, 1024).

## Setup

Python 3.10 or later with PyTorch 2.7 or later and CUDA. Install the packages and run the checks with

```
pip install -r requirements.txt
python tests/test_core.py
```

The wrapped models use their official code, which is cloned into `external/` under the name of the repository and brings its own requirements.

| Model | Repository | Commit | Weights |
|---|---|---|---|
| ChangeOS R101 | https://github.com/Z-Zheng/ChangeOS | not needed | released by the authors, the TorchScript file `changeos_r101.pt` of release v0.2, stored as `external/checkpoints/changeos_r101_official.pt` |
| ChangeOS Swin-T, ChangeStar (Changen2) | https://github.com/Z-Zheng/pytorch-change-models | `190b07a2eb`, installed as `torchange` 0.0.5 | released by the authors on the Hugging Face hub |
| xView2 first place | https://github.com/DIUx-xView/xView2_first_place | `8c70776cd9` | released by the authors, in `external/xView2_first_place/weights_final/` |
| Strong Baseline, DisasterAdaptiveNet | https://github.com/SebastianHafner/DisasterAdaptiveNet | `fada4e7917` | trained with `train_network.py` of the repository and its configurations `strong_baseline_xview2` and `disasteradaptivenet_xview2`, in `external/DisasterAdaptiveNet/output/networks/` |
| MambaBDA-S | https://github.com/ChenHongruixuan/ChangeMamba | `9ce9cec13f` | trained with `baselines/changemamba/`, in `external/ChangeMamba/saved_models/xBD/` |
| Damage-TriageFormer | https://github.com/YimingXiao98/Damage-TriageFormer | `ec61370037` | trained with `baselines/damage_triageformer/`, needs the DINOv3 repository below and the DINOv3 ViT-L/16 weights for web images in `external/checkpoints/` |
| KR-GAT | reimplemented in `baselines/krgat/` | | trained with `baselines/krgat/` |
| BRIGHT benchmark models | https://github.com/ChenHongruixuan/BRIGHT | `59269142f3` | released by the authors on Zenodo, record 15349462, in `external/BRIGHT_ckpt/` |
| DINOv3 experts | https://github.com/facebookresearch/dinov3 | `54694f7627` | DINOv3 ViT-L/16 trained on satellite images, from Meta, in `external/torch_hub/checkpoints/` |

The ResNet-50 experts start from the torchvision ImageNet weights `resnet50-11ad3fa6.pth` in `external/checkpoints/`.

The models that are trained here use these commands.

```
python baselines/changemamba/prep_xbd_changemamba.py --out <folder>    # then train_mambabda_amp.py as in its docstring
python baselines/damage_triageformer/dtf_xbd.py prepare                # then train, then eval
python baselines/krgat/prep_graph.py                                   # then in this order
python baselines/krgat/make_patches.py
python baselines/krgat/train_encoder.py
python baselines/krgat/krgat.py --stage train
python baselines/krgat/krgat.py --stage test
```

## Data

| Dataset | Source | Folder |
|---|---|---|
| xBD | https://xview2.org | `datasets/xBD/{train,tier3,hold,test}/{images,labels,targets}` |
| xFBD | Melamed et al., arXiv:2212.13876, which gives the download address | `datasets/xFBD/{tier1,test}/{images,labels}` |
| BRIGHT | https://github.com/ChenHongruixuan/BRIGHT, with the instance labels `cvprw26_trainval_instance_labels.zip` of Zenodo record 19216381 | `datasets/BRIGHT/{pre-event,post-event,target_instance_level}` |
| İslahiye, Türkiye, 2023 | Maxar Open Data Program, collection `Kahramanmaras-turkey-earthquake-23`, CC BY-NC 4.0 | `datasets/islahiye/{pre,post}.tif` |

The İslahiye scene consists of two files of `https://maxar-opendata.s3.amazonaws.com/events/Kahramanmaras-turkey-earthquake-23/ard/37/031133012123/`. `2022-12-27/10300100E0287700-visual.tif` is stored as `pre.tif` and `2023-02-07/1040010082698700-visual.tif` as `post.tif`. The buildings are the instances of BRIGHT that lie in this scene.

`bash scripts/prepare.sh` writes the building tables and memory-mapped image files of all datasets, and `bash scripts/prepare.sh xbd` those of xBD only. The two image files of xBD take about 35 GB each. For İslahiye the script also shifts the post-event image onto the pre-event image by whole pixels and prints the offset that remains.

## Reproduce the experiments

The first commands train the experts and test the plug-in on one existing model. They need xBD only.

```
bash scripts/prepare.sh xbd
# both experts with three seeds, scored on the real test images and in the relocation test like the existing model
bash scripts/train.sh experts
bash scripts/score.sh real changeos_r101 crop_rn50_pre_post_{tight,pswap_dw5}{,_s1,_s2}
bash scripts/score.sh relocation changeos_r101 crop_rn50_pre_post_{tight,pswap_dw5}{,_s1,_s2}
# the tables, on the CPU
python analysis/paper_tables.py --out tables
```

Training one pair of experts takes 1.68 hours on an NVIDIA A100 with 40 GB of memory. The table script writes the rows of the tables as they are printed in the paper, for all models that are scored on the real test images or for those named with `--models`. Columns of Tables 4 and 5 whose scores are missing hold dashes, Tables 3, A.4 and A.7 hold xBD only as long as BRIGHT is missing, and a table without its own scores is left out. The last lines name everything that is missing. `--only` restricts the script to a part of the tables.

The code covers all tables of the paper with measured results and the results in the text that are named below. The complete tables need the scores of all nine models and of the following experts.

| Result | Training | Scoring | Code |
|---|---|---|---|
| Table 3 | | needs the building tables of xBD and BRIGHT only | `analysis/xbd.py` |
| Tables 4, 5, A.2 and the xBD part of A.4 | `train.sh experts` | `score.sh real`, `score.sh relocation` and `score.sh xfbd` for models and experts | `analysis/xbd.py`, `analysis/cf_plugin.py` for the relocation columns of Table 4 |
| Tables 6 and A.5 | `train.sh experts controls` | in `train.sh` | `analysis/xbd.py` |
| Table 7 | `train.sh experts dinov3` | in `train.sh`, `score.sh real` for the models | `analysis/xbd.py` |
| Tables 8 and A.3, relocated isolated buildings of App. A.2 | `train.sh experts` | `score.sh real` and `score.sh relocation` for models and experts | `analysis/cf_plugin.py` |
| Table 9, upper part, and the final checkpoint of App. A.4 | `train.sh experts xfbd` | in `train.sh` and `train_xfbd.py` | `analysis/retraining.py` |
| Table 9, lower part, and its intervals in App. A.4 | `train.sh experts`, ChangeOS with the marking and the loss of `baselines/changeos_reweight.py` | in `train.sh`, ChangeOS per building as in `harness.py` | `analysis/retraining.py` |
| Table 10 and the BRIGHT part of A.4 | `train.sh bright` | `score.sh bright` for the models, in `train.sh` for the experts | `analysis/external.py` |
| Table 11 and the registration shifts of App. A.5 | `train.sh experts` | `score.sh islahiye` for models and experts | `analysis/external.py`, `analysis/text_numbers.py` |
| Table A.1 | `train.sh experts` | `score.sh real` for the models, with the building centroids of `baselines/krgat/prep_graph.py` | `analysis/xbd.py` |
| Table A.6 | `train.sh experts sensitivity` | in `train.sh`, `score.sh real` for the models | `analysis/xbd.py` |
| Table A.7 | as Tables 4 and 10 | as Tables 4 and 10 | `analysis/xbd.py`, `analysis/external.py` |
| Relocation with direct pasting, App. A.2 | as Table 8 | as Table 8 | `analysis/cf_plugin.py --blend hard` |
| Matched false-alarm rate of Sec. 6.1 and App. A.3 | `train.sh experts` | `score.sh real` for models and experts | `analysis/text_numbers.py` |

- The relocation test covers the concordant buildings of non-flood events that have a site in both kinds of neighbourhood. These are 22,190 buildings, of which 22,189 count, because one footprint lies completely below others at its original place and receives no score there. In a random sample of 500 isolated damaged buildings the same holds for 382. `rimkeep` is the compositing of the main results, `hard` pastes directly.
- `relocation.py sites` runs once, with OpenCV 4.12 or later, and stores the sites and the pixels of the moved buildings. Models in other environments are then tested on the same composites. For the paper all models read one stored set of composites. It holds a few more pixels at the edge of 1,691 of the 22,190 buildings, one pixel in the median, because part of it was drawn with OpenCV 4.10.
- In the relocation test and on xFBD the xView2 solution runs as `xview2_first_light`, with one network per encoder and without test-time augmentation. Table 8 also needs its scores of `score.sh real`. The full ensemble can also be scored by encoder and averaged with `harness.py --average`.
- KR-GAT and Damage-TriageFormer write their test scores with their own scripts in `baselines/`, so they are not scored with `score.sh real`. Their wrappers serve the relocation test.
- BRIGHT has three classes. `scripts/` sets `BDA_N_CLASSES=3` for its training and scoring.
- The authors of ChangeOS release the model for inference. The network that was trained for the lower part of Table 9 is not part of this repository, and the docstring of `baselines/changeos_reweight.py` lists its settings.

## Citation

If you use the evaluation protocol, building-evidence plug-in, or experimental code in academic work, please cite the manuscript below. Please also cite the original datasets and baseline methods used in your experiments.

```bibtex
@misc{guo2026neighbourhood,
  title         = {Neighbourhood shortcuts in building damage assessment from very-high-resolution satellite imagery: diagnosis and a building-evidence plug-in},
  author        = {Guo, JianChong and Wan, YuTing and Li, Kefan and Ma, AiLong and Zhong, YanFei},
  year          = {2026},
  eprint        = {2610.38162},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.38162}
}
```

## Licence

The code is released under the MIT licence. The datasets and the wrapped models keep their own licences. The İslahiye imagery is © Maxar Technologies, released under CC BY-NC 4.0 through the Maxar Open Data Program, and may be used for non-commercial purposes only.
