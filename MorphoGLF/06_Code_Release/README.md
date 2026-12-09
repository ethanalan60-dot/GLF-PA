# MorphoGLF

PlantPatch-10 is a ten-species UAV plant patch segmentation dataset covering coastal wetlands, aquatic habitats and terrestrial vegetation. It contains 1,101 manually reviewed tiles from 33 orthomosaics, with target plant masks, valid-area masks and geospatial information.

MorphoGLF estimates a canopy probability and a fine-scale probability from UAV imagery. A foreground pixel near a patch edge contributes to the task's support edge fraction. The pooled fraction across the labelled support masks sets the fine-scale weight for all query tiles of that task. A linear head also uses the ridge estimate fitted to the same support set. The selective-review routines rank eligible regions for cover delineation or recovery of missed patches.

This is the MorphoGLF v1.0.0 research software release. Run the commands below from this directory. The PlantPatch-10 dataset and earlier GLF-PA software are available separately. [Original public project](https://github.com/ethanalan60-dot/GLF-PA/releases)

## Installation and weights

Run the commands below from this directory. The recorded environment uses Windows, Python 3.10.16, CUDA 12.4, PyTorch 2.5.1 and torchvision 0.20.1. GPU inference uses CUDA with bfloat16 support. The central result calculations and the review-order example can run on a CPU. The full environment record is in `environment.json`.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Obtain the DINOv3 ViT-L/16 checkpoint under the original model terms. Put the 1,212,347,640-byte file in `src/GLF-PA_v1.0.1/models/weights/dinov3_vitl16_lvd1689m/model.safetensors`. The loader checks its SHA-256 against the packaged manifest. The model card, configuration and original license are alongside this destination. The smaller AnyUp checkpoint and its original code and license are included. [Pinned DINOv3 weights](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m/resolve/30c1109559f65dea34316b0d4842d35c5771fe11/model.safetensors) · [AnyUp checkpoint](https://github.com/wimmerth/anyup/releases/download/checkpoint_v2/anyup_multi_backbone.pth)

## Predict a real tile

```bash
python src/Enhanced/inference.py --config src/Example/configuration.json --image src/Example/input.png --valid src/Example/valid.png --output prediction.png --probability probability.npy
```

The example is a native 1,024 × 1,024 Solanum rostratum tile, with its fitted head, ridge state and actual valid footprint. The configuration names and verifies the fitted weights. The primary method is `spatial_conditional`. Add `--method simple_conditional` to apply the matched direct fusion with the same encoder views and head. The binary PNG has value 255 for predicted target and zero elsewhere. Retain the supplied valid footprint for analysis. The separate probability array records NaN outside this footprint.

The packaged raw-RGB reference is `src/Example/rgb_prediction.png`. On this release check, one of 1,048,576 valid pixels changed across two raw-RGB runs. Its archived probability was 0.500034 at a threshold of 0.50. The two masks agreed at IoU 0.99999757. The cached and raw-RGB comparisons in `src/Example/verification.json` use the historical experiment as their reference.

## Fit a shared prediction head

```bash
python train_head.py --roster examples/training/roster.json --check
python train_head.py --roster examples/training/roster.json --output milfoil_k4_fit
```

The first command verifies the four source RGBs, masks, valid footprints and their hashes. It reproduces a pooled edge fraction of 0.07791872. The second runs the archived training engine. This example includes the original support order, seed 731 and complete 800-update recipe of the Fig. 2 milfoil task. The source binary masks can encode positive pixels with 1 or 255. A separate binary footprint specifies known valid pixels. Training uses a temporary 0/1 copy, exactly as in the original domestic fits. The conditional ridge fit uses the same labelled supports. The output configuration and weights can be passed directly to the inference command. Each run needs a fresh output directory.

The inference example is a fitted Solanum model. The training roster belongs to the separate milfoil example. Domestic support draws, the head configurations and the calibrated review schedules are in `protocols/`. External evaluation inputs and the frozen EWIS1 transfer specification accompany the numerical results under `../03_Supplementary/Data/S07/`.

## Select areas for review

```bash
python review.py --scores examples/review/scores.csv --policy LC1 --species 狐尾藻 --output entropy_order.csv
python review.py --scores examples/review/scores.csv --prior examples/review/calibrated_order.csv --policy LC2 --species 狐尾藻 --output omission_order.csv
python review.py --scores examples/review/scores.csv --prior examples/review/calibrated_order.csv --policy LC3 --species 狐尾藻 --output reserved_entropy_order.csv
```

The example comprises 191 eligible cores from 12 milfoil tiles for one fitted head. All three complete orderings reproduce their archived rank files. LC1 uses mean prediction entropy and the study's identifier-based tie rule. LC2 ranks suspected omissions. LC3 ranks by entropy while sharing every fifth position with LC2. The prior file is the original calibrated order for the same set of regions. Its region indices refer to the rows sorted by tile ID, y and x. Fitted calibration records and the exact study priors are in `protocols/review/`.

The archive `protocols/review/` also supplies the actual score tables, fitted error-estimator parameters, calibration folds and original priors for all 35 distinct domestic review heads. The 105 policy-by-head rankings match their complete original orderings. The index records which nominal settings shared a fitted head.

For new imagery, `score_tile.py` accepts aligned RGB and valid pixels, a fitted configuration, the tile identifier, and pixel area in square metres derived from the image geotransform. It writes one row per eligible 256 × 256 native core. Combine rows from the same task and readout before ordering. Supply a calibrated prior on those exact regions for LC2 and LC3. The `signed` and `uncertainty` columns have area units. The probability-entropy and isolated-proposal definitions are those used in the domestic experiment.

```bash
python score_tile.py --config src/Example/configuration.json --image src/Example/input.png --valid src/Example/valid.png --tile UAV_20250824_114_114_r005120_c002048_1024x1024 --pixel-area 0.000010832454344090764 --output tile_scores.csv
```

## Produce a georeferenced map

```bash
python mapping.py --config examples/orthomosaic114/configuration.json --input survey_rgb.tif --output survey_map
```

Provide a projected RGB(A) GeoTIFF with metre coordinates, uint8 RGB, and a valid-data mask or alpha band. The program writes a native single-band GeoTIFF, a 256-pixel cover grid and a JSON area summary. Raster values 0, 1 and 255 denote background, predicted vegetation and no data. Every pixel is assigned to one 768-pixel core, with context from its 1,024-pixel window. Georeferencing is inherited from the source. Areas use the absolute determinant of its affine transform. The command above uses the actual K16 MLP head from Fig. 8. Grid counts and the native pixel recount are in `../02_Figures/Geospatial/`. The original full-map protocol, area tables and ten reference-window comparisons are in `protocols/orthomosaic114/` and `../03_Supplementary/Data/S07/Ortho114/`.

## Reproduce the paper's results and figures

```bash
python verify_results.py
```

Keep the sibling `02_Figures` and `03_Supplementary` directories when running this CPU-only checker. It recalculates the domestic complete-method comparison, strict weight contrasts, example-mask agreement, review endpoints, orthomosaic-window accuracy, and the complete-method maize, sugar-beet and EWIS1 field results from the supplied data.

Historical analysis and field processing code are in `src/Study/` and `archive_replay/`. The standalone commands above work with packaged inputs. Replaying a historical analysis from its intermediate probability caches requires rebuilding or supplying its experiment tree. The original source hashes and hashes of the portable copies are listed in `archive_source_manifest.json`. The latter use `MORPHO_PROJECT_ARCHIVE`, `MORPHO_HISTORICAL_STUDY` and `MORPHO_OTHER_INPUTS` to locate the three original input trees. In historical metadata, machine-specific paths have been shortened to object identifiers.

See [third-party notices](THIRD_PARTY_NOTICES.md) for software, data and pretrained model credits. Dependencies and weights retain their original terms.
