# GE-ViT + FPN for microscopy cell instance segmentation

Adaptation of Xu, Yang, Liu and He, **E(2)-Equivariant Vision Transformer**, UAI 2023.
Paper: https://proceedings.mlr.press/v216/xu23b.html
Official source: https://github.com/ZJUCDSYangKaifan/GEVit
Pinned source revision: `33af80ea22653cbc6b14c73c93763835e51840fb` (MIT).

## Architecture and proposal interpretation

The backbone uses the official lifting local self-attention and three residual
group-attention blocks, channels 24/48/72, 2 heads, local neighborhoods 3x3.
The FPN has pointwise group convolutions and bilinear top-down connections.
Group averaging projects to scalar foreground/interior/boundary logits.
The p4m group has eight discrete rotations/reflections. This is a discretization
of E(2); it does not establish exact arbitrary-angle equivariance. Downsampling
also restricts translation equivariance to the sampling lattice.

The proposal's Jaccard objective is implemented as a differentiable soft
foreground Jaccard loss, with weighted cross entropy added for cell boundaries.
Adam trains one model from scratch. Marker watershed converts class probabilities
to individually labeled cell instances. Validation controls checkpoint selection
and early stopping; test data never controls training.

## Data and evaluation

Official dataset: https://zenodo.org/records/10719375
Archives: Training-labeled.zip and Tuning.zip. Unlabeled data is unused.
The manifest records the actual available labels and image partitions. If official
tuning labels are absent, a seeded 80/10/10 image split is used. This must be
reported as a held-out training-image experiment, not an official challenge score.
Images are independently percentile-normalized and cached at a maximum dimension
of 1024 pixels; evaluation operates at that cached resolution. The manifest records
original sizes and scaling. Patches never cross split boundaries.

Foreground IoU and mean per-image instance F1 at IoU >= 0.5 are recorded.
Instance evaluation excludes objects intersecting the outer two-pixel boundary,
following the challenge scorer's convention. Empty-ground-truth/prediction cases
are handled explicitly. Sparse maximum bipartite matching avoids quadratic
memory use on dense cell images. Tiled inference uses 50% overlap and Hann blending.
Checkpoint selection uses the first 20 internal validation images; final validation
metrics use the entire internal holdout. The official tuning set is held for final
evaluation, and the separate official challenge test set is not evaluated here.

The baseline scores the official repository's released prediction masks for the
101 tuning images, resized to the same cached resolution. It performs no extra
model training or inference. The archive's exact architecture and training budget
are not fully specified; this is a practical reference, not a controlled ablation.

## Colab reproduction

Select a GPU runtime. Upload `cellseg_code.zip` into Colab session storage,
extract it into `/content/cellseg184a`, and clone the pinned official source under
`vendor/GEVit`. The live notebook contains setup and verification cells.

Dependencies: torch, einops, numpy, scipy, scikit-image, tifffile, imagecodecs,
opencv-python-headless, matplotlib. No additional baseline model is required.

```python
from data import prepare
prepare('data', 'prepared')
```

```bash
python -u train.py --minutes 95 --batch-size 8 --crop 128 --steps 150
python -u baseline.py
python -u calibrate.py
python -u download_public_test.py
python -u evaluate_public_test.py
python -u report.py
python -u export_results.py
```

Results include `best.pt`, `last.pt`, config, split manifest, history, training
curves, qualitative predictions, per-image metrics, and aggregate metrics.
The training timer excludes download/preprocessing and final evaluation.
All measured scores should be read from the output JSON, never inferred from
the successful model smoke check.

`calibrate.py` optionally chooses watershed settings from a prespecified 36-case
grid using only the first 20 internal validation images. It never changes model
weights. It preserves default results as `fixed_*` JSON and then evaluates the
selected settings on the final tuning set. The report includes both results.

`download_public_test.py` uses HTTP byte ranges to retrieve only the 50 released
OpenTest images, their labels, and the first-place team's published prediction
masks from `Testing.zip`. It excludes hidden images and the two whole-slide images.
`evaluate_public_test.py` evaluates the fixed checkpoint and validation-selected
postprocessing settings on those images. It compares against the released winning
masks at the same scoring resolution, with no additional model training or
baseline inference. This is a public subset result, not a full challenge test score.

## Predict a new image

```bash
python predict_image.py --checkpoint results/best.pt --image new_image.tif --output prediction_label.tiff
```

The script loads validation-selected postprocessing when available, uses tiled
inference on GPU or CPU, and saves an instance-label TIFF at the original image
dimensions. The printed inference scale records downsampling before prediction.
