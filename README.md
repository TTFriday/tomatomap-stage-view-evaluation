# TomatoMAP stage-view evaluation

Code, partition manifests and archived numerical results for a support-aware
study of viewpoint transfer and localisation across plant developmental
stages, using the public TomatoMAP four-camera RGB tomato imaging benchmark.

The evaluation protocol is fixed: ground-truth support masks, one unchanged
class set inside each declared comparison domain, categorical developmental
metadata from the released BBCH codes, and camera comparisons matched by
acquisition event. Uncertainty is estimated by resampling whole plants.

## What this repository contains

* `scripts/` — class-support and stage matrices, developmental band naming,
  BBCH coverage audit, drift statistics, export, training, evaluation, paired
  comparison, prediction collection and the matched stage/view analysis; plus
  `support_analysis.py` (macro-average decomposition, scalar-fill
  contamination, localisation index), `holdout_domain_analysis.py` (held-out
  developmental-stage contrasts with paired plant bootstrap) and
  `make_figures.py` (vector figures drawn from the tables). The offline average
  precision routine they share is `tm_boot.py`, and `run_holdout_dumps.sh`
  records the per-camera dump commands for the held-out-stage arms.
* `tables/` — archived result tables (T3, T4, T5, T6, T10, T11, T12, T16, T17,
  T18) as used in the study, and the derived `P1`-`P8` tables that carry the
  decomposition, contamination, localisation, domain-shift and retention
  estimates.
* `work/tm_yolo/` — class list, image index, split membership lists, the
  paired image lists and the archived prediction statistics (`.json` and
  `.npz`) for the same 1,612 image sets at each of the four cameras, plus the
  per-image arrays for both held-out-stage arms (1,620 test images per camera).
* `work/tm_yolo/runs/` — the per-bucket evaluation records that state, for each
  camera and developmental bucket, which classes had ground truth and what the
  library reported as the group scalar mean average. These are the raw
  evidence for the scalar-fill result.
* `figs/` — the six figures as vector PDF, drawn by `make_figures.py`.
* `USAGE.txt` — command-by-command notes, expected outputs and interpretation
  limits. Read it before rerunning anything.
* `release_metadata.json` — authors, funding, upstream DOIs, recorded
  dependency versions, initial-weight fingerprints and the archived inputs
  each script expects.

## What is not included

Source photographs, exported label trees, detector checkpoints and pretrained
weights are not redistributed here. Nothing in this repository grants new
photographic rights; consult the upstream record for image licensing.

## Upstream data

* Data descriptor: <https://doi.org/10.1038/s41597-026-06926-9>
* Deposited archive: <https://doi.org/10.5447/ipk/2025/14> (CC BY 4.0)
* Copy used here: <https://huggingface.co/datasets/Voxel51/tomato-map>, a
  FiftyOne-format re-release of that deposit (CC BY 4.0). This is the copy whose
  `samples.json` carries the plant, acquisition-set, pose and capture-time
  identifiers, and revision `c653708` (30 October 2026) is the state the
  archived tables were built from. Its label files store boxes as top-left
  corners with width and height, while the deposited archive stores normalised
  centres with width and height; the exported labels in this repository use the
  centre form.

Point the package at the re-release either by placing it in `data/TomatoMAP` or
by setting `TOMATOMAP_DATA_ROOT` in your shell, keeping `samples.json` and its
image paths intact. The independent developmental coverage audit needs that
file; every other analysis in the first section below runs from the archived
material in this repository. The upstream input is only read; generated material
goes to `work/tm_yolo`.

## Environment

Python 3.10.9 was the recorded interpreter.

```
python -m venv .venv
python -m pip install -r requirements.txt
```

The recorded GPU build used `torch 2.6.0+cu124` and `torchvision 0.21.0+cu124`;
install those two from <https://download.pytorch.org/whl/cu124> before
`requirements.txt` if you need the same CUDA build. The pins record what was
observed, they are not recommendations for newer releases.

## Analyses that need no images

```
python scripts/tm_class_stage.py
python scripts/tm_band_naming.py
python scripts/tm_drift.py
python scripts/stage_view_analysis.py sensitivity
python scripts/stage_view_analysis.py bootstrap --iters 500 --seed 20261117
```

The first three read archived tables and the image index and write new outputs
under `work/tm_yolo/tables` (the drift schedule goes to `work/tm_yolo/drift_schedule.csv`);
the archived `tables/` directory is never overwritten. Usable class support is
at least 20 boxes by default, and matrices are kept per run and per camera.
`stage_view_analysis.py bootstrap` resamples the same 100 primary test plants
with common draws over the archived library prediction arrays, reports valid
replicate counts, and performs no imputation for absent classes. Set
`TOMATOMAP_DATA_ROOT` or place the extracted release in `data/TomatoMAP` before
running the coverage audit:

```
python scripts/tm_bbch_gap.py
```

This reads `samples.json` directly instead of trusting the exported index, and
no image inference is involved.

## Support-aware analyses: decomposition, scalar fill, held-out domains

These run from the archived material alone — no images, no checkpoints, no
inference. `support_analysis.py` needs NumPy only and `make_figures.py` needs
Matplotlib; `holdout_domain_analysis.py` calls the same library
average-precision routine that produced the archived scores, so that no second
implementation of AP enters the chain, and for that it needs the recorded
ultralytics version importable. They read `tables/` and `work/tm_yolo/` and
write the `P`-tables into `tables/`; set `TOMATOMAP_OUT_TABLES` to write them
somewhere else instead.

```
python scripts/support_analysis.py
python scripts/holdout_domain_analysis.py
python scripts/make_figures.py
```

`support_analysis.py` writes four groups of results. `P1` gives, for every
macro-average contrast used in the study and for both support thresholds, the
exact split of the difference into a shared-class performance term, an entry
term and an exit term; the `residual` column is a numerical check on the
identity rather than an uncertainty. `P2` computes, for each requested class
subset and developmental bucket, what filling the unannotated classes with the
group scalar contributes, and `absent_classes_filled` names the classes that
were filled — including the buckets where the resulting subset score has no
support at all. `P3` is the localisation index `1 - AP50-95/AP50` per class,
camera and bucket. `P4` to `P6` carry the arm populations, the fixed-class
estimates for the domain-shift arms, the cross-architecture check and the
permissive-versus-strict retention gap.

`holdout_domain_analysis.py` recomputes average precision from the stored
per-image arrays using the same routine as every other number in this release
(`tm_boot.ap7`), restricted to the developmental codes each arm actually
observed, and resamples whole plants with 500 paired draws under the recorded
seed. `P7` is the stage-matched contrast against the same codes in the
stage-overlapping design; `P8` and its `_meta.json` are the held-out retentions,
their intervals, the seed and the valid-draw counts. Expect roughly ten minutes.

`scripts/run_holdout_dumps.sh` records how the eight held-out-arm arrays were
produced. Re-running it needs the upstream archive and the trained checkpoints,
and it writes only under `work/tm_yolo/boot/`; the published numbers do not
depend on it.

## Rebuilding labels, splits and runs

```
python scripts/tm_export.py
python scripts/tm_prepare.py
python scripts/tm_train.py --protocol per_plant --model yolo11s --imgsz 800 --epochs 60 --batch 16 --workers 12 --tag b1
python scripts/tm_eval.py --run work/tm_yolo/runs/per_plant/per_plant__yolo11s__img800__e60__b16__b1 --group camera --weights last.pt
python scripts/tm_eval.py --run work/tm_yolo/runs/per_plant/per_plant__yolo11s__img800__e60__b16__b1 --group bbch_bucket --weights last.pt
```

`tm_export.py` rebuilds labels, index and splits and copies images locally;
`tm_prepare.py` only regenerates runtime configuration from the archived split
CSVs and downloads nothing. Put `yolo11s.pt` and `yolo11n.pt` in `work/weights`
before training and compare the SHA256 values recorded in
`release_metadata.json` if you need identical initialisation. Paired evaluation
needs trained runs for every selected arm at full planned epochs. The
construction script for the archived reverse-stage split lives in the
companion repository rather than being duplicated here.

## Reading the comparisons

Camera `cam2_horizontal90` is the only camera whose images enter training and
validation; the other three cameras are evaluation domains. Overlap between
views of the same acquisition set is a descriptive property of the partition,
not evidence that camera siblings reached training. Reported differences are
comparisons between evaluation protocols, not causal decompositions. Fix the
class set and check support before comparing a group average across domains,
and report observed developmental code gaps rather than reading decade-bin
names as a continuous axis: the modified tomato BBCH schedule defines 67 codes,
50 appear in the released table, and codes 30 to 50 are structurally undefined.
Developmental bands are labels for observed stage regions, not equal intervals.

## Related repository

`tomatomap-benchmark-audit` holds the companion study of annotation convention
integrity and sampling-aware evaluation on the same source, including the
repair comparison and the split construction scripts referenced above.

## Rights and citation

Code copyright is retained by Lifen Tu and Qi Peng. No software licence has
been selected for this archive; dataset, dependency and model licences are
separate. Cite the upstream descriptor and dataset when using these results.

## Authors and funding

Lifen Tu (<https://orcid.org/0000-0002-5774-8138>) and Qi Peng
(<https://orcid.org/0000-0002-5693-0480>), School of Physics and Electronic
Information Engineering, Hubei Engineering University, Xiaogan, China.

Supported by the Natural Science Foundation of Hubei Province (2026AFB666) and
the Hubei Provincial Natural Science Foundation Xiaogan Innovation and
Development Joint Fund Key Project (2026AFC0666).
