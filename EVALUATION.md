# Forest recognition correction

The earlier six-output adaptation ignored or weakly supervised OEM tree-canopy pixels. On the supplied full-resolution forest image, it assigned virtually none of the selected forest interior to Trees. This was a model regression, not a category-name problem.

The new model has exactly Agriculture, Water, Urban, Roads and Trees as learned outputs. It starts from the earlier tree-supervised OEM model, trains canopy directly as Trees, ignores unsupported reference surfaces, and assigns every pixel by default. No rule relabels Water or residual predictions as Trees. Future incremental replay keeps this label policy and 512-pixel detail; automatic promotion checks every category, so average improvement cannot hide a tree collapse.

Checkpoint: `segmentation_20261121_065012_854636.pt`. Actual CUDA training: 3 epochs on the RTX 4050, 8,644 training tiles; selected epoch 3. The first attempt failed while spawning Windows workers because the paging file was exhausted. The successful run used single-process data loading. The failed attempt is not counted as a completed training epoch.

## Actual checks

- 55 local unit/integration tests passed; synthetic inference smoke passed.
- 1,007 validation tiles, plus a 192-image reduced-detail validation diagnostic. Selection used validation only and required OEM Trees IoU retention.
- 979 source-location comparison tiles: mean IoU 0.6903, pixel accuracy 86.35%.
- Reduced-detail views of those same tiles: mean IoU 0.6056. These are correlated views, not additional independent cases.
- Exact uploaded forest image: 97.44% of the forest interior rectangle is now assigned Trees; 1.57% is assigned Water. The rectangle is x=16..289, y=81..435 in the 725x473 image. This is predicted coverage, not reference accuracy. Some small water errors remain.
- All image pixels receive one of the five requested headings at the default threshold. No Other output channel or default uncertainty substitution.
- The user image never enters this training command. Actual re-import was rejected by decoded-image hash protection; no curated training record was added.

| Category | Comparison IoU |
|---|---:|
| Agriculture | 0.7753 |
| Water | 0.5271 |
| Urban | 0.7649 |
| Roads | 0.5551 |
| Trees | 0.8293 |

Scores use the new `five-land-groups-v1` source-reference protocol, including direct OEM canopy references. Historical six-class scores used different labels and cannot be compared directly. These source locations are held out from optimization, but the datasets have been compared repeatedly during development; independent target-domain acceptance remains pending. The previously used forest-retention scene is not a new independent test. Canopy is a Trees cover proxy and does not distinguish forest from orchard use. The ten requested subcategories remain image-level classifier outputs.

The model is selected only for the local experimental dashboard. MLflow records the real run; DVC model and evaluation pointers preserve the candidate and reports. CI status and backup verification are recorded separately after completion.

---

# Historical evidence

# Evaluation before further training

Thirty frozen diagnostic cases were actually evaluated using the selected experimental checkpoint. These cases were previously evaluated during development; they are not a fresh unseen acceptance set. No training was performed for this evaluation.

Checkpoint: `segmentation_20261119_153208_641166.pt`. Protocol: 512-pixel tiles, overlap 64, confidence threshold 0.4. Manifest SHA-256: `15d177efcd3322f9f3c087e59cfadea320cfbf086df06e7aaec8e8b96593dd42`.

| Measure | Observed |
|---|---|
| Mean IoU | 0.709 |
| Pixel accuracy on known reference pixels | 84.1% |
| Confidence coverage on known reference pixels | 99.2% |
| Mean absolute category percentage error | 4.04 percentage points |
| Expected calibration error (15 bins) | 0.038 |

Percentage errors are calculated on each image's labeled reference footprint, include abstained pixels as missing predicted area, and are averaged per image. They do not measure full-image land area where the reference is unknown.

| Category | IoU | Mean absolute percentage error |
|---|---|---|
| Agriculture | 0.739 | 6.18 pp |
| Water | 0.869 | 2.18 pp |
| Urban | 0.754 | 5.23 pp |
| Roads | 0.516 | 4.95 pp |
| Trees | 0.750 | 0.51 pp |
| Other | 0.626 | See JSON |

## Release decision: FAIL

- Reference annotations have not been independently reviewed
- Diagnostic data has already influenced development; a new unseen acceptance set is required
- At least one main category is missing or below its provisional IoU target

Targets are provisional: mean IoU >=0.70, each main class IoU >=0.60, coverage >=80%, overall and each main-category mean area error <=10 percentage points. These are engineering draft criteria, not expert certification.

## Review and next data

The pack has five blind image/reference pages and five separate prediction pages. Source-provided masks still need independent human review. Ground-truth unknown pixels are black, distinct from Other and model Uncertain.

The set contains 24 OpenEarthMap cases (at most two per region) and six GID tiles from only two test scenes. Whole-source split rules were retained. This small, intentionally varied diagnostic sample is not a population performance estimate. Source dataset licensing and label definitions still apply.

The supplied scene is kept as an unlabeled challenge. Its location, sensor, date and ground resolution remain unknown. No accuracy or true land percentages can be assigned to it.

Next collect 20-30 genuinely new target-domain images with source/scale/location records, annotate using LABEL_POLICY.md, and independently review their references before viewing predictions. Reserve whole locations for acceptance. Do not resume training on this locked diagnostic set or on the user challenge. Exact decoded-pixel ingestion protection is implemented; geographic and near-duplicate checks still require source records.

The ten requested subcategories remain image-level classifier labels, not validated pixel segmentation subtypes. Agriculture includes herbaceous vegetation under the requested hierarchy and is not synonymous with cultivated acreage.
