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
