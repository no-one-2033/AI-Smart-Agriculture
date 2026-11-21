# Bare ground category and German-scene investigation

The mixed-land model now has six learned parent outputs: Agriculture, Water, Urban, Roads, Trees and Bare ground. Bare ground's catalog contains Desert and Exposed soil / sand / rock. The available dense labels support the parent only; neither the map nor the EuroSAT ten-class classifier separately predicts those two subcategories. Other is not an output. Every pixel is assigned by default, with optional confidence rejection.

Selected local experimental checkpoint: `segmentation_20261121_194455_240448.pt`. Inference policy: Native and half-resolution probabilities blended with weights [0.8, 0.2].

## Work actually run

- Two dense CUDA epochs on 8,644 cached training tiles. Selected epoch: 2.
- Two bounded refinement epochs on 1,536 original dense replay tiles plus 600 labeled RESISC45 scenes; selected refinement epoch: 1. Scene labels supervise pooled class presence, not fabricated pixel masks. 120 source validation scenes were excluded from training.
- Refinement guards retained Trees and Bare ground validation IoU and limited source mean-IoU regressions. The second refinement epoch failed the checks and was not selected.
- Native/coarser inference blends were tested on original source validation, a 192-image detail-stress subset, and scene-label validation. This calibration performed no training. The 50:50 blend was rejected. Final calibration selected: True.
- 66 unit/integration checks passed, including bare-ground label conversion, replay isolation, weak-label loss, and load/save compatibility for scale-aware inference. Final CI and backup checks are reported separately.
- Fifteen external challenge captures are protected against exact re-import for training. The old frozen diagnostic reference manifest was not rewritten. Near-duplicate/geographic independence remains unverified.

## Germany: an outlier with a repeatable scale failure

The original five-category model reported 19.66% Water over visible fields. The older OEM eight-class model, which already had Bare land, also reported 16.14% Water. Missing Bare ground therefore does not explain this case by itself.

On the same five-category model, halving input resolution changed Water from 19.66% to 0% and Agriculture from 46.76% to 85.69%. Smoothing fine detail while restoring the original image dimensions and tile layout reduced Water to 3.38%. Brightening alone did not resolve it. Four adjacent views had much smaller Water shares, roughly 1.0–5.2%; they are correlated diagnostics, not four independent accuracy tests. These results indicate sensitivity to texture/detail and scale, not proof of a specific architectural defect or a random runtime glitch.

Final selected model on the unchanged German capture: Agriculture 62.02%, Water 16.06%, Urban 4.64%, Trees 13.80%, Bare ground 1.87%. This is a prediction distribution, not measured reference accuracy. The scene is still a regression challenge; do not dismiss the error as solved unless the distribution and overlay support that conclusion.

## Important remaining limitation

The separate rocky desert capture is visibly bare terrain, but the selected model assigns only 32.17% to Bare ground and 64.60% to Agriculture. The new category is implemented and trained, but this desert/rock appearance is still not recognized reliably. Scene classification performance does not establish pixel segmentation accuracy on it. No positive-only example is substituted to hide this failure.

The earlier forest challenge retains 98.95% Trees assignments in its forest interior. This is predicted coverage, not measured accuracy.

## Source-reference comparison

The 979-tile comparison uses `six-land-groups-v1`, with true source bare-ground references and ignored GID shrub residuals. It cannot be directly compared with historical five-class scores that ignored bare references. Its mean IoU is 0.6374; source-reference Bare ground IoU is 0.3355. These datasets have been used repeatedly in development and are not a new independent acceptance test.

The ten European captures were re-run descriptively. Their original five-category visual estimates remain unchanged; no six-category accuracy figure was invented. Exact predictions, source public bare examples and the German controls are saved alongside this report.

Training sources: OpenEarthMap, GID-15 and the pinned [timm/RESISC45 dataset](https://huggingface.co/datasets/timm/resisc45). Scene labels and source splits are recorded; original geography is not available for independence verification. External captures use Esri World Imagery and remain evaluation-only.

---

# Historical evidence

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
