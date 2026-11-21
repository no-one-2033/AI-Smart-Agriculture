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

# Smart Agriculture improvement report — 19 November 2026

The model is improved, but remains an **experimental prototype**, not a reliable tool for measuring this scene's land percentages. The supplied image has no pixel ground truth, and its location, sensor and resolution are unknown. Water boundaries and some urban predictions remain questionable.

## What caused the original failure

- The original Norway/WorldCover segmentation head had no road class, so it could never produce the requested road map.
- Physical tree canopy and functional land use are different targets. Orchards can be agricultural land while having tree canopy. The EuroSAT subcategories were image labels, not pixel labels for the segmentation model.
- The initial model had only three training epochs and a strongly tree-dominated Norway dataset.
- The supplied 235×151 image was padded to 256×256 by repeating its edges. About 45.9% of that model input was artificial padding. The original 50.29% Trees / 44.91% Uncertain result was reproduced exactly before fixing the preprocessing.
- A further inference mismatch was found: the new models were validated at 512 pixels, while the app defaulted to 256-pixel tiles. The model loader and app now preserve the validated 512-pixel context for these models, invalidate older cached results, and retain 256 for the legacy model. Small images resize with preserved aspect ratio; output masks return to the original dimensions. An unvalidated square-warping diagnostic was not shipped.

## Training actually run locally

RTX 4050 GPU, PyTorch 2.11.0+cu128, mixed precision. Background loading and larger batches substantially increased GPU utilization; checkpoints were reused when changing loader settings.

1. **Broader land-cover baseline:** all 3,500 available labeled OpenEarthMap images were prepared. Named-location grouping gave 2,508 training / 392 tuning / 600 held-out images. Training ran **28 epochs**, stopped after eight epochs without improving the best tuning score, and restored the best checkpoint. Best eight-class tuning mIoU: 0.487951; eight-class held-out mIoU: 0.418941.
2. **Focused land-use adaptation:** a bounded GID-15 sample of 16 full training scenes and four separate validation-source scenes produced 3,877 native-resolution tiles. Two full validation-source scenes went to tuning and two to held-out testing before tiling. The sample is not the full GID corpus. Garden/forest class definitions were checked; an included training scene contains 441,755 pixels annotated as garden plot in the source.
3. **Combined adaptation:** 5,601 training / 797 tuning / 979 held-out samples. Compatible encoder, decoder and output filters were transferred from the broader model. Ambiguous OpenEarthMap canopy/rangeland labels were ignored for the functional land-use distinction. Training ran **seven epochs**, stopped early after three non-improving epochs, and restored epoch four. Best tuning mIoU: 0.529409; held-out mIoU: 0.565933.

This final pass was capped at eight epochs. No further dataset/model search or repeated training pass was launched after it.

## Same-task comparison

All three checkpoints were evaluated against the same 979 held-out samples and the same six headings: Agriculture, Water, Urban, Roads, Trees and Other. Unknown or incompatible reference pixels were excluded. Older grass/rangeland predictions were mapped to the requested herbaceous Agriculture heading rather than being unfairly assigned to Other. Evaluation used the common 512-pixel reference images. These numbers are mean intersection-over-union, **not classification accuracy**.

| Checkpoint | Mean IoU | Agriculture IoU | Roads IoU | Water IoU |
|---|---:|---:|---:|---:|
| Original Norway model | 0.150 | 0.376 | 0.000 | 0.059 |
| Broader cover model | 0.534 | 0.659 | 0.536 | 0.292 |
| Focused land-use model | 0.566 | 0.805 | 0.550 | 0.509 |

The new models have different ontologies from the legacy head; their original registry validation scores cannot be compared directly. Named-location grouping was used for OpenEarthMap and whole-scene grouping for GID tiles. Cross-source geographic overlap has not been ruled out, and only two selected GID scenes contribute to its held-out subset. This is not an Egypt-specific deployment benchmark.

## Category behavior

The image classifier uses the requested hierarchy: Agriculture → AnnualCrop/PermanentCrop/Pasture/HerbaceousVegetation; Water → River/SeaLake; Urban → Residential/Industrial; Roads → Highway; Trees → Forest. Group probabilities sum the appropriate subcategories, and the displayed subcategory belongs to its displayed parent.

The experimental pixel model predicts the five main headings plus Other and Uncertain. Agriculture includes crop/garden land and herbaceous cover under the requested grouping; it does not mean all currently cultivated or arable acreage. The exact ten subcategories are not established pixel-level outputs. Crop management, pasture use and highway status cannot be manufactured by renaming unsupported labels.

## Verification and storage

- **26 regression tests passed**, including both update paths, label conversion, hierarchy accounting, ignored ambiguous supervision, variable class-count loss, small-image context, and deployment-context selection.
- The three-tab Streamlit application check passed. Real checkpoints loaded and inference returned masks at the original image dimensions.
- MLflow recorded the new runs and checkpoint artifacts. Checkpoints and source manifests retain revision/parent information.
- Original models remain available for comparison and rollback. The best land-use candidate is selected locally as **experimental**.
- The broader dataset, GID cache and model checkpoints are versioned through DVC. The backup remains in the original approved local folder; D: folder creation was denied by Windows. It is not an off-device backup.
- Incremental evaluation preserves the new baselines' 512-pixel validation resolution and their fixed source/scene lists.

The refreshed image preview and CSV contain **model estimates only**. No accuracy measurement can be calculated for the supplied photo without a reference annotation. Additional blind training should not be mistaken for evidence that this particular scene is correct.


---

# Earlier validation: 18 November 2026

# Validation performed on 18 November 2026

Machine: Windows, NVIDIA GeForce RTX 4050 Laptop GPU, 6 GiB VRAM. Original default Anaconda PyTorch was CPU-only and failed with a duplicate OpenMP runtime. A clean project environment was configured separately; the base installation is unchanged.

## Completed checks

- `python -m unittest -v test_project`: **13 tests passed**. Covers corrupt/invalid masks, exact deduplication and contradictory annotations, ZIP traversal rejection, local ZIP ingestion, mocked Hugging Face/Kaggle adapters, deterministic replay and splits, checkpoint roundtrip, promotion/rollback, overlapping tiling, uncertainty/percentages, explicit mask encoding, and actual optimizer steps in classification and segmentation update orchestration. The update orchestration tests use tiny neural networks and fixtures, not trained-model quality measurements.
- `python train.py --task smoke`: **passed on CPU**, including full ResNet18 and U-Net forward passes, tiling, overlays, percentages and feature extraction.
- Streamlit `AppTest`: **passed**, no application exceptions and all three tabs present. Browser upload/download interaction has not been exercised through this test.
- Live MLflow SQLite run: metric logged and read back; JSON artifact logged and read back successfully. Infrastructure test run ID: `ea08f99601d0434cad54b6b33c6c0d25`.
- DVC: all four original source parquet files (185,696,154 bytes total) pushed to a local remote, then pulled into a separate repository. Every restored file matched the original SHA-256 hash. This demonstrates local roundtrip storage, not off-device backup.
- Downloaded EuroSAT RGB: 27,000 images, 10 classes. Baseline image-level splits: 18,900 training, 4,050 validation, 4,050 test.
- Downloaded Norway segmentation dataset: 790 paired samples; all dimensions valid. Splits: 553 training, 118 validation, 119 test. Observed raw values: 0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100. Three ground-truth image/overlay samples inspected visually.

## Training actually completed

Classifier `--quick --trials 1 --batch 32`, CPU: 100 training images, one trial epoch and two fine-tuning epochs. Test set was the full held-out 4,050 images. Accuracy **0.38716049**, macro-F1 **0.30371759**, best validation macro-F1 **0.30829020**. This is a small-sample pipeline demonstration and is not suitable for practical decisions.

## Final CUDA validation and full-data training

PyTorch **2.11.0+cu128**, CUDA runtime **12.8**, NVIDIA GeForce RTX 4050 Laptop GPU. The downloaded wheel matched its SHA-256 in the official PyTorch package index. An actual CUDA forward/backward calculation passed. In the clean project `.venv`, all **13 regression tests passed**, the model smoke test passed, `pip check` reported no broken requirements, the three-tab Streamlit application check passed, and the relocated MLflow artifact was read back successfully.

Both models completed **three epochs on their full training partitions** using CUDA, in addition to the classifier's one-epoch tuning pass. This is preliminary training, not a completed hyperparameter or convergence study.

| Held-out measurement | Result |
|---|---:|
| Classification test accuracy (4,050 images) | 0.983951 |
| Classification test macro-F1 | 0.983256 |
| Classification best validation macro-F1 | 0.981720 |
| Segmentation test mean IoU (119 images) | 0.312944 |
| Segmentation test macro-F1 | 0.373708 |
| Segmentation test pixel accuracy | 0.882932 |

The classifier's latest checkpoint was selected locally after its validation score exceeded the initial demonstration model. Actual promotion, rollback to the previous real checkpoint, and reselection of the improved checkpoint all passed. This is local model selection, not publication of a production service.

Live Hugging Face ingestion (`nielsr/eurosat-demo`) imported five images, with zero rejected. Live Kaggle ingestion (`waseemalastal/eurosat-rgb-dataset`) imported five images, with zero rejected. Both ran in isolated validation directories. A separate Kaggle download (`ryanholbrook/eurosat`) contained TFRecords and was correctly rejected as an unsupported layout. Source adapters accept the documented image/mask folder format; arbitrary dataset formats are not automatically converted.

The trained segmentation checkpoint produced masks, color overlays and percentage CSVs on three held-out satellite images. Outputs were visually inspected against ground truth. A 512-by-256 stress-test mosaic of two held-out tiles also passed overlapping tiling with the real trained network; it is not a geographically continuous scene. For the first example, predicted shares were 74.17% water, 23.04% trees, 2.24% grassland, 0.27% built-up and 0.28% uncertain.

Segmentation remains limited: mean IoU is only 0.313, and rare classes have little training support. Useful-looking overlays do not establish reliable cropland or rare-class measurement. More representative labeled scenes and longer, evaluated training are needed.

Model checkpoints, dataset pointers, parent metadata and the local deployment registry are retained. MLflow metrics/artifacts are under the project, and DVC snapshots datasets/models to the local sibling backup folder. No off-device storage has been configured.

## Practical limits

The segmentation source is Norway, dominated by trees, with only 49 snow/ice pixels and 1,626 shrubland pixels in the entire source. Image-level splits do not guarantee independence between neighboring scenes. No Egypt-specific geographic holdout, rare-class generalization, soil suitability, production deployment, off-device DVC remote or CI deployment has been established. Live adapter tests use isolated directories so reimported EuroSAT examples cannot contaminate the actual model-update dataset.

## Additional CUDA training and resolution robustness - 2026-11-20

# Local CUDA training results

The selected local dashboard model is `segmentation_20261120_153230_341005.pt`. It is experimental, and no production acceptance or remote model deployment is claimed.

Seventeen additional segmentation training epochs were actually completed on the RTX 4050: six native-resolution epochs, eight expanded-data epochs and three small-image robustness epochs. Calibration was a separate forward-only operation, not additional training.

## Measured comparison

All native scores below use the same 979 previously used comparison images. Reduced-detail scores use those same images downsampled to 160 pixels and enlarged back to 512, with the original reference geometry unchanged. Higher IoU is better. These correlated, previously used diagnostics are not a fresh acceptance test.

| Model | Native mean IoU | Reduced-detail mean IoU |
|---|---:|---:|
| Before this training | 0.566 | 0.479 |
| Native-resolution specialist | 0.663 | 0.353 |
| Expanded-data run | 0.615 | Not run |
| Expanded run + balanced normalization | 0.640 | Not run |
| Small-image robustness (selected) | 0.614 | 0.570 |

The native specialist remains available for detailed imagery. It was not chosen as the small-upload default because its reduced-detail score fell to 0.353. Larger-data runs were retained as experiments rather than automatically replacing a stronger model.

## Categories on the native comparison set

| Category | Before | Selected small-image model |
|---|---:|---:|
| Agriculture | 0.805 | 0.821 |
| Water | 0.509 | 0.577 |
| Urban | 0.805 | 0.812 |
| Roads | 0.550 | 0.591 |
| Trees | 0.633 | 0.771 |
| Other | 0.093 | 0.112 |

## Data and code changes

- Prepared 17 additional GID training-source scenes, bringing the cache to 37 scenes and 7,130 tiles. This covers 33 of the mirror’s 100 training scenes; one is reserved for forest retention, leaving 32 GID training scenes. It is not the full source corpus.
- Combined 8,644 training tiles with existing OpenEarthMap replay. Kept 1,007 validation tiles and 979 comparison tiles separate. A whole forest-containing scene was reserved because the original validation fold had no labeled Trees pixels. The parent had previously seen that scene, so it is a retention check, not new unseen evidence.
- Preserved native 512-pixel geometry and added mixed-resolution RGB augmentation without resizing reference masks. The robustness model keeps normalization statistics fixed while convolution and affine weights learn.
- Added conservative partial-label supervision for ambiguous canopy/rangeland. It penalizes incompatible classes without turning unknown use into a fabricated forest or crop label.
- Made balanced-source normalization recalibration reproducible through `landuse.py calibrate`; restoring old statistics outright was tested and performed worse.
- Separated Other (tan) from model Uncertain (gray), which previously shared a color. This fixes presentation only and does not change class counts.

Robustness selection used 70% native validation IoU and 30% reduced-detail validation IoU on a fixed 192-image validation subset. Epoch 2 was selected. These are engineering research choices, not independently approved acceptance thresholds.

## Supplied image and release limits

The source, location, sensor and ground resolution of the supplied 235 × 151 image remain unknown. It was protected from training and kept as an unscored challenge. `training-before-after.png` shows actual model outputs, not reference labels. The small-image model reduces the conspicuous vegetation/water confusion in this example, but field/building boundaries and other remaining assignments still require review. No accuracy or true land-area percentage is assigned to that image.

The fixed 30-case diagnostic score for the selected model is 0.758 mean IoU. Its acceptance gate remains **FAIL**:

- Reference annotations have not been independently reviewed
- Diagnostic data has already influenced development; a new unseen acceptance set is required
- At least one main category is missing or below its provisional IoU target

The ten requested subcategories remain image-level classifier outputs; this work does not establish pixel-level subtype accuracy. Agriculture includes herbaceous vegetation under the requested hierarchy and is not synonymous with cultivated acreage.

## Verification and rollback

- 48 unit tests passed locally, including real parameter updates, frozen normalization statistics, reference alignment, partial-label gradients, replay/rollback, abstention accounting and dashboard startup.
- Both main CUDA runs, the robustness run and calibration are recorded in local MLflow with their measured metrics and model artifacts.
- An actual local registry rollback round trip was run: new candidate → previous version → new candidate. Original and intermediate checkpoints were retained.
- The expanded dataset and earlier checkpoints were versioned and pushed to the existing local DVC backup; per-added-scene image/mask samples and backup checksums were verified. Final model and evaluation backups were pushed and checksum-verified: seven model/registry/resume files and five evaluation files were checked against the remote. The dashboard startup/default-selection check passed, and its live health endpoint returned ok. GitHub-run evidence is saved separately.
- This DVC remote is on the same PC. It is not an off-device backup. GitHub receives code, documentation and DVC pointers; model weights and the user photo remain local.

## Reproduce the selected training configuration

Restore the private data and model files through the configured DVC remote, then run from the project:

```powershell
.venv\Scripts\python.exe landuse.py robust --parent segmentation_20261120_083901_035113.pt --epochs 3 --batch 8
.venv\Scripts\python.exe evaluate.py run --checkpoint segmentation_20261120_153230_341005.pt
```

Keep the pinned retention policy and source revisions. Resume uses the same parent/epochs/batch plus `--resume`. A fresh, independently reviewed set of representative target-domain imagery is still needed before declaring the system ready.
