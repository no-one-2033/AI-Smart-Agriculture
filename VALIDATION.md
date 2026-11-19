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
