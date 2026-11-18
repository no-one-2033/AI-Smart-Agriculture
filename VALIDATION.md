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
