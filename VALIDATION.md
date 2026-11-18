# Validation performed on 18 November 2026

Machine: Windows, NVIDIA GeForce RTX 4050 Laptop GPU, 6 GiB VRAM. Original default Anaconda PyTorch was CPU-only and failed with a duplicate OpenMP runtime. A clean project environment is being configured separately; the base installation is unchanged.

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

## Remaining work during setup

CUDA environment validation, real segmentation training, a larger classifier run, live source adapter downloads and final checkpoint storage are in progress. No pass or model-quality claim is made for them here.

## Practical limits

The segmentation source is Norway, dominated by trees, with only 49 snow/ice pixels and 1,626 shrubland pixels in the entire source. Image-level splits do not guarantee independence between neighboring scenes. No Egypt-specific geographic holdout, rare-class generalization, soil suitability, production deployment, off-device DVC remote or CI deployment has been established. Live adapter tests use isolated directories so reimported EuroSAT examples cannot contaminate the actual model-update dataset.
