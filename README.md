# Smart Agriculture — unified rebuild + incremental MLOps

Six project files: `train.py`, `pipeline.py`, `app.py`, `requirements.txt`, `.gitignore`, and this README. Generated datasets, model weights, metrics and MLflow runs appear after running the code.

## 1. Setup (Windows / VS Code)

Use Python 3.11 or 3.12 for best package compatibility. GPU is recommended for training.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

If CUDA prints `False` on the RTX 4050, install the CUDA-compatible PyTorch build from https://pytorch.org/get-started/locally/ into **that same environment**, then verify CUDA again. `torch` and `torchvision` wheels initially chosen by `pip` may be CPU-only.

```powershell
.venv\Scripts\python.exe train.py --task smoke
.venv\Scripts\python.exe train.py --task all --class-epochs 20 --seg-epochs 24 --trials 6
.venv\Scripts\python.exe -m streamlit run app.py
```

The first full training run downloads EuroSAT RGB (`timm/eurosat-rgb`), the labeled segmentation dataset (`nikolkoo/SatelliteSegmentation`), and pretrained ResNet18 weights into `data/`. These downloads have **not** been tested live in the development environment. Verify the mask labels against sample images before trusting segmentation results. Files are cached on disk: this is not a zero-download training solution.

## 2. Add new labeled data from different sources

Source support: local folders, ZIP archives, Hugging Face datasets, and Kaggle datasets. **New labels must match the existing model's class names**. Unlabeled Sentinel-2 images are for inference; do not treat them as labeled training examples.

**Classification layout:**

```text
incoming_cls/
    AnnualCrop/001.png
    AnnualCrop/002.png
    Forest/003.png
    ... other original EuroSAT class names ...
```

**Segmentation layout:**

```text
incoming_seg/
    images/001.png
    images/002.png
    masks/001.png
    masks/002.png
```

Segmentation masks must be **single-channel integer class-code images**. By default use ESA WorldCover codes (10=trees, 40=cropland, 50=built-up, 80=water etc.). Use `--mask-encoding indexed` *only when the source documentation confirms* 0–11 WorldCover class-index order. RGB color masks are rejected until properly converted. The original baseline segmentation model cannot predict classes absent from its initial class-code vocabulary.

```powershell
.venv\Scripts\python.exe pipeline.py ingest --task classification --source local --path incoming_cls
.venv\Scripts\python.exe pipeline.py ingest --task segmentation --source local --path incoming_seg
.venv\Scripts\python.exe pipeline.py ingest --task classification --source local --path additional_labels.zip
.venv\Scripts\python.exe pipeline.py ingest --task classification --source huggingface --repo YOUR_USERNAME/YOUR_DATASET --split train
.venv\Scripts\python.exe pipeline.py ingest --task segmentation --source huggingface --repo YOUR_USERNAME/YOUR_DATASET --image-col image --mask-col mask --split train
.venv\Scripts\python.exe pipeline.py ingest --task classification --source kaggle --slug owner/dataset-name
.venv\Scripts\python.exe pipeline.py status
```

For Kaggle, install/configure your Kaggle credentials if the dataset requires access. The Kaggle archive must have the labeled-folder layout above. `--limit 200` can be added to ingestion commands during testing. Kaggle/HF downloads are cached; duplicate images are detected by SHA256 after PNG normalization. Ingestion rejects corrupted images, mismatched mask dimensions, and unsupported labels and creates `data/curated/manifest.jsonl`.

**Important:** New images of the same geographic scene should all belong to the same dataset partition. This pipeline provides exact-image deduplication and deterministic image-level splits, **not** guaranteed geographic de-duplication. For a publishable evaluation, add geographic scene IDs and group-aware validation before bulk ingestion.

Do not reingest the original EuroSAT or original segmentation baseline datasets as “new” training data: those already have fixed held-out validation/test splits.

## 3. Incremental updates without starting from scratch

You must train the two original models at least once. Thereafter the update command loads the **active production checkpoint**, trains on *new* labeled examples plus a small replay sample of previous training data, and evaluates **both versions on the same original validation split**. Original test images remain untouched. Checkpoints include the list of curated examples already used for updates.

```powershell
.venv\Scripts\python.exe pipeline.py update --task classification --epochs 10 --batch 16 --replay 160
.venv\Scripts\python.exe pipeline.py update --task segmentation --epochs 10 --batch 4 --replay 80
```

The candidate is registered with metrics but **is not automatically deployed**. Review the JSON report in `results/` (compare validation scores, especially rare classes). If it's acceptable, deploy it:

```powershell
.venv\Scripts\python.exe pipeline.py status
.venv\Scripts\python.exe pipeline.py promote --task segmentation --version segmentation_YYYYMMDD_HHMMSS.pt
```

To roll back, run `promote` again with a previous checkpoint filename from `models/registry.json`. The app sorts the production version first, while retaining access to older versions. `--auto-promote` is available for gated promotion after evaluation, but manual review is preferable. Keep older checkpoints to preserve rollback.

**Incremental training means checkpoint fine-tuning, not mathematical online-learning guarantees.** Replay reduces forgetting but is not a guarantee. Source drift, label changes, or a new segmentation taxonomy may require full retraining.

## 4. MLOps / versioning

- **GitHub (Git):** version `train.py`, `pipeline.py`, `app.py`, dependencies and documentation.
- **MLflow:** experiments, hyperparameters, validation metrics, version lineage and candidate update runs; a local `mlruns/` folder is created. View with:

```powershell
.venv\Scripts\python.exe -m mlflow ui --backend-store-uri ./mlruns
```

- **Local deployment registry:** `models/registry.json` stores timestamped checkpoint versions and production selection; `pipeline.py promote` handles rollback.
- **DVC:** optional external artifact storage and reproducible dataset snapshots. After initializing Git in your actual repository, install DVC and use:

```powershell
.venv\Scripts\python.exe -m pip install dvc
.venv\Scripts\python.exe -m dvc init
.venv\Scripts\python.exe -m dvc add data/curated
.venv\Scripts\python.exe -m dvc add models
```

Configure a real DVC remote (local shared drive, S3, Azure, GDrive plugin, etc.) and run `dvc push`, then commit the resulting `.dvc` metadata to GitHub. DVC cannot share the large datasets or model weights until an accessible remote is configured. If the repo already uses DVC, don't reinitialize it.

The Streamlit dashboard offers uploaded-image classification, segmentation with distinct colors, pixel percentages, overlay/mask/CSV export, and local inference timing logs.

## 5. Milestone coverage and limits

- **M1:** baseline dataset loading, image preprocessing and EDA.
- **M2:** engineered feature analysis and frozen ResNet18-feature cross-validation.
- **M3:** pretrained ResNet18 classification and ResNet18 U-Net segmentation, hyperparameter trials, label smoothing, early stopping, validation and test metrics.
- **M4:** local web application, mixed-land predictions, versioning, monitoring and incremental update workflow.

**Not yet demonstrated:** complete live training on the external datasets, per-location geographic holdouts, geo-referenced Egypt map visualization, an end-to-end DVC remote, or automated CI deployment. The saved checkpoints and metrics need to be generated on your actual machine before claiming model quality.

**Land-cover segmentation is not soil/farming-suitability prediction.** Pixel percentages approximate area only when the uploaded image has uniform ground sampling resolution. Predictions on unseen sensors, different seasons and significantly different image scales require external validation.

## 6. Continue in ChatGPT Work

Open **ChatGPT Work mode** in the desktop app, provide this ZIP and the exact local project folder or GitHub repository URL, and ask Work to: inspect the existing repository, extract/merge these six files, install dependencies on the available computer, run `train.py --task smoke`, run the ingestion and training pipeline with CUDA, inspect actual segmentation masks and outputs, configure MLflow/DVC storage, commit code-only files, and push changes to the correct GitHub branch. Explicitly request approval before overwriting or replacing existing project files, model weights or repository history.
