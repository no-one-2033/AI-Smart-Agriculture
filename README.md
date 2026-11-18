# AI Smart Agriculture

Two models with one small application: ResNet18 classifies EuroSAT tiles; a ResNet18 U-Net segments mixed satellite scenes into colored land-cover regions and reports pixel percentages. Eight maintained project files, plus Git/DVC metadata. Data, checkpoints, charts and experiment logs are generated locally.

## Run on this PC

Open PowerShell in the project directory:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
.venv\Scripts\python.exe -m unittest -v test_project
.venv\Scripts\python.exe train.py --task smoke
```

The dashboard supports overlapping tiles, confidence filtering, an uncertainty category, colored masks/overlays, CSV export, model selection and prediction timing logs. It identifies small-sample demonstration checkpoints when selected. Replacing an upload invalidates its previous prediction by content hash.

## Fresh installation

Use a clean Python 3.13 installation and an isolated environment. Avoid installing into the existing Anaconda base environment, which has conflicting OpenMP libraries.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The PyTorch wheel includes the CUDA runtime needed for these models; a separate full CUDA development toolkit is unnecessary. A compatible NVIDIA driver is required. See the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/).

## Baseline training

```powershell
.venv\Scripts\python.exe train.py --task classification --class-epochs 20 --trials 6
.venv\Scripts\python.exe train.py --task segmentation --seg-epochs 24 --seg-batch 4
```

`--quick` runs a small real-data demonstration. It preserves the full original validation/test partitions so later updates use the same evaluation anchors. Quick results cannot substantiate final model quality. All training uses pretrained ImageNet ResNet18 weights, fixed seed 42, saved metrics and checkpoints. Classification also includes 23 engineered features, feature selection, a frozen-feature cross-validation baseline and hyperparameter trials.

Datasets are [EuroSAT RGB](https://huggingface.co/datasets/timm/eurosat-rgb) and [SatelliteSegmentation](https://huggingface.co/datasets/nikolkoo/SatelliteSegmentation). They are downloaded and cached, not streamed with zero local storage. Complete original parquet files placed in `data/downloads/cls_train.parquet`, `cls_validation.parquet`, `cls_test.parquet` and `seg_train.parquet` can be used offline. Do not substitute incomplete downloads. Dataset fingerprints are stored in checkpoints and checked before incremental updates.

## New data and updates

Classification folders must contain named class folders matching the trained classifier, such as `incoming/Forest/a.png`. Segmentation folders must contain `images/a.png` and `masks/a.png`, with aligned, single-channel integer masks. Raw ESA WorldCover codes are accepted; indexed labels require explicit `--mask-encoding indexed` and confirmation of their meaning. Pixel values alone cannot establish a label taxonomy.

```powershell
.venv\Scripts\python.exe pipeline.py ingest --task classification --source local --path incoming
.venv\Scripts\python.exe pipeline.py ingest --task segmentation --source local --path incoming.zip
.venv\Scripts\python.exe pipeline.py ingest --task classification --source huggingface --repo owner/dataset --limit 200
.venv\Scripts\python.exe pipeline.py ingest --task classification --source kaggle --slug owner/dataset
.venv\Scripts\python.exe pipeline.py update --task classification --epochs 10 --batch 16 --replay 160
.venv\Scripts\python.exe pipeline.py update --task segmentation --epochs 10 --batch 2 --replay 80
.venv\Scripts\python.exe pipeline.py status
```

Limited Hugging Face imports use streaming. Kaggle imports cache their download and may require credentials or accepting dataset terms. Validation rejects invalid image sizes, corrupt files, RGB masks, mismatched dimensions, contradictory labels/masks and empty inputs. Exact normalized-image hashes detect duplicates. Curated records receive immutable image-level train/validation/test assignments.

Updates load the active checkpoint, fine-tune with fresh training examples plus old-data replay, and compare old/new models against the same baseline validation set. Curated validation is also compared when present. Test images never enter update optimization. Candidates remain undeployed by default, including when validation does not improve. Each saved candidate contains the curated IDs used for training, parent version and metrics. A candidate always contains weights from an actual update epoch, rather than silently reverting to unchanged parent weights while marking new examples as learned.

Review `results/*_update_*.json` before promotion. Promotion and rollback use the same command:

```powershell
.venv\Scripts\python.exe pipeline.py promote --task segmentation --version CHECKPOINT_FILENAME.pt
```

`--auto-promote` explicitly enables finite-metric regression gates; manual review remains the default. Keep old checkpoint files. Replay mitigates forgetting but cannot guarantee its prevention. A changed label vocabulary or dataset fingerprint requires a new baseline.

## Tracking and storage

Git/GitHub versions code; the local `models/registry.json` records deployment selection and rollback history. MLflow uses SQLite `mlflow.db`, with real metric and artifact logging. It is experiment tracking, separate from the deployment registry.

```powershell
.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db
.venv\Scripts\python.exe -m dvc add data/downloads models
.venv\Scripts\python.exe -m dvc push data/downloads.dvc models.dvc
```

This PC's DVC remote is a local sibling folder, `DVC-artifacts`. Its absolute path is stored only in `.dvc/config.local`. It is a local backup, not off-device storage. Other machines must configure an accessible remote before `dvc pull`. Code, DVC pointers and documentation go to GitHub; credentials, datasets, model weights and MLflow databases do not.

## Evidence and limitations

See `VALIDATION.md` for the actual commands, results and remaining gaps from this setup. Never infer test success or trained-model quality from feature descriptions alone.

The segmentation dataset contains 790 Norway tiles with raw ESA codes and severe class imbalance. All 790 image/mask dimensions were checked; no mismatches were found. There are only 49 snow/ice pixels and 1,626 shrubland pixels across the entire source. Rare-class performance and transfer to Egyptian land require more representative labeled data.

Baseline partitions are deterministic image-level splits, not geographic holdouts. Do not reimport the baseline through another source as new training data; cross-source scene duplicates and neighboring geographic tiles can leak across evaluation boundaries. Exact-image deduplication does not establish geographic independence. Source revisions/fingerprints can also change and must be reviewed.

Land-cover segmentation does not predict soil quality or cultivation suitability. Percentages represent image-pixel shares. Hectare estimates assume a uniform, correct ground resolution; sensor, season, scale and region shifts need external validation. No claim of geographic generalization, production readiness, or completed milestone acceptance is made.
