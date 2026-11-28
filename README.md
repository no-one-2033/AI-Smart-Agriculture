# AI Smart Agriculture

Two models with one small application: ResNet18 classifies EuroSAT tiles; a ResNet18 U-Net segments mixed satellite scenes into colored land-cover regions and reports pixel percentages. Eleven maintained project files, plus Git/DVC metadata. Data, checkpoints, charts and experiment logs are generated locally.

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

## Broader segmentation training and category hierarchy

`improve.py` adds the available 3,500 labeled OpenEarthMap RGB images: roads, agriculture, trees, water, buildings, developed space, rangeland and bare land. The source is pinned to its dataset revision. Source masks use documented IDs 0â€“8, not ESA WorldCover IDs. Application codes 110 (roads) and 120 (developed space) are explicit extensions, not ESA codes.

```powershell
.venv\Scripts\python.exe improve.py prepare
.venv\Scripts\python.exe improve.py train --epochs 30 --batch 8 --workers 4
# After an interruption, retain optimizer, scheduler, scaler and saved best weights:
.venv\Scripts\python.exe improve.py train --epochs 30 --batch 8 --workers 4 --resume
.venv\Scripts\python.exe -m unittest -v test_project test_improvement
```

Preparation handles source shards in a bounded download queue, caches aligned 512-pixel RGB JPEGs and nearest-neighbor masks, and removes each processed intermediate parquet shard. It retains a revision-pinned manifest and pixel counts. Training uses paired random crops to 256 pixels, flips, color jitter, class-balanced cross-entropy plus Dice loss, mixed precision, early stopping, background image loaders and atomic resume checkpoints. Validation uses the full cached 512-pixel images. Resumption preserves training state, though background-worker augmentation is not guaranteed to reproduce an uninterrupted run bit for bit.

The 97 named locations are grouped into 67 training, 15 tuning and 15 held-out locations, containing 2,508, 392 and 600 images respectively. This deliberately replaces the source's image-level split. Named-location separation is not a guarantee against all cross-source overlap or a demonstration of Egypt-specific accuracy. The new model has a different label vocabulary; it needs its own baseline rather than silently loading the older ten-class segmentation head. New candidates are kept separate from the active local model until evaluated.

The classifier follows the requested hierarchy:

| Main category | Subcategories |
|---|---|
| Agriculture | AnnualCrop, PermanentCrop, Pasture, HerbaceousVegetation |
| Water | River, SeaLake |
| Urban | Residential, Industrial |
| Roads | Highway |
| Trees | Forest |

Main classifier scores sum their subcategory probabilities; its displayed subcategory belongs to the selected main category. Segmentation groups its own supported labels into the same five broad headings, retaining **Other** and **Uncertain**. It cannot manufacture pixel labels for annual versus permanent crops, river versus lake, residential versus industrial, or highway versus other roads. Tree canopy can include orchards; it is not automatically equivalent to the classifier's Forest label. Rangeland is not automatically cultivated agricultural land. These distinctions require appropriate labeled examples.

Small uploaded images now resize with preserved aspect ratio before inference and return masks/confidence to their original dimensions. Previously, a 235Ã—151 image was padded with many repeated edge pixels. This fix changes context but does not establish accuracy on unfamiliar imagery.

To import independently collected masks encoded in the documented OpenEarthMap 0â€“8 order, use `--mask-encoding oem`. Do not import the baseline itself as new data. Incremental updates dispatch to the matching revision and taxonomy for the newer model; the older Norway model retains its original evaluation path.

## Focused land-use adaptation

`landuse.py` addresses a different problem from physical tree cover: gardens/orchards may be agricultural land even when covered by tree canopy. It uses the explicit 15-class labels from [GID-15](https://x-ytong.github.io/project/GID.html), through the revision-pinned `snchen1230/GID-15` mirror. The selected sample contains 16 full training scenes and four separate validation-source scenes, distributed over source writer partitions. It is a bounded sample, not the full GID corpus. Two full scenes are assigned to tuning and two to held-out testing before extracting tiles; adjacent tiles from a scene never cross these folds.

```powershell
.venv\Scripts\python.exe landuse.py prepare --train-per-worker 2
.venv\Scripts\python.exe landuse.py train --epochs 8 --batch 8 --patience 3
.venv\Scripts\python.exe landuse.py train --epochs 8 --batch 8 --patience 3 --resume
```

Preparation yielded 3,877 native-resolution labeled tiles: 3,093 training, 405 tuning and 379 held-out. Combined with compatible OpenEarthMap labels, the adaptation uses 5,601 / 797 / 979 samples. It reuses the trained encoder, decoder and compatible output filters from the broader model, rather than restarting the network from random weights. Ambiguous OpenEarthMap tree/rangeland pixels are ignored in this pass, rather than wrongly teaching that every orchard is forest. Class-balanced cross-entropy plus Dice loss, multi-scale paired crops, flips and rotations are used. The short pass is capped at eight epochs, with early stopping and atomic resume state.

The land-use model predicts the five requested main headings plus Other. Its Agriculture group includes crop fields, garden plots and herbaceous cover as specified by the requested hierarchy; **this is not all cultivated or arable acreage**. The exact ten subcategories remain a separate tile-classification task. GID garden plots, irrigation types, meadow types and traffic land do not provide exact labels for every requested distinction such as grazing pasture or highways.

GID data stores NumPy arrays in LitData chunks. The chunk's declared payload size excludes its header: the downloader uses the actual HTTP file size and validates dimensions and class codes before accepting any tiles. Original source references and scene folds remain in the manifest. The optional `landuse.py fine-masks` command can preserve original fine annotation masks without downloading the RGB arrays again; it is not needed for the main-category adaptation. Independent GID-15 masks can be converted with `--mask-encoding gid15`; do not reimport the baseline itself as new training data.

Incremental updates load the matching source revisions, fixed scene list and label taxonomy. Their original validation anchors retain the same 512-pixel evaluation resolution as the new baselines; the legacy model retains its original resolution.

## Legacy baseline training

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

The initial baseline segmentation dataset contained 790 Norway tiles with raw ESA codes and severe class imbalance. All 790 image/mask dimensions were checked; no mismatches were found. There are only 49 snow/ice pixels and 1,626 shrubland pixels across the entire source. Rare-class performance and transfer to Egyptian land require more representative labeled data.

Baseline partitions are deterministic image-level splits, not geographic holdouts. Do not reimport the baseline through another source as new training data; cross-source scene duplicates and neighboring geographic tiles can leak across evaluation boundaries. Exact-image deduplication does not establish geographic independence. Source revisions/fingerprints can also change and must be reviewed.

Land-cover segmentation does not predict soil quality or cultivation suitability. Percentages represent image-pixel shares. Hectare estimates assume a uniform, correct ground resolution; sensor, season, scale and region shifts need external validation. No claim of geographic generalization, production readiness, or completed milestone acceptance is made.

## Native-resolution refinement

### Bare ground parent category

`python landuse.py scale-calibrate --parent SCENE_REFINED_CHECKPOINT.pt --batch 8 --coarse-weight 0.2` compares native inference with a native/coarser probability blend. This is forward-only validation, not training. The fixed candidate uses scales 1.0 and 0.5, a 192-image validation detail-stress subset, original source validation and scene-label validation. It is saved only if the selection score improves and retention limits pass; otherwise native inference remains selected. Scale/weight metadata is preserved in checkpoints and incremental updates; the underlying trainable weights remain loadable without wrapper prefixes. The German challenge and desert capture are diagnostics, not selection references. Changing scale may fix one scene while harming others, so do not enable a blend from a single example.

`python landuse.py bare-scenes-prepare` caches a pinned RESISC45 subset with 600 training and 120 validation scene labels (desert, rectangular farmland, forest and lake). `python landuse.py bare-scenes --parent SIX_CATEGORY_CHECKPOINT.pt --epochs 2 --batch 8` performs bounded refinement with 1,536 original dense replay tiles. Scene labels supervise spatially pooled class presence at weight 0.35, never invented pixel masks. Selection combines source validation IoU and scene-level classification, with limits on source mean, Trees and Bare ground regressions. Scene validation is not pixel accuracy; geographic independence of the source's image split is unverified. Continue a completed phase from its registered checkpoint with `--parent`; this short scene phase does not accept the dense-stage `--resume` flag.

Models with scene refinement retain a quarter of the incremental replay budget for these weak scene labels, including desert examples, while keeping validation scenes out of training. Automatic update promotion also checks scene-level validation retention. Bare-ground catalog subtypes remain unpredicted separately; scene training improves the shared parent.

The expanded segmentation vocabulary is Agriculture, Water, Urban, Roads, Trees and **Bare ground**. The Bare ground catalog lists **Desert** and **Exposed soil / sand / rock**. Source masks support the parent only: neither the mixed map nor the existing EuroSAT classifier separately predicts those two subtypes. No Other category is introduced.

Train with `python landuse.py bare --parent segmentation_20261119_100636_255579.pt --epochs 2 --batch 8`, or repeat an interrupted run with identical settings plus `--resume`. This reuses the existing group-training implementation and pretrained OEM bare-ground weights. OEM bare-ground ID 1 supplies direct class supervision; OEM rangeland and GID shrub residuals remain ignored, never relabeled Bare ground. The replay pipeline preserves that mapping and the 512-pixel context. Validation retains tree recognition and records the versioned `six-land-groups-v1` protocol. Results/resume/history use `bare_groups_*`; the five-group history is preserved. Repeat comparison with `python landuse.py bare-evaluate --parent CHECKPOINT_FILENAME.pt --batch 8`.

Brown harvested/plowed fields should remain Agriculture where field context establishes that use. A dry appearance alone does not establish desert. Explicit source label conflicts and unseen sensor/scale differences remain limitations.

### Five requested headings and direct tree supervision

`python landuse.py five --parent segmentation_20261119_100636_255579.pt --epochs 3 --batch 8` initializes a five-channel head from the original OEM model, preserving its learned tree channel. OpenEarthMap canopy now directly supervises Trees; the earlier six-heading adaptation ignored or weakly supervised it and regressed on a forest image. Bare/rangeland OEM reference pixels and GID residual labels are ignored, never turned into an extra prediction category. Source images and historical references are preserved.

The model outputs exactly Agriculture, Water, Urban, Roads and Trees. Its dashboard defaults to assigning every pixel; confidence rejection is optional. The five-heading source-reference protocol is versioned `five-land-groups-v1`, so its scores cannot be compared directly with old six-class scores. Canopy is a Trees cover proxy and does not establish the Forest subtype or distinguish orchards reliably.

Training uses all cached training tiles, 512-pixel context, mixed-resolution augmentation and fixed normalization statistics. Validation selects by 0.4 OEM + 0.4 GID + 0.2 reduced-detail mean IoU, rejecting epochs with an OEM Trees IoU drop greater than 0.03. The initial transferred model is retained if no epoch improves this rule. `results/five_groups_report.json` records selected epoch, actual training history, separate source scores, native comparison and reduced-detail comparison. The supplied failure image is never read by the training command. Resume with the identical command plus `--resume`; `five_groups_resume.pt` rejects changed protocols.

To repeat the new comparison without training, run `python landuse.py five-evaluate --parent FIVE_CHECKPOINT_FILENAME.pt --batch 8`. The frozen six-heading diagnostic tool deliberately rejects a five-heading checkpoint instead of scoring it against incompatible labels.

Incremental updates of this model preserve 512-pixel detail for fresh data and replay, use the same direct canopy mapping, and require every category's anchor IoU to remain within the requested tolerance for automatic promotion. A better average cannot hide a collapse in Trees. Candidate reports include the before/after category scores; manual selection remains explicit.

### Historical six-heading experiments

Continue the selected six-heading land-use checkpoint with `python landuse.py train --refine --epochs 8 --batch 4 --patience 3`. This keeps 512-pixel imagery and one-pixel mask detail, uses the existing training sources, starts at learning rate 0.00002, preserves the parent checkpoint, and saves a separate resumable candidate. Add `--resume` with the same protocol to recover an interrupted run.

The old validation fold had no forest reference pixels. Refinement therefore reserves one complete forest-containing former training scene for retention validation (initial 20-scene snapshot: 5,391 training / 1,007 validation / 979 comparison tiles; expanded 37-scene snapshot: 8,644 / 1,007 / 979). The parent already saw this retention scene: it is not a new unseen test. The checkpoint records that scene, and future incremental replay keeps it out of training. Protected diagnostic/challenge images are checked before refinement begins. Original image/mask source files and original source partitions are not rewritten.

Early stopping selects by validation mean IoU and retains the parent if no improvement occurs. Candidates remain experimental and are not automatically selected for the dashboard. Compare main-category and road scores before selecting a candidate; the previously used comparison set still cannot establish fresh geographic generalization. Label policy and independent target-domain reference work remain necessary even after more training.

For a staged data expansion, `python landuse.py prepare --train-per-worker 4` adds training-source scenes across all eight writer partitions while retaining the existing validation/comparison scenes. Existing extra prepared training scenes remain available. This is a subset of the mirror's 100-scene training split, not a claim of training on the full source. Preparation downloads a few raw chunks at a time and removes decoded chunks; DVC ignores transient downloads/decoder files.

The pinned `data/gid_landuse/refinement_split.json` keeps the forest retention scene fixed across expansions. Refine a registered candidate without switching the dashboard using `python landuse.py train --refine --parent CHECKPOINT_FILENAME --epochs 8 --batch 4 --patience 3`. Source revisions and parent scenes must remain intact; extra scenes must be training-source scenes. Refinement reports identify whether validation selected a trained epoch or retained the parent.

Native refinement now uses conservative partial supervision for ambiguous OpenEarthMap cover. Canopy pixels allow Agriculture, Urban, Trees or Other; rangeland pixels allow Agriculture or Other. A 0.25-weight set loss penalizes incompatible predictions without inventing a single functional-use reference. Unknown reference pixels remain excluded from evaluation. This changes training only; the reporting classes and the frozen reference masks remain unchanged. Resume checkpoints record this loss protocol and reject an incompatible older refinement state.

## Final dashboard presentation

The dashboard takes visual inspiration from Flowfest: warm cream, rounded display typography, outlined headings, pink/orange accents and curved rainbow motifs. Collapsible analysis settings, category legend, summary cards, overlays, percentage charts and grouped exports retain the analysis workflow. The bundled Caprasimo and Quicksand fonts load locally; their Open Font Licenses are included in `static/`. The model selection and weights are unchanged by this presentation update. Water and bare-ground/agriculture confusion remains a known limitation; no additional training was performed for this UI pass.

The optional `flair.py prepare` helper from the preceding data work has prepared and checksum-verified 1,280 native RGB/source-mask pairs (768 train, 256 validation, 256 test) in separate official FLAIR domains. It downloads selected ZIP members rather than full archives. Those pairs have not been used to train or deploy an updated model. No further dataset expansion is part of this wrap-up.

## Subcategories in results

The mixed-land results table and `main_categories.csv` include `available_subcategories` beside each main category's pixel count and percentage. These are the configured hierarchy, not subtype predictions or subtype area shares. The Single-tile classification tab reports the trained EuroSAT subtype probabilities with their parent categories. Its ten classes do not include Bare ground; the segmentation model does not distinguish Desert from exposed soil/sand/rock.

## Water contrast refinement

The 2026-11-22 RTX 4050 trials did not select an update: two water epochs increased recall but reduced validation precision, and one surface epoch reduced OEM Bare ground IoU from 0.4672 to 0.3882. The existing default model was retained. Actual training reports and held-out challenge diagnostics are versioned under `data/evaluation/water_contrast_report.json`, `surface_contrast_report.json` and `water_surface_delivery.json`; restore them with the existing DVC remote. The three supplied failure examples are protected from exact-image reingestion. These failures remain unresolved; source reweighting alone did not establish an improvement.

For bare/crop confusion, `python landuse.py surface-refine --parent SIX_CATEGORY_CHECKPOINT.pt --epochs 1 --batch 8` adds all OEM bare-positive training tiles with three augmented draws each, preserving water positives, crop negatives, general and weak replay. It requires an OEM bare IoU gain of 0.01, limits both directions of bare/crop confusion, and retains water precision, recall and F1 within 0.01. Each source's supported mean IoU and individual category IoUs must also remain within tolerance. Original source masks remain unchanged; dry cultivated fields are never relabeled bare just because of their color. Reports use the separate `surface_refine_*` prefix.

`python landuse.py water-refine --parent SIX_CATEGORY_CHECKPOINT.pt --epochs 2 --batch 8` selects real water-positive tiles and crop negatives separately from OEM and GID training folds, plus general dense and weak-scene replay. It applies paired rotations with ignored mask corners, stronger RGB augmentation and a 1.6 water loss weight. Validation requires water recall and F1 gains, limits water precision and other-category regressions, and limits cropland false-water growth. Failed candidates retain the parent weights. This command records `water_refine_report.json`, history and a snapshot; it does not auto-deploy and does not support resume. User examples remain held-out diagnostics, never training references.

## Calibration and small-upload robustness

`python landuse.py calibrate --parent CHECKPOINT_FILENAME` recomputes normalization statistics from 384 training images, equally split between GID and OpenEarthMap. It disables random augmentation, excludes the pinned retention scene and evaluation folds, checks protected image hashes, and selects the correction using existing retention validation. It records before/after results and the exact calibration sample IDs. This is a forward-only calibration operation, not additional training. `--calibration-images` accepts another even count. Inspect category results before selecting the resulting experimental checkpoint.

`python landuse.py robust --parent CHECKPOINT_FILENAME --epochs 3 --batch 8` performs a bounded mixed-resolution fine-tune. Half the training inputs are expected to be reduced to 128/192/256/384 pixels and enlarged back to 512; reference masks retain their exact geometry. Batch-normalization statistics remain fixed while convolution and affine parameters learn. A separate 192-image validation stress subset uses 160-pixel RGB detail with unchanged references. Selection weights native validation IoU by 0.7 and stress validation IoU by 0.3. This is a research selection rule, not an independently approved acceptance criterion. Native and degraded views of the same images are correlated and must not be treated as independent test samples.

Historical robustness checkpoints use `landuse_robust_resume.pt`; repeat the same parent/epochs/batch with `--resume` to recover. The saved protocol signature rejects changed source snapshots or settings. These six-channel models remain available for audit; their residual channel is excluded from current public category reports. Use the five-heading model for the requested category set.
