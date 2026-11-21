import argparse
import hashlib
import io
import json
import math
import os
import random
import shutil
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import transforms

import train as t

CURATED = t.DATA / 'curated'
MANIFEST = CURATED / 'manifest.jsonl'
VALID_FORMATS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp'}


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def read_registry():
    p = t.MODELS / 'registry.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}


def write_registry(reg):
    t.MODELS.mkdir(exist_ok=True, parents=True)
    p = t.MODELS / 'registry.json'
    tmp = p.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(reg, indent=2), encoding='utf-8')
    os.replace(tmp, p)


def active(kind):
    reg = read_registry()
    candidates = [x['file'] for x in reg.get(kind, []) if (t.MODELS / x['file']).exists()]
    target = reg.get('production', {}).get(kind)
    if target is not None:
        if target not in candidates:
            raise RuntimeError(f'Production {kind} model is missing: {target}')
        return target
    if not candidates:
        raise RuntimeError(f'No trained {kind} checkpoint. Run python train.py --task {kind} first.')
    return candidates[-1]


def promote(kind, filename):
    reg = read_registry()
    versions = {x['file'] for x in reg.get(kind, [])}
    if filename not in versions or not (t.MODELS / filename).is_file():
        raise ValueError(f'Unknown model version: {filename}')
    previous = reg.get('production', {}).get(kind)
    reg.setdefault('production', {})[kind] = filename
    reg.setdefault('deployments', []).append({'time': utc(), 'task': kind, 'previous': previous, 'version': filename, 'scope': 'local_registry_selection'})
    write_registry(reg)
    print(f'Selected local {kind} model: {filename} (was {previous})')


def manifest_rows():
    if not MANIFEST.exists():
        return []
    rows = []
    for line in MANIFEST.read_text(encoding='utf-8').splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def save_manifest(rows):
    CURATED.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix('.jsonl.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    os.replace(tmp, MANIFEST)


def normalized_image(obj):
    with Image.open(obj) if isinstance(obj, (str, Path)) else __import__('contextlib').nullcontext(obj) as im:
        image = im.convert('RGB')
        if min(image.size) < 32 or max(image.size) > 12000:
            raise ValueError('Image dimensions must be between 32 and 12,000 pixels')
        image.load()
        result = io.BytesIO()
        image.save(result, format='PNG', optimize=True)
        return result.getvalue(), image.size


def normalized_mask(obj, mask_encoding):
    with Image.open(obj) if isinstance(obj, (str, Path)) else __import__('contextlib').nullcontext(obj) as im:
        pixels = np.asarray(im)
        if pixels.ndim != 2:
            raise ValueError('Segmentation masks must be single-channel class-code PNGs, not RGB masks')
        if pixels.dtype.kind not in 'iu':
            raise ValueError('Segmentation masks must have integer class codes')
        codes = {int(x) for x in np.unique(pixels)}
        if mask_encoding == 'gid15':
            if not codes.issubset(set(range(16))):
                raise ValueError('Expected documented GID-15 mask codes 0-15')
            pixels = np.array([0, 50, 50, 50, 110, 40, 40, 40, 40, 10, 130, 40, 40, 80, 80, 80], dtype=np.uint8)[pixels.astype(int)]
        elif mask_encoding == 'oem':
            if not codes.issubset(set(range(9))):
                raise ValueError('Expected documented OpenEarthMap mask codes 0-8')
            pixels = np.array([0, 60, 30, 120, 110, 10, 80, 40, 50], dtype=np.uint8)[pixels.astype(int)]
        elif mask_encoding == 'indexed':
            if not codes.issubset(set(range(12))):
                raise ValueError(f'Expected mask indices 0–11, found {codes}')
            lut = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], dtype=np.uint8)
            pixels = lut[pixels.astype(int)]
        elif not codes.issubset(set(t.ESA)):
            raise ValueError(f'Unknown ESA WorldCover codes: {codes}. Specify --mask-encoding indexed only if known to be correct.')
        result = io.BytesIO()
        if not set(map(int, np.unique(pixels))) - {0}:
            raise ValueError('Mask contains no labeled land-cover pixels')
        Image.fromarray(pixels.astype('uint8')).save(result, format='PNG')
        return result.getvalue(), (pixels.shape[1], pixels.shape[0])


def ingest_items(items, kind, source, mask_encoding='raw', max_items=0):
    rows = manifest_rows()
    protection_path = t.DATA / 'evaluation' / 'protection.json'
    protected = set()
    if protection_path.exists():
        protection = json.loads(protection_path.read_text(encoding='utf-8'))
        fingerprint = protection.pop('fingerprint')
        digest = hashlib.sha256(json.dumps(protection, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if fingerprint != digest:
            raise ValueError('Evaluation protection metadata changed; review it before ingestion')
        manifest = json.loads((protection_path.parent / 'manifest.json').read_text(encoding='utf-8'))
        manifest_fingerprint = manifest.pop('fingerprint')
        if (hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                != manifest_fingerprint or protection['manifest_fingerprint'] != manifest_fingerprint):
            raise ValueError('Evaluation protection does not match the frozen manifest')
        protected = set(protection['pixel_fingerprints'])
    known = {r['id']: r for r in rows}
    new, skipped, errors = 0, 0, []
    if kind == 'classification':
        # A trained model fixes the class vocabulary. New labels must match it exactly.
        try:
            _, meta = t.build_from_checkpoint(t.MODELS / active('classification'))
            allowed = set(meta['class_names'])
        except RuntimeError:
            if read_registry().get('classification'):
                raise
            allowed = None
    else:
        allowed = None
    for ix, item in enumerate(items):
        if max_items and ix >= max_items:
            break
        try:
            image_bytes, dims = normalized_image(item['image'])
            if protected:
                with Image.open(io.BytesIO(image_bytes)) as decoded:
                    if t.pixel_fingerprint(decoded) in protected:
                        raise ValueError('Protected evaluation/challenge image cannot be ingested for training')
            digest = hashlib.sha256(image_bytes).hexdigest()
            unique = f'{kind}:{digest}'
            if unique in known:
                former = known[unique]
                if kind == 'classification' and item['label'] != former['label']:
                    raise ValueError('Image already exists with a contradictory label')
                if kind == 'segmentation':
                    incoming_mask, incoming_size = normalized_mask(item['mask'], mask_encoding)
                    if incoming_size != dims or incoming_mask != (t.ROOT / former['mask']).read_bytes():
                        raise ValueError('Image already exists with a contradictory mask')
                skipped += 1
                continue
            entry = {'id': unique, 'task': kind, 'source': source, 'added_utc': utc(),
                     'width': dims[0], 'height': dims[1], 'split': _split(digest)}
            if kind == 'classification':
                label = str(item['label'])
                if not label or '/' in label or '\\' in label:
                    raise ValueError('Invalid class name')
                if allowed is not None and label not in allowed:
                    raise ValueError(f'Unknown class {label}. Expected {sorted(allowed)}')
                image_dst = CURATED / kind / label / f'{digest}.png'
                entry['label'] = label
            else:
                mask_bytes, mask_size = normalized_mask(item['mask'], mask_encoding)
                if mask_size != dims:
                    raise ValueError(f'Mask/image dimensions differ: {mask_size} vs {dims}')
                image_dst = CURATED / kind / 'images' / f'{digest}.png'
                mask_dst = CURATED / kind / 'masks' / f'{digest}.png'
                entry['mask'] = str(mask_dst.relative_to(t.ROOT)).replace('\\', '/')
            image_dst.parent.mkdir(parents=True, exist_ok=True)
            image_dst.write_bytes(image_bytes)
            if kind == 'segmentation':
                mask_dst.parent.mkdir(parents=True, exist_ok=True)
                mask_dst.write_bytes(mask_bytes)
            entry['image'] = str(image_dst.relative_to(t.ROOT)).replace('\\', '/')
            known[unique] = entry
            rows.append(entry)
            new += 1
        except Exception as exc:
            errors.append({'item': ix, 'error': str(exc)})
    if not new and not skipped and not errors:
        raise ValueError('No labeled samples found; check image/mask folder layout')
    save_manifest(rows)
    t.RESULTS.mkdir(exist_ok=True)
    report = {'source': source, 'task': kind, 'added': new, 'duplicates': skipped, 'rejected': len(errors),
              'examples': errors[:15], 'time': utc()}
    (t.RESULTS / 'last_ingestion.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    if errors and not new:
        raise ValueError('No valid labeled samples were ingested')
    return report


def _split(digest):
    # Deterministic, immutable per image; never resplit previously accepted records.
    x = int(hashlib.sha256(('split42:' + digest).encode()).hexdigest()[:8], 16) % 100
    return 'test' if x < 10 else 'val' if x < 20 else 'train'


def safe_extract(archive, destination):
    with zipfile.ZipFile(archive) as z:
        root = Path(destination).resolve()
        if len(z.infolist()) > 100000:
            raise ValueError('Too many ZIP entries')
        for entry in z.infolist():
            name = Path(entry.filename)
            if entry.is_dir():
                continue
            resolved = (root / name).resolve()
            if name.is_absolute() or name.drive or not resolved.is_relative_to(root) or '..' in name.parts or entry.file_size > 512 * 1024**2:
                raise ValueError(f'Unsafe ZIP file: {entry.filename}')
            if entry.file_size > 0 and entry.compress_size and entry.file_size > 500 * entry.compress_size:
                raise ValueError('ZIP expansion ratio is suspicious')
        if sum(x.file_size for x in z.infolist()) > 5 * 1024**3:
            raise ValueError('ZIP too large for this ingest command')
        z.extractall(destination)


def local_items(folder, kind):
    folder = Path(folder)
    if kind == 'classification':
        image_paths = sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in VALID_FORMATS)
        for p in image_paths:
            if p.parent == folder:
                raise ValueError('Classification images must be under a named class folder')
            yield {'image': p, 'label': p.parent.name}
    else:
        directories = list(folder.rglob('images'))
        for images_dir in directories:
            masks_dir = images_dir.parent / 'masks'
            if not masks_dir.exists():
                continue
            for p in sorted(images_dir.rglob('*')):
                if not p.is_file() or p.suffix.lower() not in VALID_FORMATS:
                    continue
                targets = [masks_dir / f'{p.stem}.png', masks_dir / p.name]
                targets.insert(0, masks_dir / p.relative_to(images_dir).with_suffix('.png'))
                mask = next((m for m in targets if m.exists()), None)
                if mask is None:
                    raise ValueError(f'Missing mask for {p}')
                yield {'image': p, 'mask': mask}


def ingest_local(path, kind, mask_encoding='raw', max_items=0):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_file() and path.suffix.lower() == '.zip':
        with tempfile.TemporaryDirectory(prefix='agri_ingest_') as temp:
            safe_extract(path, temp)
            return ingest_items(local_items(temp, kind), kind, f'local_zip:{path.name}', mask_encoding, max_items)
    return ingest_items(local_items(path, kind), kind, f'local:{path.name}', mask_encoding, max_items)


def ingest_hf(repo, split, kind, image_col, label_col, mask_col, mask_encoding, limit):
    from datasets import load_dataset
    if kind == 'classification' and repo == t.SOURCE_CLS:
        raise ValueError('EuroSAT is already the baseline dataset. Do not reingest it as new training data.')
    if kind == 'segmentation' and repo in (t.SOURCE_SEG, 'EVER-Z/open_earth_map', 'snchen1230/GID-15'):
        raise ValueError('The original segmentation dataset is already used for evaluation. Do not reingest it as new training data.')
    dataset = load_dataset(repo, split=split, cache_dir=str(t.DATA / 'huggingface'), streaming=bool(limit))
    if kind == 'classification':
        label_feature = dataset.features.get(label_col)
        names = getattr(label_feature, 'names', None)
        def items():
            for r in dataset:
                label = r[label_col]
                if names is not None and isinstance(label, (int, np.integer)):
                    label = names[int(label)]
                yield {'image': r[image_col], 'label': str(label)}
    else:
        def items():
            for r in dataset:
                yield {'image': r[image_col], 'mask': r[mask_col]}
    return ingest_items(items(), kind, f'huggingface:{repo}:{split}', mask_encoding, limit)


def ingest_kaggle(slug, kind, mask_encoding, limit):
    import kagglehub
    location = kagglehub.dataset_download(slug)
    return ingest_items(local_items(location, kind), kind, f'kaggle:{slug}', mask_encoding, limit)


class CuratedClassification(Dataset):
    def __init__(self, records, classes, train=True):
        self.records = records
        self.index = {name: i for i, name in enumerate(classes)}
        self.tf = transforms.Compose([
            transforms.Resize((128, 128), interpolation=transforms.InterpolationMode.BILINEAR),
            *([transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()] if train else []),
            transforms.ToTensor(), transforms.Normalize(t.MEAN, t.STD)
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, n):
        row = self.records[n]
        with Image.open(t.ROOT / row['image']) as im:
            return self.tf(im.convert('RGB')), self.index[row['label']]


class CuratedSegmentation(Dataset):
    def __init__(self, records, codes, train=True, size=t.SIZE):
        self.records, self.train = records, train
        self.size = size
        self.lookup = np.full(256, 255, dtype=np.uint8)
        for i, code in enumerate(codes):
            self.lookup[int(code)] = i
        self.tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(t.MEAN, t.STD)])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, n):
        row = self.records[n]
        from PIL import ImageOps
        with Image.open(t.ROOT / row['image']) as im, Image.open(t.ROOT / row['mask']) as mask:
            im = im.convert('RGB').resize((self.size, self.size), Image.Resampling.BILINEAR)
            mask = mask.resize((self.size, self.size), Image.Resampling.NEAREST)
            if self.train and random.random() < 0.5:
                im, mask = ImageOps.mirror(im), ImageOps.mirror(mask)
            y = self.lookup[np.asarray(mask, dtype=np.uint8)]
            return self.tf(im), torch.from_numpy(y.astype('int64').copy())


def choose_replay(ids, count, seed):
    if count <= 0:
        return []
    ids = np.asarray(ids)
    rng = np.random.default_rng(seed)
    return list(map(int, rng.choice(ids, min(count, len(ids)), replace=False)))


def class_scores_preserved(before, after, tolerance):
    return len(before) == len(after) and bool(before) and all(
        a is not None and b is not None and math.isfinite(a) and math.isfinite(b) and b + tolerance >= a
        for a, b in zip(before, after))


def run_mlflow(kind, old_file, new_file, config, old_score, new_score, new_val_score, approved):
    try:
        import mlflow
    except ImportError:
        print('MLflow not installed; install dependencies to enable run tracking')
        return
    mlflow = t.configure_tracking(kind)
    with mlflow.start_run(run_name=f'update_{kind}_{int(time.time())}'):
        mlflow.log_params({k: v for k, v in config.items() if isinstance(v, (str, float, int, bool))})
        mlflow.log_param('base_version', old_file)
        mlflow.log_param('candidate_version', new_file)
        mlflow.log_metrics({'anchor_before': old_score, 'anchor_after': new_score,
                            'new_validation_score': new_val_score if new_val_score is not None else float('nan')})
        mlflow.set_tag('promoted', str(approved))
        mlflow.log_artifact(str(t.MODELS / new_file), artifact_path='model')


def update_model(kind, epochs, lr, batch, replay_count, patience, tolerance, min_new, auto_promote):
    if epochs < 1 or batch < 1 or replay_count < 0 or patience < 1 or min_new < 1 or tolerance < 0:
        raise ValueError('Invalid update configuration')
    t.seed_all()
    device = t.device_name()
    old_file = active(kind)
    reg = read_registry()
    if not reg.get('production', {}).get(kind):
        reg.setdefault('production', {})[kind] = old_file
        write_registry(reg)
    old_model, meta = t.build_from_checkpoint(t.MODELS / old_file, device=device)
    trained = set(meta.get('trained_curated_ids', []))
    records = [r for r in manifest_rows() if r['task'] == kind]
    fresh = [r for r in records if r['split'] == 'train' and r['id'] not in trained]
    historical = [r for r in records if r['split'] == 'train' and r['id'] in trained]
    previous = random.Random(t.SEED).sample(historical, min(replay_count // 2, len(historical)))
    if len(fresh) < min_new:
        raise ValueError(f'Need {min_new} new labeled training examples. Found {len(fresh)}. Ingest new data first.')
    new_val = [r for r in records if r['split'] == 'val']
    weak_replay = weak_validation = None
    if kind == 'classification':
        original, labels, split, classes = t.get_classification_data()
        if meta.get('dataset_fingerprint') and meta['dataset_fingerprint'] != original._fingerprint:
            raise RuntimeError('Baseline dataset changed; evaluate a new baseline before updating')
        if classes != meta['class_names']:
            raise RuntimeError('Original dataset class vocabulary changed')
        replay = t.ClassificationData(original, choose_replay(split['train'], max(0, replay_count - len(previous)), t.SEED), train=True)
        validation = t.ClassificationData(original, split['val'])
        custom_train = CuratedClassification(fresh, classes)
        previous_train = CuratedClassification(previous, classes)
        custom_val = CuratedClassification(new_val, classes, train=False) if new_val else None
        evaluation = lambda model, loader: t.evaluate_classifier(model, loader, device)[0]['macro_f1']
        criterion = nn.CrossEntropyLoss()
        score_key = 'macro_f1'
    else:
        if meta.get('taxonomy') in ('hierarchical-landuse-v1', 'five-land-groups-v1', 'six-land-groups-v1'):
            from landuse import incremental_data
            original, split, mapping, codes, _ = incremental_data(meta)
        elif meta.get('taxonomy') == 'openearthmap-v1':
            from improve import get_incremental_data
            original, split, mapping, codes, _ = get_incremental_data(meta['dataset_revision'])
        else:
            original, split, mapping, codes, _ = t.get_segmentation_data()
        if meta.get('dataset_fingerprint') and meta['dataset_fingerprint'] != original._fingerprint:
            raise RuntimeError('Baseline dataset changed; evaluate a new baseline before updating')
        if list(codes) != list(meta['class_codes']):
            raise RuntimeError('Segmentation class vocabulary changed')
        for row in fresh + previous + new_val:
            with Image.open(t.ROOT / row['mask']) as mask:
                unknown = set(map(int, np.unique(np.asarray(mask)))) - set(codes) - {0}
            if unknown:
                raise ValueError(f'Mask classes absent from baseline vocabulary: {sorted(unknown)}')
        anchor_size = 512 if meta.get('taxonomy') in ('openearthmap-v1', 'hierarchical-landuse-v1', 'five-land-groups-v1', 'six-land-groups-v1') else t.SIZE
        update_size = anchor_size if meta.get('taxonomy') in ('five-land-groups-v1', 'six-land-groups-v1') else t.SIZE
        dense_replay_count = max(0,replay_count-len(previous))
        if meta.get('scene_revision'):
            from landuse import weak_scene_replay, SceneAndPixelLoss
            weak_count=max(1,dense_replay_count//4) if dense_replay_count else 0
            weak_replay,weak_validation=weak_scene_replay(meta,weak_count)
            dense_replay_count-=len(weak_replay)
        replay = t.SegmentationData(original, choose_replay(split['train'], dense_replay_count, t.SEED), mapping, codes, train=True, size=update_size)
        validation = t.SegmentationData(original, split['val'], mapping, codes, train=False, size=anchor_size)
        custom_train = CuratedSegmentation(fresh, codes, size=update_size)
        previous_train = CuratedSegmentation(previous, codes, size=update_size)
        custom_val = CuratedSegmentation(new_val, codes, train=False, size=update_size) if new_val else None
        evaluation = lambda model, loader: t.seg_confusion(model, loader, device, len(codes))['mean_iou']
        criterion = nn.CrossEntropyLoss(ignore_index=255)
        if weak_validation is not None:
            criterion=SceneAndPixelLoss().to(device)
        score_key = 'mean_iou'
    components = [d for d in (custom_train, previous_train, replay, weak_replay) if d is not None and len(d)]
    train_set = ConcatDataset(components) if len(components) > 1 else components[0]
    if not len(train_set):
        raise ValueError('No training images')
    train_loader = t.dl(train_set, batch, True)
    val_loader = t.dl(validation, batch, False)
    five_heading = kind == 'segmentation' and meta.get('taxonomy') in ('five-land-groups-v1', 'six-land-groups-v1')
    anchor_before = t.seg_confusion(old_model, val_loader, device, len(codes)) if five_heading else None
    score_before = anchor_before['mean_iou'] if five_heading else evaluation(old_model, val_loader)
    if weak_validation is not None:
        from landuse import weak_scene_accuracy
    weak_before=weak_scene_accuracy(old_model,t.dl(weak_validation,batch,False),device) if weak_validation is not None else None
    candidate, _ = t.build_from_checkpoint(t.MODELS / old_file, device=device)
    candidate.train()
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=lr, weight_decay=1e-4)
    scaler = t.new_scaler(device.type == 'cuda')
    best_val = -float('inf')
    best_weights = {k: v.detach().cpu().clone() for k, v in candidate.state_dict().items()}
    history = []
    stale = 0
    for epoch in range(epochs):
        loss = t.train_epoch(candidate, train_loader, optimizer, device, scaler, criterion, seg=kind == 'segmentation')
        metric = evaluation(candidate, val_loader)
        history.append({'epoch': epoch + 1, 'training_loss': float(loss), f'anchor_val_{score_key}': float(metric)})
        print(f'Update {kind}: epoch {epoch + 1}/{epochs}, loss={loss:.4f}, anchor {score_key}={metric:.4f}')
        if metric > best_val + 1e-5:
            best_val, stale = metric, 0
            best_weights = {k: v.detach().cpu().clone() for k, v in candidate.state_dict().items()}
        else:
            stale += 1
        if stale >= patience:
            break
    candidate.load_state_dict(best_weights)
    anchor_after = t.seg_confusion(candidate, val_loader, device, len(codes)) if five_heading else None
    score_after = anchor_after['mean_iou'] if five_heading else evaluation(candidate, val_loader)
    new_score = evaluation(candidate, t.dl(custom_val, batch, False)) if custom_val else None
    previous_new_score = evaluation(old_model, t.dl(custom_val, batch, False)) if custom_val else None
    approved = math.isfinite(score_before) and math.isfinite(score_after) and (score_after + tolerance >= score_before) and (
        new_score is None or previous_new_score is None or new_score + tolerance >= previous_new_score)
    class_gate = class_scores_preserved(anchor_before['per_class_iou'], anchor_after['per_class_iou'], tolerance) if five_heading else None
    if five_heading:
        approved = approved and class_gate
    weak_after=weak_scene_accuracy(candidate,t.dl(weak_validation,batch,False),device) if weak_validation is not None else None
    if weak_after is not None:
        approved=approved and math.isfinite(weak_after) and weak_after+tolerance>=weak_before
    candidate_meta = dict(meta)
    candidate_meta.update({'updated_from': old_file, 'update_utc': utc(),
                           'trained_curated_ids': sorted(trained | {r['id'] for r in fresh}),
                           'anchor_validation_score': float(score_after), 'new_validation_score': new_score,
                           'source': f'{meta.get("source", "unknown")} + curated'})
    # Candidate is always kept; promotion is gated and explicit unless --auto-promote is supplied.
    path = t.record_checkpoint(kind, candidate, candidate_meta, score_after, deploy=False)
    t.RESULTS.mkdir(parents=True, exist_ok=True)
    t.save_rows(t.RESULTS / f'{kind}_update_history.csv', history)
    report = {'task': kind, 'parent': old_file, 'candidate': path.name, 'new_train_records': len(fresh),
              'replay_records': len(replay) + len(previous) + (len(weak_replay) if weak_replay is not None else 0), 'curated_replay': len(previous), 'anchor_before': score_before, 'anchor_after': score_after,
              'weak_scene_replay_records': len(weak_replay) if weak_replay is not None else 0,
              'weak_scene_validation_before':weak_before,'weak_scene_validation_after':weak_after,
              'new_val_before': previous_new_score, 'new_val_after': new_score,
              'promotion_gate_passed': approved, 'auto_promoted': bool(approved and auto_promote),
              'anchor_per_class_iou_before': anchor_before['per_class_iou'] if five_heading else None,
              'anchor_per_class_iou_after': anchor_after['per_class_iou'] if five_heading else None,
              'per_class_gate_passed': class_gate,
              'metric': score_key, 'validated_utc': utc()}
    output = t.RESULTS / f'{kind}_update_{int(time.time())}.json'
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    run_mlflow(kind, old_file, path.name, {'epochs': epochs, 'lr': lr, 'batch': batch,
                                         'replay': replay_count, 'new_records': len(fresh)},
               score_before, score_after, new_score, approved and auto_promote)
    if approved and auto_promote:
        promote(kind, path.name)
    else:
        print('Candidate saved but NOT deployed. Review', output)
        print('To deploy later: python pipeline.py promote --task', kind, '--version', path.name)
    print(json.dumps(report, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description='Smart Agriculture ingestion / versioning / update pipeline')
    sub = p.add_subparsers(dest='command', required=True)
    inp = sub.add_parser('ingest', help='Import labeled images from local folder, ZIP, Hugging Face or Kaggle')
    inp.add_argument('--task', choices=['classification', 'segmentation'], required=True)
    inp.add_argument('--source', choices=['local', 'huggingface', 'kaggle'], required=True)
    inp.add_argument('--path', help='Local directory or ZIP')
    inp.add_argument('--repo', help='Hugging Face dataset repo')
    inp.add_argument('--split', default='train', help='Hugging Face split')
    inp.add_argument('--image-col', default='image')
    inp.add_argument('--label-col', default='label')
    inp.add_argument('--mask-col', default='mask')
    inp.add_argument('--mask-encoding', choices=['raw', 'indexed', 'oem', 'gid15'], default='raw')
    inp.add_argument('--slug', help='Kaggle username/dataset-slug')
    inp.add_argument('--limit', type=int, default=0, help='Max images; 0 means all')
    up = sub.add_parser('update', help='Fine-tune existing model on newly imported data with replay')
    up.add_argument('--task', choices=['classification', 'segmentation'], required=True)
    up.add_argument('--epochs', type=int, default=10)
    up.add_argument('--lr', type=float, default=1e-5)
    up.add_argument('--batch', type=int, default=8)
    up.add_argument('--replay', type=int, default=160)
    up.add_argument('--patience', type=int, default=4)
    up.add_argument('--tolerance', type=float, default=0.005)
    up.add_argument('--min-new', type=int, default=8)
    up.add_argument('--auto-promote', action='store_true')
    push = sub.add_parser('promote', help='Switch production to any existing registered version; supports rollback')
    push.add_argument('--task', choices=['classification', 'segmentation'], required=True)
    push.add_argument('--version', required=True)
    sub.add_parser('status')
    args = p.parse_args()
    if args.command == 'ingest':
        if args.source == 'local':
            if not args.path:
                p.error('--path required for local source')
            ingest_local(args.path, args.task, args.mask_encoding, args.limit)
        elif args.source == 'huggingface':
            if not args.repo:
                p.error('--repo required for Hugging Face source')
            ingest_hf(args.repo, args.split, args.task, args.image_col, args.label_col,
                      args.mask_col, args.mask_encoding, args.limit)
        else:
            if not args.slug:
                p.error('--slug required for Kaggle')
            ingest_kaggle(args.slug, args.task, args.mask_encoding, args.limit)
    elif args.command == 'update':
        update_model(args.task, args.epochs, args.lr, args.batch, args.replay,
                     args.patience, args.tolerance, args.min_new, args.auto_promote)
    elif args.command == 'promote':
        promote(args.task, args.version)
    else:
        rows = manifest_rows()
        print('Production:', json.dumps(read_registry().get('production', {}), indent=2))
        print('Curated records:', len(rows))
        for task in ('classification', 'segmentation'):
            print(task, {split: sum(r['task'] == task and r['split'] == split for r in rows)
                         for split in ('train', 'val', 'test')},
                  'versions:', len(read_registry().get(task, [])))


if __name__ == '__main__':
    main()
