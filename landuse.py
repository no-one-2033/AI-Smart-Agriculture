"""Land-use adaptation: explicit GID-15 gardens/crops plus compatible OEM labels."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import random
import shutil
import urllib.request

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import transforms
from torchvision.transforms import functional as TF
import train as t
import improve as im

REPO = 'snchen1230/GID-15'
ROOT = t.DATA / 'gid_landuse'
CODES = [40, 80, 50, 110, 10, 130]
NAMES = ['Agriculture', 'Water', 'Urban', 'Roads', 'Trees', 'Other']
# GID metadata: 0 unknown, 1 industrial, 2/3 residential, 4 traffic,
# 5/6/7 crop fields, 8 garden, 9 forest, 10 shrub, 11/12 meadow, 13/14/15 water.
GID_TO_ROOT = np.array([255, 2, 2, 2, 3, 0, 0, 0, 0, 4, 5, 0, 0, 1, 1, 1], dtype='uint8')
# OEM tree canopy may be orchard or forest; rangeland can be grass or shrub.
# Ignore ambiguous supervision rather than incorrectly label orchards as forest.
OEM_TO_ROOT = torch.tensor([5, 255, 2, 3, 255, 1, 0, 2])


def url_json(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def preserve_fine_masks():
    """Keep the source's richer labels and verify cached root masks without re-downloading RGB."""
    from litdata.streaming.serializers import NumpySerializer
    state = json.loads((ROOT / 'manifest.json').read_text())
    native = ROOT / 'native_masks'; native.mkdir(exist_ok=True)
    for scene in state['scenes']:
        ident = hashlib.sha256(scene.encode()).hexdigest()[:16]
        target = native / f'{ident}.png'
        if target.exists():
            mask = np.asarray(Image.open(target))
        else:
            url = f'https://huggingface.co/datasets/{REPO}/resolve/{state["revision"]}/{scene}?download=true'
            request = urllib.request.Request(url, headers={'Range': 'bytes=0-19'})
            with urllib.request.urlopen(request, timeout=60) as response:
                import struct
                count, begin, end, image_bytes, mask_bytes = struct.unpack('<5I', response.read())
            if count != 1 or begin + 8 + image_bytes + mask_bytes != end:
                raise ValueError('Review this GID chunk layout before extracting annotation bytes')
            start = begin + 8 + image_bytes
            def read_part(offset):
                last = min(end, offset + 8 * 1024**2) - 1
                for attempt in range(4):
                    try:
                        with urllib.request.urlopen(urllib.request.Request(url, headers={'Range': f'bytes={offset}-{last}'}), timeout=90) as response:
                            content = response.read()
                        if len(content) != last - offset + 1:
                            raise ValueError('Incomplete annotation range')
                        return content
                    except Exception:
                        if attempt == 3:
                            raise
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                raw = b''.join(pool.map(read_part, range(start, end, 8 * 1024**2)))
            mask = NumpySerializer().deserialize(raw)
            if mask.dtype != np.uint8 or mask.ndim != 2 or not set(map(int, np.unique(mask))) <= set(range(16)):
                raise ValueError('Unexpected native annotation encoding')
            Image.fromarray(mask).save(target)
        garden = 0
        for row in state['records']:
            if row['scene'] != scene:
                continue
            _, y, x = row['id'].split('_'); y, x = int(y), int(x)
            fine = mask[y:y + 512, x:x + 512]
            with Image.open(ROOT / f'{row["id"]}.png') as cached:
                if not np.array_equal(np.asarray(cached), GID_TO_ROOT[fine]):
                    raise ValueError('Cached main-category annotation differs from its original fine labels')
            Image.fromarray(fine).save(ROOT / f'{row["id"]}_fine.png')
            row['fine_counts'] = np.bincount(fine.ravel(), minlength=16).tolist()
            garden += row['fine_counts'][8]
        state.setdefault('fine_masks_verified', {})[scene] = {'garden_pixels_in_retained_tiles': garden}
        temp = ROOT / 'manifest.tmp'; temp.write_text(json.dumps(state)); temp.replace(ROOT / 'manifest.json')
        print('Fine labels retained and root mapping verified:', scene, 'garden pixels:', garden, flush=True)


def prepare(train_per_worker=2, validation_scenes=4):
    from litdata import StreamingDataset
    ROOT.mkdir(parents=True, exist_ok=True)
    revision = url_json(f'https://huggingface.co/api/datasets/{REPO}')['sha']
    manifest = ROOT / 'manifest.json'
    state = json.loads(manifest.read_text()) if manifest.exists() else {'revision': revision, 'scenes': [], 'records': []}
    if state['revision'] != revision:
        raise RuntimeError('GID revision changed')
    selected = []
    for split in ['validation', 'train']:
        index = url_json(f'https://huggingface.co/datasets/{REPO}/raw/{revision}/{split}/index.json')
        metadata = url_json(f'https://huggingface.co/datasets/{REPO}/raw/{revision}/{split}/metadata.json')
        if metadata['attributes']['classes'].get('8') != 'garden_plot':
            raise ValueError('GID class metadata does not match the explicit mapping')
        chunks = index['chunks']
        if split == 'train':
            chunks = [c for c in chunks if int(c['filename'].split('-')[2].split('.')[0]) < train_per_worker]
        else:
            # Spread validation scenes over the writer partitions rather than adjacent chunks.
            chunks = [c for c in chunks if c['filename'].endswith('-0.bin')][:validation_scenes]
        for chunk in chunks:
            key = split + '/' + chunk['filename']
            if key not in state['scenes']:
                selected.append((split, chunk, index, metadata))
    state['expected_scenes'] = len(state['scenes']) + len(selected)
    decode = ROOT / 'decode'
    recovery = decode / 'source.json'
    if recovery.exists():
        source = json.loads(recovery.read_text())
        moved = decode / source['filename']
        if moved.exists():
            key = source['split'] + '/' + source['filename']
            if key in state['scenes']:
                moved.unlink()
            else:
                moved.replace(ROOT / (source['split'] + '-' + source['filename']))
        recovery.unlink()
    def download(item):
        split, chunk, _, _ = item
        target = ROOT / (split + '-' + chunk['filename'])
        print('GID downloading', split, chunk['filename'], flush=True)
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{revision}/{split}/{chunk["filename"]}?download=true'
        request = urllib.request.Request(url, headers={'Range': 'bytes=0-0'})
        with urllib.request.urlopen(request, timeout=60) as response:
            size = int(response.headers['Content-Range'].split('/')[-1])
        # LitData chunk_bytes excludes the chunk header; it is NOT the HTTP file size.
        if target.exists() and target.stat().st_size == chunk['chunk_bytes'] and size - chunk['chunk_bytes'] <= 4096:
            start = target.stat().st_size
            with urllib.request.urlopen(urllib.request.Request(url, headers={'Range': f'bytes={start}-{size - 1}'}), timeout=60) as response:
                tail = response.read()
            if len(tail) != size - start:
                raise ValueError('Incomplete GID chunk tail')
            with target.open('ab') as f:
                f.write(tail)
        im.fetch(url, target, size)
        return target
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = {i: pool.submit(download, item) for i, item in enumerate(selected[:3])}
        for i, item in enumerate(selected):
            split, chunk, index, metadata = item
            downloaded = futures.pop(i).result()
            if i + 3 < len(selected):
                futures[i + 3] = pool.submit(download, selected[i + 3])
            # A single-scene index lets the official reader decode the numpy arrays safely.
            decode = ROOT / 'decode'
            decode.mkdir(exist_ok=True)
            moved = decode / chunk['filename']
            (decode / 'source.json').write_text(json.dumps({'split': split, 'filename': chunk['filename']}))
            downloaded.replace(moved)
            single = dict(index); single['chunks'] = [chunk]
            (decode / 'index.json').write_text(json.dumps(single))
            dataset = StreamingDataset(input_dir=str(decode), shuffle=False)
            sample = dataset[0]
            image, mask = np.asarray(sample['image']), np.asarray(sample['class'])
            if image.ndim == 3 and image.shape[0] in (3, 4) and image.shape[-1] not in (3, 4):
                image = image.transpose(1, 2, 0)
            mask = np.squeeze(mask)
            if image.shape[-1] < 3 or image.shape[:2] != mask.shape or not set(map(int, np.unique(mask))) <= set(range(16)):
                raise ValueError('Unexpected GID array shape or class values')
            if image.dtype != np.uint8:
                raise ValueError('Review GID radiometry before training')
            key = split + '/' + chunk['filename']
            scene_id = hashlib.sha256(key.encode()).hexdigest()[:16]
            writer = int(chunk['filename'].split('-')[1])
            fold = 'train' if split == 'train' else ('val' if writer % 2 == 0 else 'test')
            h, w = mask.shape
            records = []
            for y in t.tile_starts(h, 512, 512):
                for x in t.tile_starts(w, 512, 512):
                    label = GID_TO_ROOT[mask[y:y + 512, x:x + 512]]
                    if (label != 255).mean() < .2:
                        continue
                    ident = f'{scene_id}_{y}_{x}'
                    Image.fromarray(image[y:y + 512, x:x + 512, :3]).save(ROOT / f'{ident}.jpg', quality=93)
                    Image.fromarray(label).save(ROOT / f'{ident}.png')
                    records.append({'id': ident, 'scene': key, 'fold': fold,
                                    'counts': np.bincount(label[label != 255], minlength=6).tolist(),
                                    'fine_counts': np.bincount(mask[y:y + 512, x:x + 512].ravel(), minlength=16).tolist()})
            del sample, dataset
            state['records'].extend(records); state['scenes'].append(key)
            temp = manifest.with_suffix('.tmp'); temp.write_text(json.dumps(state)); temp.replace(manifest)
            moved.unlink()
            (decode / 'source.json').unlink()
            print('GID cached', len(state['scenes']), 'scenes,', len(state['records']), 'labeled native-resolution tiles', flush=True)
    print('GID_DATA_READY', flush=True)


class GIDData(torch.utils.data.Dataset):
    def __init__(self, rows, training=False):
        self.rows, self.training = rows, training
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        ident = self.rows[i]['id']
        with Image.open(ROOT / f'{ident}.jpg') as image, Image.open(ROOT / f'{ident}.png') as mask:
            image, mask = image.copy(), mask.copy()
        if self.training:
            crop = transforms.RandomResizedCrop.get_params(image, (.0625, 1), (.9, 1.1))
            image = TF.resized_crop(image, *crop, (256, 256), TF.InterpolationMode.BILINEAR)
            mask = TF.resized_crop(mask, *crop, (256, 256), TF.InterpolationMode.NEAREST)
            if random.random() < .5:
                image, mask = TF.hflip(image), TF.hflip(mask)
            if random.random() < .5:
                image, mask = TF.vflip(image), TF.vflip(mask)
            turns = random.randint(0, 3)
            if turns:
                image, mask = image.rotate(90 * turns), mask.rotate(90 * turns)
            image = transforms.ColorJitter(.12, .12, .08, .01)(image)
        return TF.normalize(TF.to_tensor(image), t.MEAN, t.STD), torch.from_numpy(np.asarray(mask, dtype='int64').copy())


class PartialOEM(torch.utils.data.Dataset):
    def __init__(self, rows, training=False):
        self.data = im.OEMData(rows, training)
    def __len__(self):
        return len(self.data)
    def __getitem__(self, i):
        image, labels = self.data[i]
        target = OEM_TO_ROOT[labels.clamp(0, 7)]
        target[labels == 255] = 255
        return image, target


def datasets():
    state = json.loads((ROOT / 'manifest.json').read_text())
    oem = json.loads((im.CACHE / 'manifest.json').read_text())
    parts = im.partitions(oem)
    result = []
    for i, fold in enumerate(['train', 'val', 'test']):
        rows = [r for r in state['records'] if r['fold'] == fold]
        if not rows:
            raise ValueError('Missing GID fold; finish preparation')
        result.append(torch.utils.data.ConcatDataset([PartialOEM(parts[i], i == 0), GIDData(rows, i == 0)]))
    return state, oem, result


def incremental_data(meta):
    state = json.loads((ROOT / 'manifest.json').read_text())
    oem = json.loads((im.CACHE / 'manifest.json').read_text())
    if state['revision'] != meta['gid_revision'] or oem['revision'] != meta['dataset_revision']:
        raise RuntimeError('Land-use source revisions changed')
    expected = set(meta['gid_scenes'])
    if not expected <= set(state['scenes']):
        raise RuntimeError('A baseline GID scene is missing')
    retention_scene = meta.get('training_config', {}).get('retention_scene')
    if retention_scene:
        state = dict(state, records=[dict(row, fold='val') if row['scene'] == retention_scene else row for row in state['records']])
    parts = im.partitions(oem)
    records, split = [], {}
    for i, fold in enumerate(['train', 'val', 'test']):
        start = len(records)
        records.extend(dict(row, source='oem') for row in parts[i])
        records.extend(dict(row, source='gid') for row in state['records'] if row['scene'] in expected and row['fold'] == fold)
        split[fold] = list(range(start, len(records)))
    class Raw(torch.utils.data.Dataset):
        _fingerprint = meta['dataset_fingerprint']
        def __len__(self):
            return len(records)
        def __getitem__(self, i):
            row = records[i]; ident = row['id']
            cache = im.CACHE if row['source'] == 'oem' else ROOT
            with Image.open(cache / f'{ident}.jpg') as image, Image.open(cache / f'{ident}.png') as mask:
                pixels = np.asarray(mask)
                labels = (np.array([255, 5, 255, 2, 3, 255, 1, 0, 2], dtype='uint8')[pixels]
                          if row['source'] == 'oem' else pixels)
                codes = np.zeros_like(labels)
                for label, code in enumerate(CODES):
                    codes[labels == label] = code
                return {'image': image.copy(), 'mask': Image.fromarray(codes)}
    return Raw(), split, {code: code for code in CODES}, CODES, 'land-use application codes'


def refinement_state(state, retention_scene=None):
    """Reserve a whole existing training scene to check forest retention, not unseen generalization."""
    totals = {}
    for row in state['records']:
        if row['fold'] == 'train':
            totals.setdefault(row['scene'], np.zeros(6, dtype=np.int64))
            totals[row['scene']] += np.asarray(row['counts'])
    eligible = sorted(scene for scene, counts in totals.items() if counts[4] >= 100000)
    if not eligible:
        raise ValueError('No forest-containing training scene available for retention validation')
    scene = retention_scene or min(eligible, key=lambda name: hashlib.sha256(('forest-retention-42:' + name).encode()).hexdigest())
    if scene not in eligible:
        raise ValueError('Pinned forest retention scene is missing or has insufficient forest reference')
    records = [dict(row, fold='val') if row['scene'] == scene else dict(row) for row in state['records']]
    return dict(state, records=records), scene


class PartialLandUseLoss(nn.Module):
    """Source-only set supervision for ambiguous cover, without inventing a functional-use label."""
    def __init__(self, weights):
        super().__init__()
        self.hard = im.BalancedLoss(weights)
    def forward(self, scores, target):
        known = target < 6
        hard_target = torch.where(known, target, 255)
        loss = self.hard(scores, hard_target) if known.any() else scores.float().sum() * 0
        log_probs = scores.float().log_softmax(1)
        terms = []
        # Canopy can occur in agricultural, urban, forest or other use, but is not water/road surface.
        # Rangeland is herbaceous vegetation (Agriculture in the requested hierarchy) or Other.
        for sentinel, allowed in [(6, [0, 2, 4, 5]), (7, [0, 5])]:
            mask = target == sentinel
            if mask.any():
                terms.append(-torch.logsumexp(log_probs[:, allowed], dim=1)[mask])
        if terms:
            loss = loss + .25 * torch.cat(terms).mean()
        return loss


class NativeLandUse(torch.utils.data.Dataset):
    """Train at the same 512-pixel context used by validation and deployment."""
    def __init__(self, gid, oem):
        self.rows = [dict(row, source='gid') for row in gid if row['fold'] == 'train']
        self.rows += [dict(row, source='oem') for row in im.partitions(oem)[0]]
        if not self.rows:
            raise ValueError('No native-resolution training records')
        protection = t.DATA / 'evaluation' / 'protection.json'
        protected = set()
        if protection.exists():
            value = json.loads(protection.read_text()); fingerprint = value.pop('fingerprint')
            if hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest() != fingerprint:
                raise ValueError('Evaluation protection metadata changed')
            import evaluate as evaluation
            manifest = evaluation.load_verified_manifest()
            if manifest['fingerprint'] != value['manifest_fingerprint']:
                raise ValueError('Evaluation protection/manifest mismatch')
            protected = set(value['pixel_fingerprints'])
        # Verify exact-image exclusion before workers begin; source folds also exclude test locations.
        for row in self.rows:
            cache = ROOT if row['source'] == 'gid' else im.CACHE
            with Image.open(cache / (row['id'] + '.jpg')) as image:
                if t.pixel_fingerprint(image) in protected:
                    raise ValueError('Protected evaluation image appears in native training data')
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        row = self.rows[i]
        cache = ROOT if row['source'] == 'gid' else im.CACHE
        with Image.open(cache / (row['id'] + '.jpg')) as image, Image.open(cache / (row['id'] + '.png')) as mask:
            image = image.convert('RGB'); labels = np.asarray(mask).copy()
        if row['source'] == 'oem':
            if not set(np.unique(labels)) <= set(range(9)):
                raise ValueError('Invalid OpenEarthMap label codes')
            labels = np.array([255, 5, 7, 2, 3, 6, 1, 0, 2], dtype='uint8')[labels]
        if image.size != (512, 512) or labels.shape != (512, 512):
            raise ValueError('Native refinement requires aligned 512-pixel tiles')
        if not set(np.unique(labels)) <= {0, 1, 2, 3, 4, 5, 6, 7, 255}:
            raise ValueError('Invalid land-use label codes')
        mask = Image.fromarray(labels.astype('uint8'))
        if random.random() < .5:
            image, mask = TF.hflip(image), TF.hflip(mask)
        if random.random() < .5:
            image, mask = TF.vflip(image), TF.vflip(mask)
        turns = random.randint(0, 3)
        if turns:
            image, mask = image.rotate(90 * turns), mask.rotate(90 * turns)
        image = transforms.ColorJitter(.08, .08, .05, .005)(image)
        return TF.normalize(TF.to_tensor(image), t.MEAN, t.STD), torch.from_numpy(np.asarray(mask, dtype='int64').copy())


def fit(epochs=8, batch=8, resume=False, patience=3, refine=False, parent_filename=None):
    if parent_filename and (not refine or Path(parent_filename).name != parent_filename):
        raise ValueError('An explicit parent must be a checkpoint filename used with --refine')
    t.seed_all(); device = t.device_name()
    state, oem, data = datasets()
    retention_scene = None
    if refine:
        policy_path = ROOT / 'refinement_split.json'
        if policy_path.exists():
            policy = json.loads(policy_path.read_text())
            if policy['gid_revision'] != state['revision']:
                raise ValueError('Pinned retention policy source revision changed')
            state, retention_scene = refinement_state(state, policy['retention_scene'])
        else:
            state, retention_scene = refinement_state(state)
            policy_path.write_text(json.dumps({'version': 1, 'gid_revision': state['revision'], 'retention_scene': retention_scene, 'previously_seen_by_parent': True}, indent=2))
        original_train, original_val, original_test = im.partitions(oem)
        data = [None, torch.utils.data.ConcatDataset([PartialOEM(original_val), GIDData([row for row in state['records'] if row['fold'] == 'val'])]), data[2]]
        data[0] = NativeLandUse(state['records'], oem)
        counts_check = np.array([row['counts'] for row in state['records'] if row['fold'] == 'val']).sum(0)
        if (counts_check[:5] < 1000).any():
            raise ValueError('Refinement validation lacks a main category')
        print('Forest retention scene (previously seen by parent):', retention_scene, flush=True)
    if len(state['scenes']) != state.get('expected_scenes', 20):
        raise RuntimeError('Finish the requested scene preparation before training')
    print('LANDUSE split sizes:', *map(len, data), flush=True)
    t.RESULTS.mkdir(parents=True, exist_ok=True)
    if refine:
        registry = json.loads((t.MODELS / 'registry.json').read_text())
        previous = parent_filename or registry['production']['segmentation']
        if previous not in {entry['file'] for entry in registry['segmentation']}:
            raise ValueError('Unknown refinement parent checkpoint')
        model, parent_meta = t.build_from_checkpoint(t.MODELS / previous)
        if parent_meta.get('taxonomy') != 'hierarchical-landuse-v1' or parent_meta['class_codes'] != CODES:
            raise ValueError('Refinement requires the existing six-category land-use checkpoint')
        if (parent_meta['gid_revision'], parent_meta['dataset_revision']) != (state['revision'], oem['revision']) or not set(parent_meta['gid_scenes']) <= set(state['scenes']):
            raise ValueError('Refinement removed a parent scene or changed source revisions')
        added_scenes = set(state['scenes']) - set(parent_meta['gid_scenes'])
        if any(not scene.startswith('train/') for scene in added_scenes):
            raise ValueError('New validation/test scenes require a separately versioned evaluation protocol')
        learning_rate = 2e-5
    else:
        previous = json.loads((t.RESULTS / 'oem_report.json').read_text())['checkpoint']
        parent, _ = t.build_from_checkpoint(t.MODELS / previous)
        model = t.ResNet18UNet(6)
        compatible = {key: value for key, value in parent.state_dict().items() if value.shape == model.state_dict()[key].shape}
        model.load_state_dict(compatible, strict=False)
        # Reuse compatible output filters too, instead of making the new head learn from random weights.
        with torch.no_grad():
            for i, indices in enumerate([[6], [5], [2, 7], [3], [4], [0, 1]]):
                model.head[-1].weight[i].copy_(parent.head[-1].weight[indices].mean(0))
                model.head[-1].bias[i].copy_(parent.head[-1].bias[indices].mean())
        del parent
        learning_rate = 8e-5
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = t.new_scaler(True)
    # Count only compatible supervised pixels from the training folds.
    counts = np.array([r['counts'] for r in state['records'] if r['fold'] == 'train']).sum(0)
    for row in im.partitions(oem)[0]:
        for source, target in enumerate(OEM_TO_ROOT.tolist(), 1):
            if target != 255:
                counts[target] += row['counts'][source]
    weights = np.sqrt(counts.sum() / np.maximum(counts, 1)); weights = np.clip(weights / weights.mean(), .4, 3)
    if (counts < 1000).any():
        raise RuntimeError(f'Insufficient supervised training pixels for a main category: {counts.tolist()}')
    criterion_class = PartialLandUseLoss if refine else im.BalancedLoss
    criterion = criterion_class(torch.tensor(weights, device=device, dtype=torch.float32))
    loaders = [torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=i == 0, num_workers=2 if i < 2 else 0,
               persistent_workers=i < 2, pin_memory=True) for i, ds in enumerate(data)]
    history, best, best_state, stale, start = [], -1., None, 0, 0
    baseline = t.seg_confusion(model, loaders[1], device, 6) if refine else None
    if baseline:
        best = baseline['mean_iou']
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print('NATIVE_BASELINE', json.dumps(baseline), flush=True)
    target = t.MODELS / ('landuse_native_resume.pt' if refine else 'landuse_resume.pt')
    if resume and target.exists():
        saved = torch.load(target, map_location='cpu', weights_only=True)
        if (saved['gid_revision'], saved['oem_revision'], saved['gid_scenes']) != (state['revision'], oem['revision'], sorted(state['scenes'])):
            raise RuntimeError('Resume source snapshot mismatch')
        if saved.get('partial_labels', False) != refine or saved.get('retention_scene') != retention_scene or saved.get('parent', previous) != previous or saved.get('native', False) != refine:
            raise ValueError('Resume training protocol/parent mismatch')
        model.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']); scaler.load_state_dict(saved['scaler'])
        start, history, best, best_state, stale = saved['epoch'], saved['history'], saved['best'], saved['best_model'], saved['stale']
    for epoch in range(start, epochs):
        loss = t.train_epoch(model, loaders[0], opt, device, scaler, criterion, seg=True)
        metric = t.seg_confusion(model, loaders[1], device, 6)['mean_iou']
        if not np.isfinite(loss) or not np.isfinite(metric):
            raise RuntimeError('Non-finite land-use training result')
        scheduler.step(); history.append({'epoch': epoch + 1, 'loss': loss, 'val_mean_iou': metric})
        print('LANDUSE epoch', epoch + 1, 'loss', round(loss, 4), 'val_mIoU', round(metric, 4), flush=True)
        if metric > best:
            best, stale = metric, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        payload = {'model': model.state_dict(), 'best_model': best_state, 'optimizer': opt.state_dict(),
                   'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(), 'epoch': epoch + 1,
                   'history': history, 'best': best, 'gid_revision': state['revision'], 'oem_revision': oem['revision']}
        payload['stale'] = stale; payload['gid_scenes'] = sorted(state['scenes'])
        payload['parent'] = previous; payload['native'] = refine; payload['retention_scene'] = retention_scene; payload['partial_labels'] = refine
        temp = target.with_suffix('.tmp')
        torch.save(payload, temp); temp.replace(target)
        t.save_rows(t.RESULTS / ('landuse_native_history.csv' if refine else 'landuse_history.csv'), history)
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    score = t.seg_confusion(model, loaders[2], device, 6)
    meta = {'task': 'segmentation', 'arch': 'resnet18_unet', 'source': f'{REPO} + compatible OpenEarthMap labels',
            'taxonomy': 'hierarchical-landuse-v1', 'class_codes': CODES, 'class_names': NAMES,
            'gid_revision': state['revision'], 'dataset_revision': oem['revision'], 'updated_from': previous,
            'training_config': {'epochs_completed': len(history), 'batch': batch, 'lr': learning_rate, 'train_samples': len(data[0]), 'native_resolution': 512 if refine else 256}}
    meta['gid_scenes'] = sorted(state['scenes'])
    if refine:
        meta['training_config']['retention_scene'] = retention_scene
        meta['training_config']['retention_previously_seen_by_parent'] = True
        meta['training_config']['added_training_scenes'] = len(added_scenes)
        meta['training_config']['gid_training_scenes'] = len({r['scene'] for r in state['records'] if r['fold'] == 'train'})
        meta['training_config']['partial_label_policy'] = 'canopy:agriculture/urban/trees/other;rangeland:agriculture/other;weight:0.25'
        meta['inference_tile'] = 512
        meta['training_config']['selected_parent'] = bool(best <= baseline['mean_iou'])
        meta['training_config']['selected_epoch'] = 0 if best <= baseline['mean_iou'] else max(history, key=lambda row: row['val_mean_iou'])['epoch']
    meta['dataset_fingerprint'] = hashlib.sha256(json.dumps([state['revision'], oem['revision'], meta['gid_scenes']]).encode()).hexdigest()
    path = t.record_checkpoint('segmentation', model, meta, best, deploy=False)
    mlflow = t.configure_tracking('segmentation')
    with mlflow.start_run(run_name='landuse_native_refinement' if refine else 'landuse_garden_adaptation'):
        mlflow.log_params(meta['training_config']); mlflow.log_metric('validation_miou', best)
        mlflow.log_metric('heldout_miou', score['mean_iou']); mlflow.log_artifact(str(path), 'model')
    (t.RESULTS / ('landuse_native_report.json' if refine else 'landuse_report.json')).write_text(json.dumps({'checkpoint': path.name, 'meta': meta,
         'heldout': score, 'baseline_validation': baseline, 'best_validation_miou': best, 'split_sizes': list(map(len, data))}, indent=2))
    print('LANDUSE_TRAINING_COMPLETE', path.name, score['mean_iou'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['prepare', 'fine-masks', 'train'])
    parser.add_argument('--epochs', type=int, default=8); parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--train-per-worker', type=int, default=2)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--refine', action='store_true', help='Continue the selected land-use model at native 512-pixel resolution')
    parser.add_argument('--parent', help='Registered checkpoint filename to refine without changing the active dashboard model')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.train_per_worker)
    elif args.action == 'fine-masks':
        preserve_fine_masks()
    else:
        fit(args.epochs, args.batch, args.resume, args.patience, args.refine, args.parent)
