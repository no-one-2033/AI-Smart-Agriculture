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
# Versioned five-heading protocol: canopy directly supervises Trees. Bare/rangeland
# lack a reliable heading and are ignored in references, never a sixth prediction.
FIVE_TAXONOMY = 'five-land-groups-v1'
FIVE_CODES = CODES[:5]
FIVE_OEM = np.array([255, 255, 255, 2, 3, 4, 1, 0, 2], dtype='uint8')
BARE_TAXONOMY = 'six-land-groups-v1'
BARE_CODES = FIVE_CODES + [60]
BARE_NAMES = NAMES[:5] + ['Bare ground']
BARE_OEM = np.array([255, 5, 255, 2, 3, 4, 1, 0, 2], dtype='uint8')


def five_labels(labels, source, bare_ground=False):
    labels = np.asarray(labels)
    if source == 'oem':
        if not set(np.unique(labels)) <= set(range(9)):
            raise ValueError('Invalid OpenEarthMap source labels')
        return (BARE_OEM if bare_ground else FIVE_OEM)[labels].astype('int64')
    if source != 'gid' or not set(np.unique(labels)) <= {0, 1, 2, 3, 4, 5, 255}:
        raise ValueError('Invalid GID root labels')
    return np.where(labels < 5, labels, 255).astype('int64')


def five_from_oem(model, bare_ground=False):
    """Transfer the trained eight-class body and compatible classifier channels."""
    if model.head[-1].out_channels != 8:
        raise ValueError('Five-heading initialization requires the original OEM head')
    old = model.head[-1]
    head = nn.Conv2d(old.in_channels, 6 if bare_ground else 5, old.kernel_size, bias=old.bias is not None).to(old.weight.device)
    with torch.no_grad():
        # Urban combines developed surface and building channels; subsequent training
        # learns the merged boundary. Tree weights are copied, not randomly reset.
        for target, sources in enumerate([[6], [5], [2, 7], [3], [4]] + ([[0]] if bare_ground else [])):
            head.weight[target].copy_(old.weight[sources].mean(0))
            if old.bias is not None:
                head.bias[target].copy_(old.bias[sources].mean(0))
    model.head[-1] = head
    model.inference_tile = 512
    model.freeze_batch_norm = True
    return model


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
    def __init__(self, rows, training=False, five_groups=False, bare_ground=False):
        self.data = im.OEMData(rows, training)
        self.five_groups = five_groups
        self.bare_ground = bare_ground
    def __len__(self):
        return len(self.data)
    def __getitem__(self, i):
        image, labels = self.data[i]
        lut = torch.from_numpy((BARE_OEM if self.bare_ground else FIVE_OEM)[1:].astype('int64')) if self.five_groups else OEM_TO_ROOT
        target = lut[labels.clamp(0, 7)]
        target[labels == 255] = 255
        return image, target


class FiveGID(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.data = GIDData(rows)
    def __len__(self):
        return len(self.data)
    def __getitem__(self, i):
        image, target = self.data[i]
        return image, torch.where(target < 5, target, 255)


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
    codes_for_model = BARE_CODES if meta.get('taxonomy') == BARE_TAXONOMY else FIVE_CODES if meta.get('taxonomy') == FIVE_TAXONOMY else CODES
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
                if meta.get('taxonomy') in (FIVE_TAXONOMY, BARE_TAXONOMY):
                    labels = five_labels(pixels, row['source'], meta['taxonomy'] == BARE_TAXONOMY)
                else:
                    labels = (np.array([255, 5, 255, 2, 3, 255, 1, 0, 2], dtype='uint8')[pixels]
                              if row['source'] == 'oem' else pixels)
                codes = np.zeros_like(labels)
                for label, code in enumerate(codes_for_model):
                    codes[labels == label] = code
                return {'image': image.copy(), 'mask': Image.fromarray(codes.astype('uint8'))}
    return Raw(), split, {code: code for code in codes_for_model}, codes_for_model, 'land-use application codes'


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
    def __init__(self, gid, oem, training=True, low_resolution=False, five_groups=False, bare_ground=False, color_jitter=None, rotation_degrees=0):
        self.training = training
        self.low_resolution = low_resolution
        self.five_groups = five_groups
        self.bare_ground = bare_ground
        self.color_jitter=color_jitter or (.08,.08,.05,.005)
        self.rotation_degrees=rotation_degrees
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
        if self.five_groups:
            labels = five_labels(labels, row['source'], self.bare_ground)
        elif row['source'] == 'oem':
            if not set(np.unique(labels)) <= set(range(9)):
                raise ValueError('Invalid OpenEarthMap label codes')
            labels = np.array([255, 5, 7, 2, 3, 6, 1, 0, 2], dtype='uint8')[labels]
        if image.size != (512, 512) or labels.shape != (512, 512):
            raise ValueError('Native refinement requires aligned 512-pixel tiles')
        if not set(np.unique(labels)) <= {0, 1, 2, 3, 4, 5, 6, 7, 255}:
            raise ValueError('Invalid land-use label codes')
        mask = Image.fromarray(labels.astype('uint8'))
        if self.training:
            if self.low_resolution and random.random() < .5:
                side = random.choice([128, 192, 256, 384])
                image = image.resize((side, side), Image.Resampling.BILINEAR).resize((512, 512), Image.Resampling.BILINEAR)
            if random.random() < .5:
                image, mask = TF.hflip(image), TF.hflip(mask)
            if random.random() < .5:
                image, mask = TF.vflip(image), TF.vflip(mask)
            turns = random.randint(0, 3)
            if turns:
                image, mask = image.rotate(90 * turns), mask.rotate(90 * turns)
            if self.rotation_degrees:
                angle=random.uniform(-self.rotation_degrees,self.rotation_degrees)
                image=TF.rotate(image,angle,interpolation=TF.InterpolationMode.BILINEAR,fill=tuple(round(255*c) for c in t.MEAN))
                mask=TF.rotate(mask,angle,interpolation=TF.InterpolationMode.NEAREST,fill=255)
            image = transforms.ColorJitter(*self.color_jitter)(image)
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
    meta['freeze_batch_norm'] = bool(getattr(model, 'freeze_batch_norm', False))
    meta['training_config']['freeze_batch_norm'] = meta['freeze_batch_norm']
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


def calibrate(parent_filename, images=384, seed=42):
    """Re-estimate BN from balanced training sources; choose using retention validation only."""
    from torch.optim.swa_utils import update_bn
    import pipeline as registry_io
    if not parent_filename or parent_filename not in {r['file'] for r in registry_io.read_registry().get('segmentation', [])}:
        raise ValueError('Calibration requires a registered segmentation checkpoint filename')
    if images < 2 or images % 2:
        raise ValueError('Calibration image count must be a positive even number')
    t.seed_all(); device = t.device_name()
    model, meta = t.build_from_checkpoint(t.MODELS / parent_filename, device)
    if meta.get('taxonomy') != 'hierarchical-landuse-v1' or meta['class_codes'] != CODES:
        raise ValueError('Calibration requires the six-heading land-use model')
    state = json.loads((ROOT / 'manifest.json').read_text())
    oem = json.loads((im.CACHE / 'manifest.json').read_text())
    if (meta['gid_revision'], meta['dataset_revision']) != (state['revision'], oem['revision']):
        raise ValueError('Calibration source revisions differ from the checkpoint')
    expected = set(meta['gid_scenes'])
    if not expected <= set(state['scenes']):
        raise ValueError('A parent source scene is missing')
    policy = json.loads((ROOT / 'refinement_split.json').read_text())
    if policy['gid_revision'] != state['revision'] or meta.get('training_config', {}).get('retention_scene', policy['retention_scene']) != policy['retention_scene']:
        raise ValueError('Calibration retention policy differs from the checkpoint')
    state = dict(state, records=[r for r in state['records'] if r['scene'] in expected])
    state, retention = refinement_state(state, policy['retention_scene'])
    data = NativeLandUse(state['records'], oem, training=False)
    rng = random.Random(seed)
    pools = [[i for i, r in enumerate(data.rows) if r['source'] == source] for source in ['gid', 'oem']]
    if min(map(len, pools)) < images // 2:
        raise ValueError('Insufficient training images to balance both calibration sources')
    indices = rng.sample(pools[0], images // 2) + rng.sample(pools[1], images // 2)
    rng.shuffle(indices)
    chosen = [{'source': data.rows[i]['source'], 'id': data.rows[i]['id']} for i in indices]
    val = torch.utils.data.ConcatDataset([PartialOEM(im.partitions(oem)[1]), GIDData([r for r in state['records'] if r['fold'] == 'val'])])
    loader = torch.utils.data.DataLoader(val, batch_size=8, num_workers=2, persistent_workers=True, pin_memory=device.type == 'cuda')
    before = t.seg_confusion(model, loader, device, 6)
    original = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    calibration = torch.utils.data.DataLoader(torch.utils.data.Subset(data, indices), batch_size=8, num_workers=2, pin_memory=device.type == 'cuda')
    update_bn(calibration, model, device=device)
    after = t.seg_confusion(model, loader, device, 6)
    improved = after['mean_iou'] > before['mean_iou'] + 1e-4
    metadata = dict(meta); metadata['training_config'] = dict(meta.get('training_config', {}))
    metadata['normalization_parent'] = parent_filename
    metadata['training_config'].update(normalization_correction='balanced_training_statistics', normalization_calibration_images=images,
        normalization_seed=seed, normalization_indices_sha256=hashlib.sha256(json.dumps(chosen, sort_keys=True).encode()).hexdigest())
    if not improved:
        model.load_state_dict(original)
    test = torch.utils.data.ConcatDataset([PartialOEM(im.partitions(oem)[2]), GIDData([r for r in state['records'] if r['fold'] == 'test'])])
    comparison = t.seg_confusion(model, torch.utils.data.DataLoader(test, batch_size=8, num_workers=2, pin_memory=device.type == 'cuda'), device, 6)
    path = t.record_checkpoint('segmentation', model, metadata, after['mean_iou'], deploy=False) if improved else t.MODELS / parent_filename
    report = {'checkpoint': path.name, 'parent': parent_filename, 'improved_validation': improved, 'calibration_ids': chosen,
              'reference_review': 'pending', 'retention_scene': retention, 'validation_before': before, 'validation_after': after,
              'heldout': comparison, 'meta': metadata if improved else meta, 'protocol': '384 balanced training-source images by default; no labels used by BN update'}
    target = t.RESULTS / 'landuse_calibration_report.json'; target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2))
    mlflow = t.configure_tracking('segmentation')
    with mlflow.start_run(run_name='landuse_balanced_bn_calibration'):
        mlflow.set_tag('role', 'normalization_calibration_not_training')
        mlflow.log_params({'parent': parent_filename, 'calibration_images': images, 'seed': seed, 'source_balance': 'equal GID and OEM training images'})
        mlflow.log_metrics({'validation_before': before['mean_iou'], 'validation_after': after['mean_iou'], 'comparison_miou': comparison['mean_iou']})
        mlflow.log_artifact(str(target), 'evaluation')
        if improved:
            mlflow.log_artifact(str(path), 'model')
    print('CALIBRATION_COMPLETE', path.name, 'validation', before['mean_iou'], '->', after['mean_iou'], 'comparison', comparison['mean_iou'], flush=True)


class ResolutionStress(torch.utils.data.Dataset):
    """Reduce RGB detail while leaving independent reference geometry untouched."""
    def __init__(self, data, indices=None, side=160):
        self.data = data
        self.indices = list(range(len(data))) if indices is None else list(indices)
        self.side = side
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        image, target = self.data[self.indices[i]]
        size = image.shape[-2:]
        low = torch.nn.functional.interpolate(image[None], size=(self.side, self.side), mode='bilinear', align_corners=False, antialias=True)
        image = torch.nn.functional.interpolate(low, size=size, mode='bilinear', align_corners=False)[0]
        return image, target


def robust_fit(parent_filename, epochs=3, batch=8, resume=False):
    import pipeline as registry_io
    if epochs < 1 or batch < 1 or parent_filename not in {r['file'] for r in registry_io.read_registry().get('segmentation', [])}:
        raise ValueError('Robustness training requires positive epochs/batch and a registered parent')
    t.seed_all(); device = t.device_name()
    model, parent_meta = t.build_from_checkpoint(t.MODELS / parent_filename, device)
    state, oem, _ = datasets()
    if parent_meta.get('taxonomy') != 'hierarchical-landuse-v1' or parent_meta['class_codes'] != CODES:
        raise ValueError('Robustness training requires the six-heading land-use model')
    if (parent_meta['gid_revision'], parent_meta['dataset_revision']) != (state['revision'], oem['revision']) or not set(parent_meta['gid_scenes']) <= set(state['scenes']):
        raise ValueError('Robustness source snapshot changed or removed a parent scene')
    if any(not name.startswith('train/') for name in set(state['scenes'])-set(parent_meta['gid_scenes'])):
        raise ValueError('New evaluation scenes require a separately versioned protocol')
    if len(state['scenes']) != state.get('expected_scenes'):
        raise ValueError('Finish source preparation before robustness training')
    policy = json.loads((ROOT / 'refinement_split.json').read_text())
    if policy['gid_revision'] != state['revision']:
        raise ValueError('Robustness retention revision mismatch')
    state, retention = refinement_state(state, policy['retention_scene'])
    train_data = NativeLandUse(state['records'], oem, low_resolution=True)
    parts = im.partitions(oem)
    val_rows = [r for r in state['records'] if r['fold'] == 'val']
    val_data = torch.utils.data.ConcatDataset([PartialOEM(parts[1]), GIDData(val_rows)])
    rng = random.Random(42)
    tree = [i for i,r in enumerate(val_rows) if r['counts'][4] >= 1000]
    if not tree:
        raise ValueError('Resolution validation requires known forest references')
    chosen_gid = rng.sample(tree, min(8, len(tree)))
    chosen_gid += rng.sample([i for i in range(len(val_rows)) if i not in chosen_gid], 96-len(chosen_gid))
    stress_indices = rng.sample(list(range(len(parts[1]))), 96) + [len(parts[1])+i for i in chosen_gid]
    stress_data = ResolutionStress(val_data, stress_indices)
    def loader(data, training=False):
        return torch.utils.data.DataLoader(data, batch_size=batch, shuffle=training, num_workers=2, persistent_workers=True, pin_memory=device.type=='cuda')
    train_loader, val_loader, stress_loader = loader(train_data, True), loader(val_data), loader(stress_data)
    baseline = t.seg_confusion(model, val_loader, device, 6)
    baseline_stress = t.seg_confusion(model, stress_loader, device, 6)
    best_score = .7*baseline['mean_iou']+.3*baseline_stress['mean_iou']
    best_native, best_stress = baseline['mean_iou'], baseline_stress['mean_iou']
    best_epoch = 0; best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    print('ROBUST_BASELINE', json.dumps({'native':best_native,'stress':best_stress,'selection':best_score}), flush=True)
    # Preserve a stable normalization profile while learning invariance to reduced detail.
    model.freeze_batch_norm = True
    counts = np.array([r['counts'] for r in state['records'] if r['fold']=='train']).sum(0)
    for row in parts[0]:
        for source,target in enumerate(OEM_TO_ROOT.tolist(),1):
            if target != 255: counts[target] += row['counts'][source]
    if (counts < 1000).any(): raise ValueError('A training category lacks supervision')
    weights = np.sqrt(counts.sum()/np.maximum(counts,1)); weights = np.clip(weights/weights.mean(),.4,3)
    criterion = PartialLandUseLoss(torch.tensor(weights,device=device,dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    scaler = t.new_scaler(device.type=='cuda')
    signature = hashlib.sha256(json.dumps([state['revision'],oem['revision'],sorted(state['scenes']),retention,stress_indices,parent_filename,epochs,batch,'low-resolution-v1']).encode()).hexdigest()
    target = t.MODELS/'landuse_robust_resume.pt'; history=[]; start=0
    if resume and target.exists():
        saved=torch.load(target,map_location='cpu',weights_only=True)
        if saved['signature'] != signature: raise ValueError('Robustness resume protocol mismatch')
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler'])
        start,history,best_state,best_score,best_native,best_stress,best_epoch=[saved[k] for k in ['epoch','history','best_model','best_score','best_native','best_stress','best_epoch']]
    for epoch in range(start,epochs):
        loss=t.train_epoch(model,train_loader,opt,device,scaler,criterion,seg=True)
        native=t.seg_confusion(model,val_loader,device,6)['mean_iou']
        stress=t.seg_confusion(model,stress_loader,device,6)['mean_iou']
        score=.7*native+.3*stress
        if not all(np.isfinite(v) for v in [loss,native,stress,score]):raise ValueError('Non-finite robustness result')
        scheduler.step();history.append({'epoch':epoch+1,'loss':loss,'val_mean_iou':native,'stress_val_mean_iou':stress,'selection_score':score})
        print('ROBUST_EPOCH',epoch+1,'native',round(native,4),'stress',round(stress,4),'selection',round(score,4),flush=True)
        if score > best_score+1e-4:
            best_score,best_native,best_stress,best_epoch=score,native,stress,epoch+1
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        payload={'model':model.state_dict(),'best_model':best_state,'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),
                 'signature':signature,'epoch':epoch+1,'history':history,'best_score':best_score,'best_native':best_native,'best_stress':best_stress,'best_epoch':best_epoch}
        temp=target.with_suffix('.tmp');torch.save(payload,temp);temp.replace(target)
        t.save_rows(t.RESULTS/'landuse_robust_history.csv',history)
    model.load_state_dict(best_state)
    test_data=torch.utils.data.ConcatDataset([PartialOEM(parts[2]),GIDData([r for r in state['records'] if r['fold']=='test'])])
    comparison=t.seg_confusion(model,loader(test_data),device,6)
    stress_comparison=t.seg_confusion(model,loader(ResolutionStress(test_data)),device,6)
    metadata=dict(parent_meta)
    metadata.update(gid_scenes=sorted(state['scenes']),updated_from=parent_filename,freeze_batch_norm=True,inference_tile=512)
    metadata['dataset_fingerprint']=hashlib.sha256(json.dumps([state['revision'],oem['revision'],sorted(state['scenes'])]).encode()).hexdigest()
    metadata['training_config']={'epochs_completed':len(history),'selected_epoch':best_epoch,'batch':batch,'lr':1e-5,'train_samples':len(train_data),'native_resolution':512,
       'low_resolution_augmentation':'50% RGB downsample to 128/192/256/384 then bilinear upsample; masks unchanged','freeze_batch_norm':True,
       'retention_scene':retention,'retention_previously_seen_by_parent':True,'selection_rule':'0.7 native validation IoU + 0.3 resolution-stress validation IoU',
       'stress_validation_samples':len(stress_data),'stress_input_side':160,'stress_indices':stress_indices,'partial_label_policy':'canopy set + rangeland set; weight 0.25'}
    path=t.record_checkpoint('segmentation',model,metadata,best_native,deploy=False)
    report={'checkpoint':path.name,'meta':metadata,'baseline_validation':baseline,'baseline_stress_validation':baseline_stress,'best_validation_miou':best_native,
            'best_stress_validation_miou':best_stress,'best_selection_score':best_score,'heldout':comparison,'heldout_stress':stress_comparison,
            'split_sizes':[len(train_data),len(val_data),len(test_data)],'reference_review':'pending'}
    (t.RESULTS/'landuse_robust_report.json').write_text(json.dumps(report,indent=2))
    mlflow=t.configure_tracking('segmentation')
    with mlflow.start_run(run_name='landuse_low_resolution_robustness'):
        mlflow.log_params({k:v for k,v in metadata['training_config'].items() if k!='stress_indices'})
        mlflow.log_metrics({'native_validation_miou':best_native,'stress_validation_miou':best_stress,'comparison_miou':comparison['mean_iou'],'stress_comparison_miou':stress_comparison['mean_iou']})
        mlflow.log_artifact(str(path),'model');mlflow.log_artifact(str(t.RESULTS/'landuse_robust_report.json'),'evaluation')
    print('ROBUST_TRAINING_COMPLETE',path.name,'comparison',comparison['mean_iou'],'stress',stress_comparison['mean_iou'],flush=True)


def five_fit(parent_filename, epochs=3, batch=8, resume=False, bare_ground=False):
    """Train five requested groups, optionally adding the supervised Bare ground parent.

    Each output vocabulary has its own versioned source-reference protocol.
    The user's uploaded failure image is never read by this training command.
    """
    import pipeline as registry_io
    taxonomy = BARE_TAXONOMY if bare_ground else FIVE_TAXONOMY
    codes = BARE_CODES if bare_ground else FIVE_CODES
    names = BARE_NAMES if bare_ground else NAMES[:5]
    oem_lut = BARE_OEM if bare_ground else FIVE_OEM
    classes = len(codes)
    prefix = "bare_groups" if bare_ground else "five_groups"
    if epochs < 1 or batch < 1 or parent_filename not in {r['file'] for r in registry_io.read_registry().get('segmentation', [])}:
        raise ValueError('Five-heading training needs a registered OEM parent and positive epochs/batch')
    t.seed_all(); device = t.device_name()
    torch.set_num_threads(4)
    model, parent_meta = t.build_from_checkpoint(t.MODELS / parent_filename, device)
    if parent_meta.get('taxonomy') != 'openearthmap-v1' or parent_meta['class_codes'] != im.CODES:
        raise ValueError('Use the original directly supervised eight-class OEM parent')
    model = five_from_oem(model, bare_ground)
    state = json.loads((ROOT / 'manifest.json').read_text())
    oem = json.loads((im.CACHE / 'manifest.json').read_text())
    if oem['revision'] != parent_meta['dataset_revision'] or len(state['scenes']) != state['expected_scenes']:
        raise ValueError('Source snapshot mismatch or incomplete scene preparation')
    policy = json.loads((ROOT / 'refinement_split.json').read_text())
    if policy['gid_revision'] != state['revision']:
        raise ValueError('Pinned retention source revision changed')
    state, retention = refinement_state(state, policy['retention_scene'])
    parts = im.partitions(oem)
    training = NativeLandUse(state['records'], oem, low_resolution=True, five_groups=True, bare_ground=bare_ground)
    def references(fold, index):
        return [PartialOEM(parts[index], five_groups=True, bare_ground=bare_ground), FiveGID([r for r in state['records'] if r['fold'] == fold])]
    validation = references('val', 1)
    testing = references('test', 2)
    def loader(data, shuffle=False):
        # Windows workers each load CUDA libraries; several persistent validation
        # pools exhausted this laptop's paging file. Single-process decoding is
        # bounded and avoids retaining separate pools for each benchmark view.
        return torch.utils.data.DataLoader(data, batch_size=batch, shuffle=shuffle, num_workers=0,
                                          pin_memory=device.type == 'cuda')
    train_loader = loader(training, True)
    val_loaders = [loader(ds) for ds in validation]
    indices = []
    rng = random.Random(42)
    for ds, offset in [(validation[0], 0), (validation[1], len(validation[0]))]:
        indices.extend(offset+i for i in rng.sample(range(len(ds)), min(96, len(ds))))
    stress_loader = loader(ResolutionStress(torch.utils.data.ConcatDataset(validation), indices))
    def measure():
        sources = [t.seg_confusion(model, dl, device, classes) for dl in val_loaders]
        stress = t.seg_confusion(model, stress_loader, device, classes)
        score = .4 * sources[0]['mean_iou'] + .4 * sources[1]['mean_iou'] + .2 * stress['mean_iou']
        return {'oem': sources[0], 'gid': sources[1], 'stress': stress, 'selection_score': score}
    baseline = measure()
    best = baseline; best_epoch = 0
    best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    counts = np.array([r['counts'][:5] + ([0] if bare_ground else []) for r in state['records'] if r['fold'] == 'train']).sum(0)
    for row in parts[0]:
        for source, target_class in enumerate(oem_lut):
            if target_class != 255:
                counts[target_class] += row['counts'][source]
    if (counts < 1000).any():
        raise ValueError('A requested category lacks training supervision')
    weights = np.sqrt(counts.sum() / counts); weights = np.clip(weights / weights.mean(), .4, 3)
    criterion = im.BalancedLoss(torch.tensor(weights, device=device, dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = t.new_scaler(device.type == 'cuda')
    signature = hashlib.sha256(json.dumps([taxonomy, parent_filename, oem['revision'], state['revision'],
        sorted(state['scenes']), retention, epochs, batch, oem_lut.tolist()]).encode()).hexdigest()
    resume_path = t.MODELS / (prefix + "_resume.pt")
    start = 0; history = []
    if resume and resume_path.exists():
        saved = torch.load(resume_path, map_location='cpu', weights_only=True)
        if saved['signature'] != signature:
            raise ValueError('Five-heading resume protocol mismatch')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']); scaler.load_state_dict(saved['scaler'])
        start, history, best, best_epoch, best_state, baseline = [saved[k] for k in ['epoch', 'history', 'best', 'best_epoch', 'best_state', 'baseline']]
    print(prefix.upper() + '_BASELINE', json.dumps(baseline), 'train', len(training), flush=True)
    for epoch in range(start, epochs):
        loss = t.train_epoch(model, train_loader, optimizer, device, scaler, criterion, seg=True)
        measured = measure()
        if not np.isfinite(loss) or not np.isfinite(measured['selection_score']):
            raise ValueError('Non-finite five-heading training result')
        # The previous protocol lost tree recognition. Do not select another epoch
        # that sacrifices OEM tree IoU for improvements on the coarser GID source.
        tree_retained = measured['oem']['per_class_iou'][4] >= baseline['oem']['per_class_iou'][4] - .03
        if tree_retained and measured['selection_score'] > best['selection_score'] + 1e-4:
            best, best_epoch = measured, epoch + 1
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        scheduler.step()
        history.append({'epoch':epoch+1, 'loss':loss, 'oem_miou':measured['oem']['mean_iou'],
            'gid_miou':measured['gid']['mean_iou'], 'oem_tree_iou':measured['oem']['per_class_iou'][4],
            'stress_miou':measured['stress']['mean_iou'], 'selection_score':measured['selection_score'], 'tree_retained':tree_retained})
        print(prefix.upper() + '_EPOCH', json.dumps(history[-1]), flush=True)
        payload = {'model':model.state_dict(), 'optimizer':optimizer.state_dict(), 'scheduler':scheduler.state_dict(),
            'scaler':scaler.state_dict(), 'signature':signature, 'epoch':epoch+1, 'history':history,
            'best':best, 'best_epoch':best_epoch, 'best_state':best_state, 'baseline':baseline}
        temp = resume_path.with_suffix('.tmp'); torch.save(payload, temp); temp.replace(resume_path)
        t.save_rows(t.RESULTS / (prefix + "_history.csv"), history)
    model.load_state_dict(best_state)
    test_parts = [t.seg_confusion(model, loader(ds), device, classes) for ds in testing]
    test_data = torch.utils.data.ConcatDataset(testing)
    test = t.seg_confusion(model, loader(test_data), device, classes)
    test_stress = t.seg_confusion(model, loader(ResolutionStress(test_data)), device, classes)
    metadata = {k:v for k,v in parent_meta.items() if not k.startswith('test_')}
    metadata.update(taxonomy=taxonomy, class_codes=codes, class_names=names,
        source='OpenEarthMap + GID-15, six requested headings' if bare_ground else 'OpenEarthMap hard canopy + GID-15, five requested headings', updated_from=parent_filename,
        gid_revision=state['revision'], gid_scenes=sorted(state['scenes']), freeze_batch_norm=True, inference_tile=512,
        default_confidence_threshold=0.0, reference_protocol=taxonomy)
    metadata['dataset_fingerprint'] = hashlib.sha256(json.dumps([taxonomy, state['revision'], oem['revision'], sorted(state['scenes'])]).encode()).hexdigest()
    metadata['training_config'] = {'epochs_completed':len(history), 'selected_epoch':best_epoch, 'batch':batch, 'lr':1e-5,
        'train_samples':len(training), 'native_resolution':512, 'freeze_batch_norm':True,
        'retention_scene':retention, 'retention_previously_seen_by_prior_gid_models':True,
        'label_policy':'OEM bare -> Bare ground; canopy -> Trees; rangeland/GID shrub residual ignored; six outputs' if bare_ground else 'OEM canopy -> Trees; bare/rangeland ignored; GID residual ignored; exactly five outputs',
        'selection_rule':'0.4 OEM + 0.4 GID + 0.2 reduced-detail validation IoU, OEM tree IoU drop at most 0.03',
        'low_resolution_augmentation':'50% RGB downsample 128/192/256/384 then upsample; labels unchanged'}
    path = t.record_checkpoint('segmentation', model, metadata, best['selection_score'], deploy=False)
    report = {'checkpoint':path.name, 'protocol':taxonomy, 'meta':metadata, 'baseline_validation':baseline,
        'best_validation':best, 'history':history, 'heldout':test, 'heldout_stress':test_stress,
        'heldout_oem':test_parts[0], 'heldout_gid':test_parts[1],
        'split_sizes':[len(training), sum(map(len, validation)), len(test_data)],
        'limitations':'Versioned reference protocol; not directly comparable to historical scores with other labels. Source locations held out from gradient training; repeated development comparisons, not an independent acceptance test. Canopy is a cover proxy, not proof of forest use. Uploaded user image excluded.'}
    registry = registry_io.read_registry()
    entry = next(row for row in registry['segmentation'] if row['file'] == path.name)
    entry.update(taxonomy=taxonomy, display_name='Six-category land map (experimental)' if bare_ground else 'Five-category land map (experimental)',
                 quality_status='experimental', comparison_miou=test['mean_iou'], resolution_stress_miou=test_stress['mean_iou'])
    registry_io.write_registry(registry)
    report_path = t.RESULTS / (prefix + "_report.json"); report_path.write_text(json.dumps(report, indent=2))
    mlflow = t.configure_tracking('segmentation')
    with mlflow.start_run(run_name='bare_ground_six_headings' if bare_ground else 'five_headings_direct_tree_supervision'):
        mlflow.log_params(metadata['training_config'])
        mlflow.log_metrics({'validation_selection':best['selection_score'], 'comparison_miou':test['mean_iou'],
            'comparison_tree_iou':test['per_class_iou'][4], 'stress_comparison_miou':test_stress['mean_iou']})
        mlflow.log_artifact(str(path), 'model'); mlflow.log_artifact(str(report_path), 'evaluation')
    print(prefix.upper() + '_TRAINING_COMPLETE', path.name, json.dumps(test), flush=True)


def five_evaluate(filename, batch=8, bare_ground=False):
    """Repeat five-heading evaluation without rewriting frozen six-class references."""
    import pipeline as registry_io
    if batch < 1 or filename not in {r['file'] for r in registry_io.read_registry().get('segmentation', [])}:
        raise ValueError('Use a registered five-heading checkpoint and positive batch size')
    device = t.device_name(); torch.set_num_threads(4)
    model, meta = t.build_from_checkpoint(t.MODELS / filename, device)
    taxonomy = BARE_TAXONOMY if bare_ground else FIVE_TAXONOMY
    codes = BARE_CODES if bare_ground else FIVE_CODES
    if meta.get('taxonomy') != taxonomy or meta['class_codes'] != codes:
        raise ValueError('Checkpoint and requested reference protocol differ')
    state = json.loads((ROOT / 'manifest.json').read_text())
    oem = json.loads((im.CACHE / 'manifest.json').read_text())
    if (state['revision'], oem['revision']) != (meta['gid_revision'], meta['dataset_revision']) or not set(meta['gid_scenes']) <= set(state['scenes']):
        raise ValueError('Recorded comparison sources are unavailable')
    parts = im.partitions(oem)
    data = [PartialOEM(parts[2], five_groups=True, bare_ground=bare_ground),
            FiveGID([r for r in state['records'] if r['fold'] == 'test' and r['scene'] in meta['gid_scenes']])]
    def score(ds):
        return t.seg_confusion(model, torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=0), device, len(codes))
    combined = torch.utils.data.ConcatDataset(data)
    report = {'checkpoint':filename, 'protocol':taxonomy, 'dataset_fingerprint':meta['dataset_fingerprint'],
              'samples':len(combined), 'oem':score(data[0]), 'gid':score(data[1]),
              'native':score(combined), 'reduced_detail':score(ResolutionStress(combined)),
              'scope':'Repeated source-location comparison, not a new independent acceptance test'}
    path = t.RESULTS / (Path(filename).stem + ('_bare_evaluation.json' if bare_ground else '_five_evaluation.json'))
    path.write_text(json.dumps(report, indent=2)); print(path, json.dumps(report), flush=True)
    return report


SCENE_ROOT = t.DATA / 'bare_scenes'
SCENE_CLASSES = {12: (5, 'desert'), 31: (0, 'rectangular_farmland'), 13: (4, 'forest'), 21: (1, 'lake')}


def prepare_bare_scenes():
    """Scene labels are weak supervision, never fabricated dense pixel masks."""
    import io
    import pyarrow.parquet as pq
    repo = 'timm/resisc45'
    revision = url_json('https://huggingface.co/api/datasets/' + repo)['sha']
    card = url_json('https://huggingface.co/api/datasets/' + repo)['cardData']
    names = card['dataset_info']['features'][1]['dtype']['class_label']['names']
    if any(names[str(k)] != name for k, (_, name) in SCENE_CLASSES.items()):
        raise ValueError('RESISC scene class definitions changed')
    SCENE_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = SCENE_ROOT / 'manifest.json'
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved['revision'] != revision: raise ValueError('Scene revision changed')
        print('Scene cache ready:', len(saved['records']), flush=True); return saved
    files = url_json(f'https://huggingface.co/api/datasets/{repo}/tree/{revision}/data')
    protection = json.loads((t.DATA/'evaluation/protection.json').read_text())
    protected = set(protection['pixel_fingerprints'])
    records = []
    for split in ['train', 'validation']:
        item = next(x for x in files if Path(x['path']).name.startswith(split+'-'))
        raw = SCENE_ROOT / Path(item['path']).name
        im.fetch(f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{item["path"]}', raw, item['size'])
        table = pq.read_table(raw)
        for label, (group, name) in SCENE_CLASSES.items():
            subset = [r for r in table.to_pylist() if r['label'] == label]
            subset.sort(key=lambda r: hashlib.sha256(('bare-scenes-42:'+r['image_id']).encode()).hexdigest())
            count = (200 if label in [12,31] else 100) if split == 'train' else (40 if label in [12,31] else 20)
            for row in subset[:count]:
                ident = hashlib.sha256(row['image_id'].encode()).hexdigest()[:24]
                image = Image.open(io.BytesIO(row['image']['bytes'])).convert('RGB')
                if t.pixel_fingerprint(image) in protected: raise ValueError('Protected challenge in scene source')
                image.save(SCENE_ROOT/(ident+'.jpg'), quality=95)
                records.append({'id':ident,'source_id':row['image_id'],'source_label':label,'target':group,
                                'scene_class':name,'fold':'train' if split=='train' else 'val'})
        # Only the processed, generated shard in this cache, not source/user data.
        del table
        raw.unlink()
    if len({r['id'] for r in records}) != len(records): raise ValueError('Scene split overlaps')
    state = {'revision':revision,'repo':repo,'records':records,'supervision':'image-level class only; no pixel masks',
             'geography':'Source split retained; geolocation/near-duplicate independence unverified'}
    manifest.write_text(json.dumps(state,indent=2)); print('BARE_SCENES_READY',len(records),flush=True)
    return state


class WeakScenes(torch.utils.data.Dataset):
    def __init__(self, rows, training=False):
        self.rows=rows;self.training=training
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i]
        with Image.open(SCENE_ROOT/(row['id']+'.jpg')) as source:
            image=source.convert('RGB').resize((512,512),Image.Resampling.BILINEAR)
        if self.training:
            if random.random()<.5:image=TF.hflip(image)
            if random.random()<.5:image=TF.vflip(image)
            image=transforms.ColorJitter(.1,.1,.08,.01)(image)
        # Sentinel identifies only a source scene label. It is not a pixel target.
        target=torch.full((512,512),240+row['target'],dtype=torch.long)
        return TF.normalize(TF.to_tensor(image),t.MEAN,t.STD),target


class SceneAndPixelLoss(nn.Module):
    def __init__(self,dense_weights=None,scene_weight=.35):
        super().__init__();self.dense=im.BalancedLoss(torch.ones(6) if dense_weights is None else torch.tensor(dense_weights,dtype=torch.float32))
        self.scene_weight=scene_weight
    def forward(self,scores,target):
        hard=target<6
        loss=self.dense(scores,torch.where(hard,target,255)) if hard.any() else scores.sum()*0
        group=target[:,0,0]-240;weak=(group>=0)&(group<6)
        if weak.any():
            pooled=scores[weak].float().softmax(1).mean((2,3))
            # A scene label supervises pooled class presence, not every pixel.
            loss=loss+self.scene_weight*(-pooled.gather(1,group[weak,None]).clamp_min(1e-7).log()).mean()
        return loss


def weak_scene_accuracy(model,loader,device):
    correct=total=0;model.eval()
    with torch.inference_mode():
        for x,y in loader:
            probs=model(x.to(device)).float().softmax(1).mean((2,3)).cpu()
            correct+=int((probs.argmax(1)==y[:,0,0]-240).sum());total+=len(x)
    return correct/max(total,1)


def weak_scene_replay(meta,count):
    state=json.loads((SCENE_ROOT/'manifest.json').read_text())
    if state['revision']!=meta['scene_revision']:
        raise ValueError('Weak-scene replay source revision changed')
    rows=[r for r in state['records'] if r['fold']=='train']
    validation=WeakScenes([r for r in state['records'] if r['fold']=='val'])
    rng=random.Random(42);selected=[]
    for target in [5,0,4,1]:
        pool=[i for i,row in enumerate(rows) if row['target']==target]
        if pool and len(selected)<count:selected.append(rng.choice(pool))
    remaining=[i for i in range(len(rows)) if i not in selected]
    selected+=rng.sample(remaining,min(max(0,count-len(selected)),len(remaining)))
    return WeakScenes([rows[i] for i in selected],True),validation


def select_water_replay(rows,per_group=512,general=512,seed=42):
    """Select real water positives and cultivated-field negatives from training only."""
    if any(r.get('fold') in ('val','test') for r in rows):raise ValueError('Evaluation rows cannot enter water replay')
    rng=random.Random(seed);chosen=[];counts={}
    for source in ['oem','gid']:
        wi,ci=(6,7) if source=='oem' else (1,0)
        water=[i for i,r in enumerate(rows) if r['source']==source and r['counts'][wi]>=.1*512*512]
        crops=[i for i,r in enumerate(rows) if r['source']==source and r['counts'][wi]<=.01*512*512 and r['counts'][ci]>=.6*512*512]
        for role,pool in [('water',water),('crop_negative',crops)]:
            picked=rng.sample(pool,min(per_group,len(pool)));chosen+=picked;counts[source+'_'+role]=len(picked)
    remaining=[i for i in range(len(rows)) if i not in set(chosen)]
    extra=rng.sample(remaining,min(general,len(remaining)));chosen+=extra;counts['general_replay']=len(extra)
    if not counts.get('oem_water') or not counts.get('gid_water'):raise ValueError('Water supervision missing from a source')
    return chosen,counts


def water_statistics(metrics):
    cm=np.asarray(metrics['confusion'],dtype='float64');tp=cm[1,1]
    precision=float(tp/max(1,cm[:,1].sum()));recall=float(tp/max(1,cm[1].sum()))
    supported=cm.sum(1)>0
    return {'precision':precision,'recall':recall,'f1':2*precision*recall/max(1e-12,precision+recall),
       'crop_as_water_rate':float(cm[0,1]/max(1,cm[0].sum())),
       'supported_mean_iou':float(np.mean([v for i,v in enumerate(metrics['per_class_iou']) if supported[i] and v is not None]))}


def select_surface_replay(rows):
    chosen,counts=select_water_replay(rows,per_group=256,general=256)
    bare=[i for i,r in enumerate(rows) if r['source']=='oem' and r['counts'][1]>=.1*512*512]
    if not bare:raise ValueError('No dense bare-ground supervision')
    # Three draws per original bare tile; augmentation is resampled, labels stay original.
    chosen=[i for i in chosen if i not in set(bare)]+bare*3
    counts.update(bare_unique=len(bare),bare_draws=3*len(bare),unique_images=len(set(chosen)))
    return chosen,counts


def surface_retained_and_improved(baseline,candidate):
    before=baseline['water'];after=candidate['water']
    if any(after[k]<before[k]-.01 for k in ['recall','precision','f1']):return False
    if after['crop_as_water_rate']>before['crop_as_water_rate']+.005:return False
    if candidate['scene_dominant_accuracy']<baseline['scene_dominant_accuracy']-.025:return False
    for source in ['oem','gid']:
        b=baseline[source];a=candidate[source]
        if water_statistics(a)['supported_mean_iou']<water_statistics(b)['supported_mean_iou']-.01:return False
        for i in range(6):
            if b['per_class_iou'][i] is not None and (a['per_class_iou'][i] or 0)<b['per_class_iou'][i]-.02:return False
    b=np.asarray(baseline['oem']['confusion']);a=np.asarray(candidate['oem']['confusion'])
    for actual,predicted in [(0,5),(5,0)]:
        if a[actual,predicted]/max(1,a[actual].sum())>b[actual,predicted]/max(1,b[actual].sum())+.005:return False
    return candidate['oem']['per_class_iou'][5]>=baseline['oem']['per_class_iou'][5]+.01


def water_retained_and_improved(baseline,candidate):
    before=baseline['water'];after=candidate['water']
    if after['recall']<before['recall']+.02 or after['precision']<before['precision']-.015 or after['f1']<before['f1']+.01:
        return False
    if after['crop_as_water_rate']>before['crop_as_water_rate']+.005:return False
    if candidate['scene_dominant_accuracy']<baseline['scene_dominant_accuracy']-.025:return False
    for source in ['oem','gid']:
        b=baseline[source];a=candidate[source]
        if water_statistics(a)['supported_mean_iou']<water_statistics(b)['supported_mean_iou']-.015:return False
        for i in [0,2,3,4,5]:
            if b['per_class_iou'][i] is not None and (a['per_class_iou'][i] or 0)<b['per_class_iou'][i]-.02:return False
    return True


def bare_scene_fit(parent_filename,epochs=2,batch=8,focus_water=False,focus_surface=False):
    """Bounded weak-scene refinement with original dense-label replay."""
    import pipeline as registry_io
    focus_water=focus_water or focus_surface
    prefix="surface_refine" if focus_surface else "water_refine" if focus_water else "bare_scene"
    if epochs<1 or batch<1 or parent_filename not in {r['file'] for r in registry_io.read_registry().get('segmentation',[])}:
        raise ValueError('Use a registered six-heading parent and positive epochs/batch')
    t.seed_all();torch.set_num_threads(4);device=t.device_name()
    model,meta=t.build_from_checkpoint(t.MODELS/parent_filename,device)
    if meta.get('taxonomy')!=BARE_TAXONOMY:raise ValueError('Weak scenes require the supervised six-heading model')
    scenes=json.loads((SCENE_ROOT/'manifest.json').read_text())
    state=json.loads((ROOT/'manifest.json').read_text());oem=json.loads((im.CACHE/'manifest.json').read_text())
    if (state['revision'],oem['revision'])!=(meta['gid_revision'],meta['dataset_revision']):raise ValueError('Dense source revisions changed')
    if not set(meta['gid_scenes'])<=set(state['scenes']):raise ValueError('A parent training scene is missing')
    state=dict(state,records=[r for r in state['records'] if r['scene'] in meta['gid_scenes']])
    state,retention=refinement_state(state,meta['training_config']['retention_scene'])
    native=NativeLandUse(state['records'],oem,low_resolution=True,five_groups=True,bare_ground=True, color_jitter=(.18,.18,.18,.03) if focus_water else None, rotation_degrees=30 if focus_water else 0)
    rng=random.Random(42)
    # Replay equally from the two dense sources; never sample evaluation folds.
    chosen=[]
    for source in ['oem','gid']:
        pool=[i for i,r in enumerate(native.rows) if r['source']==source]
        chosen+=rng.sample(pool,min(768,len(pool)))
    replay_counts={}
    if focus_water:
        chosen,replay_counts=select_water_replay(native.rows)
        if focus_surface:chosen,replay_counts=select_surface_replay(native.rows)
        weak_train,_=weak_scene_replay(meta,160)
    else:
        weak_train=WeakScenes([r for r in scenes['records'] if r['fold']=='train'],True)
    weak_val=WeakScenes([r for r in scenes['records'] if r['fold']=='val'])
    training=torch.utils.data.ConcatDataset([torch.utils.data.Subset(native,chosen),weak_train])
    parts=im.partitions(oem)
    val_parts=[PartialOEM(parts[1],five_groups=True,bare_ground=True),FiveGID([r for r in state['records'] if r['fold']=='val'])]
    def loader(ds,shuffle=False):return torch.utils.data.DataLoader(ds,batch_size=batch,shuffle=shuffle,num_workers=0,pin_memory=device.type=='cuda')
    val_loaders=[loader(d) for d in val_parts];weak_loader=loader(weak_val)
    def measure():
        scores=[t.seg_confusion(model,l,device,6) for l in val_loaders]
        accuracy=weak_scene_accuracy(model,weak_loader,device)
        result={'oem':scores[0],'gid':scores[1],'scene_dominant_accuracy':accuracy,
                'selection_score':.45*scores[0]['mean_iou']+.45*scores[1]['mean_iou']+.1*accuracy}
        if focus_water:
            values=[water_statistics(score) for score in scores]
            result['water']={key:sum(v[key] for v in values)/2 for key in values[0]}
            result['selection_score']=.7*result['water']['supported_mean_iou']+.2*result['water']['f1']+.1*accuracy
            if focus_surface:result['selection_score']=.5*result['water']['supported_mean_iou']+.2*scores[0]['per_class_iou'][5]+.2*result['water']['f1']+.1*accuracy
        return result
    baseline=measure();best=baseline;best_epoch=0
    best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.freeze_batch_norm=True
    weights=[1.,1.,1.,1.,1.,1.] if focus_surface else [1.,1.6,1.,1.,1.,1.] if focus_water else None
    criterion=SceneAndPixelLoss(weights, .15 if focus_water else .35).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=1e-4)
    scaler=t.new_scaler(device.type=='cuda');history=[];validation_history=[]
    print(prefix.upper()+'_BASELINE',json.dumps(baseline),'training',len(training),flush=True)
    for epoch in range(epochs):
        loss=t.train_epoch(model,loader(training,True),optimizer,device,scaler,criterion,seg=True)
        score=measure();validation_history.append(score)
        retained=all(score['oem']['per_class_iou'][i]>=baseline['oem']['per_class_iou'][i]-.03 for i in [4,5]) and all(
            score[source]['mean_iou']>=baseline[source]['mean_iou']-.02 for source in ['oem','gid'])
        if focus_water:retained=water_retained_and_improved(baseline,score)
        if focus_surface:retained=surface_retained_and_improved(baseline,score)
        if not np.isfinite(loss):raise ValueError('Nonfinite scene refinement')
        if retained and score['selection_score']>best['selection_score']+1e-4:
            best=score;best_epoch=epoch+1;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        history.append({'epoch':epoch+1,'loss':loss,'selection_score':score['selection_score'],
                        'scene_dominant_accuracy':score['scene_dominant_accuracy'],'tree_and_bare_retained':retained,'water':score.get('water')})
        t.save_rows(t.RESULTS/(prefix+'_history.csv'),history)
        torch.save({'model':model.state_dict(),'best_model':best_state,'epoch':epoch+1,'parent':parent_filename,
                    'scene_revision':scenes['revision'],'history':history,'best_epoch':best_epoch},t.MODELS/(prefix+'_snapshot.pt'))
        print(prefix.upper()+'_EPOCH',json.dumps(history[-1]),flush=True)
    model.load_state_dict(best_state)
    testing=torch.utils.data.ConcatDataset([PartialOEM(parts[2],five_groups=True,bare_ground=True),FiveGID([r for r in state['records'] if r['fold']=='test'])])
    test=t.seg_confusion(model,loader(testing),device,6)
    stress=t.seg_confusion(model,loader(ResolutionStress(testing)),device,6)
    updated=dict(meta,updated_from=parent_filename,scene_revision=scenes['revision'])
    updated['training_config']={**meta['training_config'],'epochs_completed':len(history),'selected_epoch':best_epoch,
       'stage':'water contrast refinement' if focus_water else 'weak scene refinement','dense_replay_samples':len(chosen),'weak_scene_train_samples':len(weak_train),
       'weak_scene_validation_samples':len(weak_val),'supervision':'real water masks and crop negatives; water CE weight 1.6; weak replay weight 0.15' if focus_water else 'pooled scene class loss 0.35; original dense masks unchanged',
       'selection_rule':'0.45 OEM + 0.45 GID validation IoU + 0.10 scene dominant accuracy; tree/bare OEM IoU drop <=0.03 and source mean drops <=0.02'}
    updated['training_config']['replay_strata']=str(replay_counts)
    if focus_water:updated['training_config']['selection_rule']='Water recall +0.02, F1 +0.01; precision drop <=0.015; crop false-water increase <=0.005; other-class and scene retention'
    if focus_surface:
        updated['training_config'].update(stage='bare-crop-water contrast refinement',
            supervision='Original dense masks, equal CE weights; bare tiles drawn three times with fresh augmentation; water/crop replay; weak replay 0.15',
            selection_rule='OEM bare IoU +0.01; bare/crop confusion increase <=0.005 each way; water precision/recall/F1 drop <=0.01; source/class/scene retention')
    path=t.record_checkpoint('segmentation',model,updated,best['selection_score'],deploy=False)
    result={'checkpoint':path.name,'parent':parent_filename,'meta':updated,'baseline_validation':baseline,'best_validation':best,
            'heldout':test,'heldout_stress':stress,'history':history,'validation_history':validation_history,'scene_split_sizes':[len(weak_train),len(weak_val)],
            'limitations':'Scene labels are not pixel references. Source scene split has unverified geographic independence. Challenge captures remain excluded.'}
    report=t.RESULTS/(prefix+'_report.json');report.write_text(json.dumps(result,indent=2))
    registry=registry_io.read_registry();entry=registry['segmentation'][-1]
    entry.update(taxonomy=BARE_TAXONOMY,display_name='Six-category land map (experimental)',quality_status='experimental',comparison_miou=test['mean_iou'],resolution_stress_miou=stress['mean_iou'])
    registry_io.write_registry(registry)
    mlflow=t.configure_tracking('segmentation')
    with mlflow.start_run(run_name='surface_contrast_refinement' if focus_surface else 'water_contrast_refinement' if focus_water else 'bare_ground_weak_scene_refinement'):
        mlflow.log_params(updated['training_config']);mlflow.log_metrics({'comparison_miou':test['mean_iou'],'stress_miou':stress['mean_iou'],'scene_validation_accuracy':best['scene_dominant_accuracy']})
        if focus_water:mlflow.log_metrics({'water_'+key:value for key,value in best['water'].items()})
        mlflow.log_artifact(str(path),'model');mlflow.log_artifact(str(report),'evaluation')
    print(prefix.upper()+'_TRAINING_COMPLETE',path.name,flush=True)


def calibrate_inference_scales(parent_filename,batch=8,coarse_weight=.5):
    if not np.isfinite(coarse_weight) or not 0<coarse_weight<1:
        raise ValueError('Coarse-scale weight must be finite and between zero and one')
    """Select a fixed two-scale policy using validation only, with source guards."""
    import pipeline as registry_io
    if batch<1 or parent_filename not in {r['file'] for r in registry_io.read_registry().get('segmentation',[])}:
        raise ValueError('Use a registered six-category scene-refined parent')
    torch.set_num_threads(4);device=t.device_name()
    model,meta=t.build_from_checkpoint(t.MODELS/parent_filename,device)
    if meta.get('taxonomy')!=BARE_TAXONOMY or not meta.get('scene_revision') or meta.get('inference_scales'):
        raise ValueError('Scale calibration requires a native six-category scene-refined parent')
    state=json.loads((ROOT/'manifest.json').read_text());oem=json.loads((im.CACHE/'manifest.json').read_text())
    scenes=json.loads((SCENE_ROOT/'manifest.json').read_text())
    if (state['revision'],oem['revision'],scenes['revision'])!=(meta['gid_revision'],meta['dataset_revision'],meta['scene_revision']):
        raise ValueError('Calibration sources changed')
    state=dict(state,records=[r for r in state['records'] if r['scene'] in meta['gid_scenes']])
    state,_=refinement_state(state,meta['training_config']['retention_scene']);parts=im.partitions(oem)
    validation=[PartialOEM(parts[1],five_groups=True,bare_ground=True),FiveGID([r for r in state['records'] if r['fold']=='val'])]
    combined=torch.utils.data.ConcatDataset(validation)
    rng=random.Random(42);indices=rng.sample(range(len(validation[0])),96)+[len(validation[0])+i for i in rng.sample(range(len(validation[1])),96)]
    stress=ResolutionStress(combined,indices)
    weak=WeakScenes([r for r in scenes['records'] if r['fold']=='val'])
    def loader(ds):return torch.utils.data.DataLoader(ds,batch_size=batch,num_workers=0)
    def measure(m):
        scores=[t.seg_confusion(m,loader(ds),device,6) for ds in validation]
        stress_score=t.seg_confusion(m,loader(stress),device,6)
        scene=weak_scene_accuracy(m,loader(weak),device)
        return {'oem':scores[0],'gid':scores[1],'stress':stress_score,'scene_dominant_accuracy':scene,
                'selection_score':.35*scores[0]['mean_iou']+.35*scores[1]['mean_iou']+.2*stress_score['mean_iou']+.1*scene}
    baseline=measure(model);print('SCALE_BASELINE',json.dumps(baseline),flush=True)
    candidate=t.MultiScaleSegmenter(model,(1.0,.5),(1-coarse_weight,coarse_weight)).to(device).eval();measured=measure(candidate)
    retained=all(measured[k]['mean_iou']>=baseline[k]['mean_iou']-.02 for k in ['oem','gid']) and all(
       measured['oem']['per_class_iou'][i]>=baseline['oem']['per_class_iou'][i]-.03 for i in [4,5]) and measured['scene_dominant_accuracy']>=baseline['scene_dominant_accuracy']-.02
    passed=bool(retained and measured['selection_score']>baseline['selection_score']+1e-4)
    report={'parent':parent_filename,'baseline_validation':baseline,'candidate_validation':measured,'selected':passed,
            'inference_scales':[1.0,.5],'inference_scale_weights':[1-coarse_weight,coarse_weight],'validation_stress_indices':indices,'training_performed':False,
            'scope':'Fixed probability-mean policy selected on existing validation only. User/European/desert challenge captures were not selection data. Comparisons remain development diagnostics.'}
    if passed:
        test=torch.utils.data.ConcatDataset([PartialOEM(parts[2],five_groups=True,bare_ground=True),FiveGID([r for r in state['records'] if r['fold']=='test'])])
        heldout=t.seg_confusion(candidate,loader(test),device,6)
        degraded=t.seg_confusion(candidate,loader(ResolutionStress(test)),device,6)
        updated=dict(meta,updated_from=parent_filename,inference_scales=[1.0,.5],inference_scale_weights=[1-coarse_weight,coarse_weight],inference_policy='two-scale-probability-mean-v1')
        path=t.record_checkpoint('segmentation',candidate,updated,measured['selection_score'],deploy=False)
        registry=registry_io.read_registry();entry=next(r for r in registry['segmentation'] if r['file']==path.name)
        entry.update(taxonomy=BARE_TAXONOMY,display_name='Six-category land map (experimental)',quality_status='experimental',comparison_miou=heldout['mean_iou'],resolution_stress_miou=degraded['mean_iou'],metric='validation_selection_score')
        registry_io.write_registry(registry)
        report.update(checkpoint=path.name,meta=updated,heldout=heldout,heldout_stress=degraded)
    target=t.RESULTS/'inference_scales_report.json';target.write_text(json.dumps(report,indent=2))
    mlflow=t.configure_tracking('segmentation')
    with mlflow.start_run(run_name='two_scale_inference_validation'):
        mlflow.set_tag('role','inference_calibration_no_training')
        mlflow.log_params({'parent':parent_filename,'scales':'1.0,0.5','coarse_weight':coarse_weight,'selected':passed})
        mlflow.log_metrics({'baseline_validation_selection':baseline['selection_score'],'candidate_validation_selection':measured['selection_score']})
        mlflow.log_artifact(str(target),'evaluation')
    print('SCALE_CALIBRATION_COMPLETE',json.dumps({'selected':passed,'checkpoint':report.get('checkpoint')}),flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['prepare', 'fine-masks', 'train', 'calibrate', 'robust', 'five', 'five-evaluate', 'bare', 'bare-evaluate', 'bare-scenes-prepare', 'bare-scenes', 'scale-calibrate', 'water-refine', 'surface-refine'])
    parser.add_argument('--epochs', type=int, default=8); parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--train-per-worker', type=int, default=2)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--refine', action='store_true', help='Continue the selected land-use model at native 512-pixel resolution')
    parser.add_argument('--parent', help='Registered checkpoint filename to refine without changing the active dashboard model')
    parser.add_argument('--calibration-images', type=int, default=384)
    parser.add_argument('--coarse-weight',type=float,default=.5)
    args = parser.parse_args()
    if args.action in ('water-refine','surface-refine'):
        if args.resume:parser.error('Continue from a registered candidate with --parent')
        bare_scene_fit(args.parent,args.epochs,args.batch,focus_water=True,focus_surface=args.action=='surface-refine')
    elif args.action == 'scale-calibrate':
        calibrate_inference_scales(args.parent,args.batch,args.coarse_weight)
    elif args.action == 'bare-scenes-prepare':
        prepare_bare_scenes()
    elif args.action == 'bare-scenes':
        if args.resume:
            parser.error('Scene refinement uses registered checkpoint continuation: pass a saved candidate as --parent; --resume is supported by the dense training stages')
        bare_scene_fit(args.parent, args.epochs, args.batch)
    elif args.action == 'bare-evaluate':
        five_evaluate(args.parent, args.batch, bare_ground=True)
    elif args.action == 'bare':
        five_fit(args.parent, args.epochs, args.batch, args.resume, bare_ground=True)
    elif args.action == 'five-evaluate':
        five_evaluate(args.parent, args.batch)
    elif args.action == 'five':
        five_fit(args.parent, args.epochs, args.batch, args.resume)
    elif args.action == 'prepare':
        prepare(args.train_per_worker)
    elif args.action == 'robust':
        robust_fit(args.parent, args.epochs, args.batch, args.resume)
    elif args.action == 'calibrate':
        calibrate(args.parent, args.calibration_images)
    elif args.action == 'fine-masks':
        preserve_fine_masks()
    else:
        fit(args.epochs, args.batch, args.resume, args.patience, args.refine, args.parent)
