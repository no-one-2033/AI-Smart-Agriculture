"""Broader, resumable OpenEarthMap training; source shards are processed one at a time."""
import argparse
import concurrent.futures
import hashlib
import io
import json
import random
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms
from torchvision.transforms import functional as TF
import train as t

REPO = 'EVER-Z/open_earth_map'
CACHE = t.DATA / 'openearthmap'
# Source IDs follow the OpenEarthMap benchmark, not ESA WorldCover indices.
CODES = [60, 30, 120, 110, 10, 80, 40, 50]
NAMES = [t.OEM_NAMES[code] for code in CODES]


def fetch(url, target, size):
    if target.exists() and target.stat().st_size == size:
        return
    partial = target.with_suffix('.part')
    with partial.open('wb') as f:
        f.truncate(size)
    chunk = 8 * 1024**2
    def block(start):
        end = min(size, start + chunk) - 1
        for attempt in range(5):
            try:
                req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}'})
                with urllib.request.urlopen(req, timeout=90) as response:
                    data = response.read()
                if len(data) != end - start + 1:
                    raise ValueError('Incomplete range response')
                with partial.open('r+b') as f:
                    f.seek(start)
                    f.write(data)
                return
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(block, range(0, size, chunk)))
    partial.replace(target)


def prepare():
    import pyarrow.parquet as pq
    CACHE.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f'https://huggingface.co/api/datasets/{REPO}') as response:
        info = json.load(response)
    revision = info['sha']
    with urllib.request.urlopen(f'https://huggingface.co/api/datasets/{REPO}/tree/{revision}/data') as response:
        files = json.load(response)
    manifest = CACHE / 'manifest.json'
    state = json.loads(manifest.read_text()) if manifest.exists() else {'revision': revision, 'completed': [], 'records': []}
    if state['revision'] != revision:
        raise RuntimeError('Dataset revision changed; review before mixing snapshots')
    files = sorted([item for item in files if item['path'].endswith('.parquet') and item['path'] not in state['completed']],
                   key=lambda item: (not Path(item['path']).name.startswith('val-'), item['path']))
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=3)
    def download(item):
        name, size = item['path'], item['size']
        print('Downloading', name, size, flush=True)
        fetch(f'https://huggingface.co/datasets/{REPO}/resolve/{revision}/{name}?download=true', CACHE / Path(name).name, size)
    pending = {i: pool.submit(download, item) for i, item in enumerate(files[:3])}
    for index, item in enumerate(files):
        name, size = item['path'], item.get('size', 0)
        if not name.endswith('.parquet') or name in state['completed']:
            continue
        target = CACHE / Path(name).name
        pending.pop(index).result()
        if index + 3 < len(files):
            pending[index + 3] = pool.submit(download, files[index + 3])
        source_split = 'train' if Path(name).name.startswith('train-') else 'val'
        records = []
        for batch in pq.ParquetFile(target).iter_batches(batch_size=8):
            for row in batch.to_pylist():
                ident = hashlib.sha256(row['image_name'].encode()).hexdigest()[:24]
                image = Image.open(io.BytesIO(row['image']['bytes'])).convert('RGB')
                mask = Image.open(io.BytesIO(row['mask']['bytes']))
                a = np.asarray(mask)
                if a.ndim != 2 or image.size != mask.size or not set(map(int, np.unique(a))) <= set(range(9)):
                    raise ValueError(f'Unexpected OEM mask encoding or dimensions: {row["image_name"]}')
                # Cache at 512 pixels: keep useful spatial detail without keeping 6.3GB of source shards.
                image = image.resize((512, 512), Image.Resampling.BILINEAR)
                mask = mask.resize((512, 512), Image.Resampling.NEAREST)
                image.save(CACHE / f'{ident}.jpg', quality=95)
                mask.save(CACHE / f'{ident}.png')
                counts = np.bincount(np.asarray(mask).ravel(), minlength=9).tolist()
                records.append({'id': ident, 'name': row['image_name'], 'source_split': source_split, 'counts': counts})
        state['records'].extend(records)
        state['completed'].append(name)
        temp = manifest.with_suffix('.tmp')
        temp.write_text(json.dumps(state))
        temp.replace(manifest)
        target.unlink()  # Only this generated, processed source shard; cached images/masks remain.
        print('Cached', len(state['records']), 'images;', len(state['completed']), 'shards', flush=True)
    pool.shutdown()
    print('DATA_READY', len(state['records']), flush=True)
    return state


class OEMData(torch.utils.data.Dataset):
    def __init__(self, rows, training=False):
        self.rows, self.training = rows, training
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        ident = self.rows[i]['id']
        with Image.open(CACHE / f'{ident}.jpg') as im, Image.open(CACHE / f'{ident}.png') as ma:
            image, mask = im.copy(), ma.copy()
        if self.training:
            crop = transforms.RandomResizedCrop.get_params(image, (.25, 1.0), (.85, 1.15))
            image = TF.resized_crop(image, *crop, (256, 256), TF.InterpolationMode.BILINEAR)
            mask = TF.resized_crop(mask, *crop, (256, 256), TF.InterpolationMode.NEAREST)
            if random.random() < .5:
                image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
            if random.random() < .5:
                image, mask = ImageOps.flip(image), ImageOps.flip(mask)
            image = transforms.ColorJitter(.15, .15, .1, .02)(image)
        target = np.asarray(mask, dtype='int64').copy() - 1
        target[target < 0] = 255
        return TF.normalize(TF.to_tensor(image), t.MEAN, t.STD), torch.from_numpy(target)


class BalancedLoss(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.register_buffer('weights', weights)
    def forward(self, scores, target):
        ce = F.cross_entropy(scores, target, weight=self.weights, ignore_index=255)
        valid = target != 255
        classes = scores.shape[1]
        onehot = F.one_hot(target.clamp(0, classes - 1), classes).permute(0, 3, 1, 2).float() * valid[:, None]
        probs = scores.float().softmax(1) * valid[:, None]
        dice = (2 * (probs * onehot).sum((0, 2, 3)) + 1) / (probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3)) + 1)
        return ce + .4 * (1 - dice.mean())


def partitions(state):
    rows = state['records']
    # The source's image-level split shares locations. Repartition by named location.
    groups = sorted({r['name'].rsplit('_', 1)[0] for r in rows})
    random.Random(42).shuffle(groups)
    amount = max(1, round(len(groups) * .15))
    test_groups, val_groups = set(groups[:amount]), set(groups[amount:2 * amount])
    train = [r for r in rows if r['name'].rsplit('_', 1)[0] not in test_groups | val_groups]
    val = [r for r in rows if r['name'].rsplit('_', 1)[0] in val_groups]
    test = [r for r in rows if r['name'].rsplit('_', 1)[0] in test_groups]
    if not train or not val or not test:
        raise ValueError('Empty split; inspect location names before training')
    return train, val, test


def get_incremental_data(expected_revision):
    state = json.loads((CACHE / 'manifest.json').read_text())
    if state['revision'] != expected_revision:
        raise RuntimeError('OEM revision differs from checkpoint')
    train, val, test = partitions(state)
    rows = train + val + test
    class Raw(torch.utils.data.Dataset):
        _fingerprint = state['revision']
        def __len__(self):
            return len(rows)
        def __getitem__(self, i):
            ident = rows[i]['id']
            with Image.open(CACHE / f'{ident}.jpg') as image, Image.open(CACHE / f'{ident}.png') as mask:
                return {'image': image.copy(), 'mask': mask.copy()}
    n, v = len(train), len(val)
    return Raw(), {'train': list(range(n)), 'val': list(range(n, n + v)), 'test': list(range(n + v, len(rows)))}, dict(enumerate(CODES, 1)), CODES, 'OpenEarthMap 1-8 (explicit)'


def fit(epochs=30, batch=8, resume=False, workers=4):
    t.seed_all()
    state = json.loads((CACHE / 'manifest.json').read_text())
    if len(state['records']) != 3500 or len(state['completed']) != 13:
        raise RuntimeError('This revision requires all 3500 labeled images and 13 source shards; finish preparation first')
    train, val, test = partitions(state)
    split_report = {'revision': state['revision'], 'train': [r['name'] for r in train], 'val': [r['name'] for r in val], 'test': [r['name'] for r in test]}
    (t.RESULTS / 'oem_splits.json').write_text(json.dumps(split_report))
    print('OEM splits:', len(train), len(val), len(test), flush=True)
    device = t.device_name()
    model = t.ResNet18UNet(8, pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = t.new_scaler(device.type == 'cuda')
    counts = np.asarray([r['counts'][1:] for r in train]).sum(0)
    weights = np.sqrt(counts.sum() / np.maximum(counts, 1))
    weights = np.clip(weights / weights.mean(), .4, 3)
    criterion = BalancedLoss(torch.tensor(weights, dtype=torch.float32, device=device))
    loaders = [torch.utils.data.DataLoader(OEMData(rows, k == 0), batch_size=batch, shuffle=k == 0,
               num_workers=workers if k == 0 else min(workers, 2), pin_memory=device.type == 'cuda',
               persistent_workers=workers > 0) for k, rows in enumerate([train, val, test])]
    last, bestfile = t.MODELS / 'oem_resume.pt', t.MODELS / 'oem_best.pt'
    start, best, stale, history, best_state = 0, -1., 0, [], None
    if resume and last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=True)
        if saved['revision'] != state['revision']:
            raise RuntimeError('Resume dataset mismatch')
        model.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']); scaler.load_state_dict(saved['scaler'])
        start, best, stale, history = saved['epoch'], saved['best'], saved['stale'], saved['history']
        best_state = saved.get('best_model')
        if best_state is None:
            best_state = torch.load(bestfile, map_location='cpu', weights_only=True)['model']
    for epoch in range(start, epochs):
        loss = t.train_epoch(model, loaders[0], opt, device, scaler, criterion, seg=True)
        score = t.seg_confusion(model, loaders[1], device, 8)
        if not np.isfinite(loss) or not np.isfinite(score['mean_iou']):
            raise RuntimeError('Non-finite training/validation result')
        scheduler.step()
        history.append({'epoch': epoch + 1, 'loss': loss, 'val_mean_iou': score['mean_iou']})
        print('OEM epoch', epoch + 1, 'loss', round(loss, 4), 'val_mIoU', round(score['mean_iou'], 4), flush=True)
        payload = {'model': model.state_dict(), 'optimizer': opt.state_dict(), 'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(), 'epoch': epoch + 1, 'best': max(best, score['mean_iou']), 'stale': 0 if score['mean_iou'] > best else stale + 1, 'history': history, 'revision': state['revision']}
        if score['mean_iou'] > best:
            best, stale = score['mean_iou'], 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_temp = bestfile.with_suffix('.tmp'); torch.save({'model': best_state}, best_temp); best_temp.replace(bestfile)
        else:
            stale += 1
        payload['best_model'] = best_state
        temp = last.with_suffix('.tmp'); torch.save(payload, temp); temp.replace(last)
        t.save_rows(t.RESULTS / 'oem_history.csv', history)
        if stale >= 8:
            break
    model.load_state_dict(best_state)
    score = t.seg_confusion(model, loaders[2], device, 8)
    meta = {'task': 'segmentation', 'arch': 'resnet18_unet', 'source': REPO, 'dataset_revision': state['revision'], 'taxonomy': 'openearthmap-v1', 'class_codes': CODES, 'class_names': NAMES, 'image_size': 256, 'mean': t.MEAN, 'std': t.STD, 'test_miou': score['mean_iou'], 'training_config': {'epochs_completed': len(history), 'batch': batch, 'lr': 2e-4, 'train_samples': len(train), 'balanced_ce_plus_dice': True}}
    path = t.record_checkpoint('segmentation', model, meta, best, deploy=False)
    mlflow = t.configure_tracking('segmentation')
    with mlflow.start_run(run_name='oem_broader_training'):
        mlflow.log_params(meta['training_config']); mlflow.log_metric('validation_miou', best)
        mlflow.log_metric('heldout_miou', score['mean_iou']); mlflow.log_artifact(str(path), 'model')
    (t.RESULTS / 'oem_report.json').write_text(json.dumps({'checkpoint': path.name, 'meta': meta, 'heldout': score, 'best_validation_miou': best}, indent=2))
    print('OEM_TRAINING_COMPLETE', path.name, score['mean_iou'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'train', 'all'])
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.action in ['prepare', 'all']:
        prepare()
    if args.action in ['train', 'all']:
        fit(args.epochs, args.batch, args.resume, args.workers)
