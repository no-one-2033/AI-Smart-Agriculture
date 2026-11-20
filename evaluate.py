"""Frozen diagnostic set, honest abstention/area metrics, and research release gates."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
import train as t
import improve as im
import landuse as lu

NAMES = lu.NAMES
ROOT = t.DATA / 'evaluation'
MANIFEST = ROOT / 'manifest.json'
THRESHOLDS = {'mean_iou': .70, 'minimum_main_class_iou': .60,
              'coverage': .80, 'mean_area_error_pp': 10.0}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def load_verified_manifest():
    value = json.loads(MANIFEST.read_text())
    fingerprint = value.pop('fingerprint')
    if canonical_hash(value) != fingerprint:
        raise ValueError('Frozen evaluation manifest changed; create a new version instead')
    value['fingerprint'] = fingerprint
    for row in value['samples']:
        for key in ['image', 'mask']:
            path = t.ROOT / row[key]
            if sha(path) != row[key + '_sha256']:
                raise ValueError(f'Frozen {key} changed: {row["id"]}')
    return value


def freeze():
    if MANIFEST.exists():
        return load_verified_manifest()
    state = json.loads((lu.ROOT / 'manifest.json').read_text())
    oem = json.loads((im.CACHE / 'manifest.json').read_text())
    train, val, test = im.partitions(oem)
    excluded = {r['id'] for r in train + val}
    candidates = []
    for row in test:
        counts = np.zeros(6, dtype=np.int64)
        for source, target in enumerate(lu.OEM_TO_ROOT.tolist(), 1):
            if target != 255:
                counts[target] += row['counts'][source]
        if counts.sum() < 512 * 512 * .3:
            continue
        candidates.append({'id': 'oem:' + row['id'], 'source': 'OpenEarthMap', 'group': row['name'].rsplit('_', 1)[0],
                           'row': row, 'counts': counts, 'cache': im.CACHE})
    rng = random.Random(42); rng.shuffle(candidates)
    selected, used, groups = [], set(), {}
    # Cover supported reference classes, without looking at predictions or model errors.
    for label in [3, 1, 2, 0, 5] * 5:
        eligible = [r for r in candidates if r['id'] not in used and groups.get(r['group'], 0) < 2]
        if not eligible:
            break
        item = max(eligible, key=lambda r: r['counts'][label] / r['counts'].sum())
        selected.append(item); used.add(item['id']); groups[item['group']] = groups.get(item['group'], 0) + 1
        if len(selected) == 24:
            break
    gid_groups = sorted({r['scene'] for r in state['records'] if r['fold'] == 'test'})
    if len(gid_groups) < 2 or len(selected) != 24:
        raise ValueError('Not enough independent source groups to form the diagnostic set')
    for group in gid_groups:
        rows = [r for r in state['records'] if r['fold'] == 'test' and r['scene'] == group]
        rng.shuffle(rows)
        for _ in range(3):
            # Favor a mix of useful labels, not the model's successes or failures.
            row = max(rows, key=lambda r: sum(n > 1000 for n in r['counts']))
            rows.remove(row)
            selected.append({'id': 'gid:' + row['id'], 'source': 'GID-15', 'group': group,
                             'row': row, 'cache': lu.ROOT})
    ROOT.mkdir(parents=True, exist_ok=True)
    samples = []
    for index, item in enumerate(selected):
        row = item['row']
        if item['source'] == 'OpenEarthMap' and row['id'] in excluded:
            raise ValueError('Training or tuning data entered the diagnostic set')
        image = item['cache'] / f'{row["id"]}.jpg'
        original_mask = np.asarray(Image.open(item['cache'] / f'{row["id"]}.png'))
        mask = (np.array([255, 5, 255, 2, 3, 255, 1, 0, 2], dtype='uint8')[original_mask]
                if item['source'] == 'OpenEarthMap' else original_mask)
        target = ROOT / f'{index:02d}_reference.png'
        Image.fromarray(mask).save(target)
        samples.append({'id': item['id'], 'source': item['source'], 'group': item['group'],
                        'image': image.relative_to(t.ROOT).as_posix(), 'mask': target.relative_to(t.ROOT).as_posix(),
                        'image_sha256': sha(image), 'mask_sha256': sha(target), 'reference_review': 'source-provided; pending human review'})
    manifest = {'version': 1, 'purpose': 'locked diagnostic regression set; not a new unseen test set',
                'previously_evaluated': True, 'review_status': 'pending', 'classes': NAMES,
                'protocol': {'tile': 512, 'overlap': 64, 'confidence': .4},
                'source_revisions': {'oem': oem['revision'], 'gid': state['revision']},
                'thresholds': THRESHOLDS, 'samples': samples,
                'unlabeled_challenges': [{'id': 'user-image', 'reference_mask': None, 'scale': None,
                                         'note': 'Never score or train on a model-generated reference.'}]}
    manifest['fingerprint'] = canonical_hash(manifest)
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    return load_verified_manifest()


def measures(truth, prediction, confidence, classes=6, threshold=.4):
    valid = truth != 255
    if not valid.any():
        raise ValueError('No labeled reference pixels')
    if truth.shape != prediction.shape or confidence.shape != truth.shape:
        raise ValueError('Prediction, confidence and reference dimensions must match')
    if ((truth[valid] < 0) | (truth[valid] >= classes)).any():
        raise ValueError('Invalid reference class')
    if not np.isfinite(confidence).all() or ((confidence < 0) | (confidence > 1)).any():
        raise ValueError('Invalid confidence')
    if ((prediction < 0) | (prediction >= classes)).any():
        raise ValueError('Invalid predicted class')
    actual, guessed = truth[valid].astype(int), prediction[valid].astype(int)
    matrix = np.bincount(actual * classes + guessed, minlength=classes**2).reshape(classes, classes)
    accepted = valid & (confidence >= threshold)
    area_error = []
    for label in range(classes):
        area_error.append(float(100 * (((prediction == label) & accepted).sum() - ((truth == label) & valid).sum()) / valid.sum()))
    calibration = []
    for a, b in zip(np.linspace(0, 1, 16)[:-1], np.linspace(0, 1, 16)[1:]):
        choose = valid & (confidence >= a) & ((confidence <= b) if b == 1 else (confidence < b))
        count = int(choose.sum())
        calibration.append({'pixels': count, 'confidence_sum': float(confidence[choose].sum()),
                            'correct': int((prediction[choose] == truth[choose]).sum())})
    return {'confusion': matrix.tolist(), 'reference_pixels': int(valid.sum()), 'accepted_pixels': int(accepted.sum()),
            'accepted_correct': int(((prediction == truth) & accepted).sum()), 'signed_area_error_pp': area_error,
            'calibration_bins': calibration}


def summarize(rows):
    matrix = np.asarray([r['confusion'] for r in rows]).sum(0)
    tp = np.diag(matrix).astype(float); union = matrix.sum(0) + matrix.sum(1) - tp
    iou = np.divide(tp, union, out=np.full(6, np.nan), where=union > 0)
    pixels = sum(r['reference_pixels'] for r in rows); accepted = sum(r['accepted_pixels'] for r in rows)
    ece = 0.
    for i in range(15):
        count = sum(r['calibration_bins'][i]['pixels'] for r in rows)
        if count:
            correct = sum(r['calibration_bins'][i]['correct'] for r in rows)
            confidence = sum(r['calibration_bins'][i]['confidence_sum'] for r in rows)
            ece += abs(correct / count - confidence / count) * count / pixels
    area_mae = np.abs([r['signed_area_error_pp'] for r in rows]).mean(0)
    return {'mean_iou': float(np.nanmean(iou)), 'per_class_iou': {name: None if np.isnan(v) else float(v) for name, v in zip(NAMES, iou)},
            'pixel_accuracy': float(tp.sum() / pixels), 'coverage': accepted / pixels,
            'selective_accuracy': sum(r['accepted_correct'] for r in rows) / accepted if accepted else None,
            'mean_area_error_pp': float(np.abs([r['signed_area_error_pp'] for r in rows]).mean()),
            'main_category_area_mae_pp': {name: float(value) for name, value in zip(NAMES[:5], area_mae[:5])},
            'expected_calibration_error': ece, 'confusion': matrix.tolist()}


def release_gate(report, review_status):
    reasons = []
    if review_status != 'approved':
        reasons.append('Reference annotations have not been independently reviewed')
    if report.get('purpose') != 'prospective-unseen-test':
        reasons.append('Diagnostic data has already influenced development; a new unseen acceptance set is required')
    metrics = report['metrics']
    numbers = [metrics.get(key) for key in ['mean_iou', 'coverage', 'mean_area_error_pp']]
    numbers += [metrics.get('per_class_iou', {}).get(name) for name in NAMES[:5]]
    numbers += [metrics.get('main_category_area_mae_pp', {}).get(name) for name in NAMES[:5]]
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in numbers):
        return {'passed': False, 'reasons': reasons + ['Missing or non-finite acceptance metrics'], 'thresholds_are_provisional': True}
    if metrics['mean_iou'] < THRESHOLDS['mean_iou']:
        reasons.append('Mean IoU below the provisional target')
    if any(metrics['per_class_iou'].get(name) is None or metrics['per_class_iou'][name] < THRESHOLDS['minimum_main_class_iou'] for name in NAMES[:5]):
        reasons.append('At least one main category is missing or below its provisional IoU target')
    if metrics['coverage'] < THRESHOLDS['coverage']:
        reasons.append('Too many labeled pixels are abstained from')
    if metrics['mean_area_error_pp'] > THRESHOLDS['mean_area_error_pp']:
        reasons.append('Category percentage errors exceed the provisional target')
    if max(metrics['main_category_area_mae_pp'].values()) > THRESHOLDS['mean_area_error_pp']:
        reasons.append('At least one main category has excessive area-percentage error')
    return {'passed': not reasons, 'reasons': reasons, 'thresholds_are_provisional': True}


def run(checkpoint=None):
    manifest = load_verified_manifest()
    registry = json.loads((t.MODELS / 'registry.json').read_text())
    if checkpoint is not None and checkpoint not in {entry['file'] for entry in registry.get('segmentation', [])}:
        raise ValueError('Evaluation checkpoint must be a registered segmentation candidate')
    filename = checkpoint or registry['production']['segmentation']
    device = t.device_name(); model, meta = t.build_from_checkpoint(t.MODELS / filename, device)
    if meta.get('taxonomy') != 'hierarchical-landuse-v1':
        raise ValueError('This diagnostic protocol requires the six-heading land-use model')
    protocol = manifest['protocol']
    if protocol != {'tile': 512, 'overlap': 64, 'confidence': .4}:
        raise ValueError('Unsupported evaluation protocol; create a separately validated version')
    rows = []
    for i, sample in enumerate(manifest['samples']):
        image = Image.open(t.ROOT / sample['image']).convert('RGB')
        truth = np.asarray(Image.open(t.ROOT / sample['mask']))
        prediction, confidence = t.segment_large(model, image, device, tile=protocol['tile'], overlap=protocol['overlap'], batch_size=2)
        row = measures(truth, prediction, confidence)
        row.update({key: sample[key] for key in ['id', 'source', 'group']}); rows.append(row)
        overlay, _, _ = t.render_overlay(image, prediction, meta['class_codes'], confidence, .4)
        overlay.save(ROOT / f'{i:02d}_prediction.png')
    report = {'purpose': 'locked-diagnostic', 'checkpoint': filename, 'checkpoint_sha256': sha(t.MODELS / filename),
              'manifest_fingerprint': manifest['fingerprint'], 'metrics': summarize(rows),
              'by_source': {source: summarize([r for r in rows if r['source'] == source]) for source in {r['source'] for r in rows}},
              'samples': rows, 'protocol': manifest['protocol'], 'reference_review': manifest['review_status']}
    report['release_gate'] = release_gate(report, manifest['review_status'])
    t.RESULTS.mkdir(parents=True, exist_ok=True)
    (t.RESULTS / 'diagnostic_evaluation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({key: report[key] for key in ['metrics', 'release_gate']}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['freeze', 'run'])
    parser.add_argument('--checkpoint', help='Evaluate a registered candidate without changing the selected dashboard model')
    args = parser.parse_args()
    if args.action == 'freeze':
        value = freeze(); print('FROZEN', len(value['samples']), value['fingerprint'])
    else:
        run(args.checkpoint)
