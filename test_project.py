import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import TensorDataset

import train as t
import pipeline as p


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.patches = [patch.object(t, k, self.root / v) for k, v in
                        [('ROOT', ''), ('DATA', 'data'), ('MODELS', 'models'), ('RESULTS', 'results')]]
        self.patches += [patch.object(p, 'CURATED', self.root / 'data/curated'),
                         patch.object(p, 'MANIFEST', self.root / 'data/curated/manifest.jsonl')]
        for item in self.patches:
            item.start()
        t.RESULTS.mkdir()
        self.image = Image.fromarray(np.random.default_rng(42).integers(0, 255, (40, 48, 3), dtype='uint8'))

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def test_dedup_and_conflicting_class(self):
        item = {'image': self.image, 'label': 'Forest'}
        self.assertEqual(p.ingest_items([item, item], 'classification', 'fixture')['duplicates'], 1)
        with self.assertRaises(ValueError):
            p.ingest_items([dict(item, label='Water')], 'classification', 'fixture')

    def test_conflicting_segmentation_mask(self):
        item = {'image': self.image, 'mask': Image.new('L', self.image.size, 10)}
        p.ingest_items([item], 'segmentation', 'fixture')
        with self.assertRaises(ValueError):
            p.ingest_items([dict(item, mask=Image.new('L', self.image.size, 80))], 'segmentation', 'fixture')

    def test_bad_masks_and_dimensions(self):
        for mask in [Image.new('RGB', self.image.size), Image.new('L', (32, 32), 10),
                     Image.new('L', self.image.size, 250), Image.new('L', self.image.size, 0)]:
            with self.assertRaises(ValueError):
                p.ingest_items([{'image': self.image, 'mask': mask}], 'segmentation', 'fixture')

    def test_local_zip_and_empty(self):
        archive = self.root / 'input.zip'
        content = io.BytesIO()
        self.image.save(content, format='PNG')
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('dataset/Forest/a.png', content.getvalue())
        self.assertEqual(p.ingest_local(archive, 'classification')['added'], 1)
        empty = self.root / 'empty'
        empty.mkdir()
        with self.assertRaises(ValueError):
            p.ingest_local(empty, 'segmentation')

    def test_unsafe_zip(self):
        archive = self.root / 'unsafe.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('../escape.txt', 'bad')
        with self.assertRaises(ValueError):
            p.safe_extract(archive, self.root / 'extracted')

    def test_huggingface_adapter_mocked(self):
        class Rows(list):
            features = {'label': type('Labels', (), {'names': ['Forest', 'Water']})()}
        rows = Rows([{'image': self.image, 'label': 0}])
        with patch('datasets.load_dataset', return_value=rows):
            report = p.ingest_hf('fixture/remote', 'train', 'classification', 'image', 'label', 'mask', 'raw', 1)
        self.assertEqual(report['added'], 1)
        self.assertEqual(p.manifest_rows()[0]['label'], 'Forest')

    def test_kaggle_adapter_mocked(self):
        folder = self.root / 'kaggle/Forest'
        folder.mkdir(parents=True)
        self.image.save(folder / 'a.png')
        with patch('kagglehub.dataset_download', return_value=str(folder.parent)):
            report = p.ingest_kaggle('fixture/dataset', 'classification', 'raw', 1)
        self.assertEqual(report['source'], 'kaggle:fixture/dataset')
        self.assertEqual(report['added'], 1)

    def test_replay_and_stable_splits(self):
        replay = p.choose_replay([2, 4, 6, 8], 3, 42)
        self.assertEqual(replay, p.choose_replay([2, 4, 6, 8], 3, 42))
        self.assertEqual(len(set(replay)), 3)
        self.assertTrue(set(replay) <= {2, 4, 6, 8})
        self.assertEqual(p.choose_replay([], 8, 42), [])
        a = t.split_indices(np.tile(np.arange(3), 30))
        b = t.split_indices(np.tile(np.arange(3), 30))
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        self.assertFalse(set(a['train']) & set(a['test']))

    def test_checkpoint_roundtrip_and_rollback(self):
        model = t.ResNet18Classifier(2)
        meta = {'task': 'classification', 'class_names': ['Forest', 'Water']}
        first = t.record_checkpoint('classification', model, meta, .1, deploy=False)
        second = t.record_checkpoint('classification', model, meta, .2, deploy=False)
        self.assertNotEqual(first, second)
        self.assertNotIn('classification', p.read_registry().get('production', {}))
        loaded, metadata = t.build_from_checkpoint(first)
        self.assertEqual(metadata, meta)
        for key in model.state_dict():
            self.assertTrue(torch.equal(model.state_dict()[key], loaded.state_dict()[key]))
        p.promote('classification', first.name)
        p.promote('classification', second.name)
        p.promote('classification', first.name)
        self.assertEqual(p.active('classification'), first.name)

    def test_overlay_percentages_and_tiling(self):
        class Constant(nn.Module):
            def __init__(self):
                super().__init__()
                self.head = nn.Sequential(nn.Conv2d(3, 2, 1))
            def forward(self, x):
                return torch.cat([torch.ones_like(x[:, :1]) * 4, torch.zeros_like(x[:, :1])], 1)
        image = self.image.resize((131, 93))
        mask, conf = t.segment_large(Constant(), image, tile=64, overlap=16, batch_size=2)
        self.assertEqual(mask.shape, (93, 131))
        self.assertTrue((mask == 0).all())
        self.assertTrue(np.isfinite(conf).all())
        overlay, colors, valid = t.render_overlay(image, mask, [10, 80], conf, 1)
        self.assertTrue((np.asarray(colors) == (116, 123, 137)).all())
        stats = t.percentages(mask, [10, 80], valid)
        self.assertEqual(sum(r['pixels'] for r in stats), mask.size)
        self.assertEqual(stats[0]['land_type'], 'Uncertain')
        with self.assertRaises(ValueError):
            t.segment_large(Constant(), image, tile=64, overlap=64)

    def test_mask_encoding_requires_explicit_semantics(self):
        with self.assertRaises(ValueError):
            t.detect_mask_mapping([1, 2, 3])
        self.assertEqual(t.detect_mask_mapping([1, 2], 'indexed')[0], {1: 10, 2: 20})

    def test_incremental_training_and_replay(self):
        # Exercise the update orchestration with an actual optimizer and tiny neural net.
        model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 2))
        initial = {k: v.clone() for k, v in model.state_dict().items()}
        meta = {'task': 'classification', 'class_names': ['Forest', 'Water']}
        t.MODELS.mkdir()
        (t.MODELS / 'base.pt').touch()
        p.write_registry({'classification': [{'file': 'base.pt'}], 'production': {'classification': 'base.pt'}})
        records = [{'id': f'fresh{i}', 'task': 'classification', 'split': 'train'} for i in range(8)]
        def build(*args, **kwargs):
            candidate = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 2))
            candidate.load_state_dict(initial)
            return candidate.to(kwargs.get('device', 'cpu')), dict(meta)
        def dataset(*args, **kwargs):
            ids = args[1] if len(args) > 1 and isinstance(args[1], list) and (not args[1] or isinstance(args[1][0], int)) else args[0]
            return TensorDataset(torch.ones(len(ids), 3, 8, 8), torch.zeros(len(ids), dtype=torch.long))
        captured = {}
        def save(kind, candidate, metadata, score, deploy):
            captured.update(weights=candidate.state_dict(), meta=metadata, deploy=deploy)
            return t.MODELS / 'candidate.pt'
        with patch.object(p, 'manifest_rows', return_value=records), patch.object(t, 'device_name', return_value=torch.device('cpu')), \
             patch.object(t, 'build_from_checkpoint', side_effect=build), \
             patch.object(t, 'get_classification_data', return_value=(list(range(20)), None, {'train': list(range(10)), 'val': [10, 11]}, meta['class_names'])), \
             patch.object(t, 'ClassificationData', side_effect=dataset), patch.object(p, 'CuratedClassification', side_effect=lambda rows, *a, **k: dataset(rows)), \
             patch.object(t, 'record_checkpoint', side_effect=save), patch.object(p, 'run_mlflow'):
            report = p.update_model('classification', 1, .001, 4, 4, 2, .01, 8, False)
        self.assertEqual(report['replay_records'], 4)
        self.assertFalse(captured['deploy'])
        self.assertTrue(any(not torch.equal(initial[k], captured['weights'][k]) for k in initial))
        self.assertEqual(len(captured['meta']['trained_curated_ids']), 8)
        self.assertEqual(p.active('classification'), 'base.pt')

    def test_segmentation_incremental_training(self):
        model = nn.Conv2d(3, 2, 1)
        initial = {k: v.clone() for k, v in model.state_dict().items()}
        meta = {'task': 'segmentation', 'class_codes': [10, 80], 'class_names': ['Trees', 'Water']}
        t.MODELS.mkdir()
        (t.MODELS / 'base.pt').touch()
        p.write_registry({'segmentation': [{'file': 'base.pt'}], 'production': {'segmentation': 'base.pt'}})
        Image.new('L', (40, 40), 10).save(self.root / 'mask.png')
        records = [{'id': f'new{i}', 'task': 'segmentation', 'split': 'train', 'mask': 'mask.png'} for i in range(8)]
        def build(*args, **kwargs):
            candidate = nn.Conv2d(3, 2, 1)
            candidate.load_state_dict(initial)
            return candidate, dict(meta)
        def dataset(rows):
            return TensorDataset(torch.ones(len(rows), 3, 8, 8), torch.zeros(len(rows), 8, 8, dtype=torch.long))
        captured = {}
        def save(kind, candidate, metadata, score, deploy):
            captured.update(weights=candidate.state_dict(), meta=metadata, deploy=deploy)
            return t.MODELS / 'candidate.pt'
        with patch.object(p, 'manifest_rows', return_value=records), patch.object(t, 'device_name', return_value=torch.device('cpu')), \
             patch.object(t, 'build_from_checkpoint', side_effect=build), \
             patch.object(t, 'get_segmentation_data', return_value=(list(range(20)), {'train': list(range(10)), 'val': [10, 11]}, {10: 10, 80: 80}, [10, 80], 'raw')), \
             patch.object(t, 'SegmentationData', side_effect=lambda ds, ids, *a, **k: dataset(ids)), \
             patch.object(p, 'CuratedSegmentation', side_effect=lambda rows, *a, **k: dataset(rows)), \
             patch.object(t, 'record_checkpoint', side_effect=save), patch.object(p, 'run_mlflow'):
            report = p.update_model('segmentation', 1, .001, 4, 4, 2, .01, 8, False)
        self.assertEqual(report['replay_records'], 4)
        self.assertTrue(any(not torch.equal(initial[k], captured['weights'][k]) for k in initial))
        self.assertFalse(report['auto_promoted'])
        self.assertEqual(p.active('segmentation'), 'base.pt')


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
