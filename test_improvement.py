import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from torch import nn
import train as t
import improve as im
import pipeline as pipeline
import landuse


class ImprovementTests(unittest.TestCase):
    def test_deployment_uses_model_validated_context(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__(); self.head = nn.Sequential(nn.Conv2d(3, 2, 1)); self.inference_tile = 128; self.seen = []
            def forward(self, x):
                self.seen.append(tuple(x.shape[-2:]))
                return self.head(x)
        model = Model()
        mask, confidence = t.segment_large(model, Image.new('RGB', (70, 50)), batch_size=2)
        self.assertEqual(mask.shape, (50, 70))
        self.assertEqual(model.seen, [(128, 128)])
        self.assertTrue(np.isfinite(confidence).all())
    def test_anchor_evaluation_retains_baseline_resolution(self):
        rows = [{'image': Image.new('RGB', (64, 64)), 'mask': Image.new('L', (64, 64), 40)}]
        data = t.SegmentationData(rows, [0], {40: 40}, [40, 80], size=512)
        image, mask = data[0]
        self.assertEqual(tuple(image.shape), (3, 512, 512))
        self.assertEqual(tuple(mask.shape), (512, 512))
        self.assertTrue((mask == 0).all())
    def test_garden_and_forest_are_distinct(self):
        self.assertEqual(int(landuse.GID_TO_ROOT[8]), 0)
        self.assertEqual(int(landuse.GID_TO_ROOT[9]), 4)
        self.assertEqual(int(landuse.GID_TO_ROOT[0]), 255)

    def test_partial_supervision_ignores_ambiguous_canopy(self):
        labels = torch.arange(8).reshape(1, 2, 4)
        fake = torch.utils.data.TensorDataset(torch.zeros(1, 3, 2, 4), labels)
        with patch.object(im, 'OEMData', return_value=fake):
            _, target = landuse.PartialOEM([])[0]
        torch.testing.assert_close(target, torch.tensor([[5, 255, 2, 3], [255, 1, 0, 2]]))

    def test_balanced_loss_supports_main_category_head(self):
        scores = torch.randn(2, 6, 8, 8, requires_grad=True)
        target = torch.randint(0, 6, (2, 8, 8)); target[:, :2] = 255
        loss = im.BalancedLoss(torch.ones(6))(scores, target)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue((scores.grad[:, :, :2] == 0).all())
    def test_explicit_oem_mask_conversion(self):
        image = Image.fromarray(np.arange(9, dtype='uint8').reshape(3, 3))
        import io
        blob, shape = pipeline.normalized_mask(image, 'oem')
        self.assertEqual(shape, (3, 3))
        np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(blob))).ravel(), [0, 60, 30, 120, 110, 10, 80, 40, 50])
    def test_hierarchy_conserves_probability(self):
        labels = sum(t.HIERARCHY.values(), [])
        self.assertEqual(len(labels), len(set(labels)))
        rows = [{'class': name, 'probability': .1} for name in labels]
        groups = {r['category']: r['probability'] for r in t.grouped_probabilities(rows)}
        self.assertAlmostEqual(sum(groups.values()), 1)
        self.assertAlmostEqual(groups['Agriculture'], .4)

    def test_cover_keeps_other_separate(self):
        groups = {r['category']: r['pixels'] for r in t.grouped_cover([
            {'land_type': 'Cropland', 'pixels': 20}, {'land_type': 'Grassland', 'pixels': 10},
            {'land_type': 'Developed space', 'pixels': 5}, {'land_type': 'Roads', 'pixels': 5}])}
        self.assertEqual(groups['Agriculture'], 20)
        self.assertEqual(groups['Other'], 10)
        self.assertEqual(groups['Urban'], 5)

    def test_oem_names_and_main_groups(self):
        rows = t.percentages(np.array([[0, 1, 2]], dtype='uint8'), [30, 40, 50], taxonomy='openearthmap-v1')
        self.assertEqual({row['land_type'] for row in rows}, {'Rangeland', 'Agriculture land', 'Buildings'})
        main = {row['category']: row['pixels'] for row in t.grouped_cover(rows)}
        self.assertEqual((main['Other'], main['Agriculture'], main['Urban']), (1, 1, 1))

    def test_small_image_real_context(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__(); self.head = nn.Sequential(nn.Conv2d(3, 2, 1)); self.seen = []
            def forward(self, x):
                self.seen.extend(x.detach().cpu())
                return torch.cat([x[:, :1] * 0 + 2, x[:, :1] * 0], 1)
        model = Model()
        image = Image.fromarray(np.random.default_rng(1).integers(0, 255, (151, 235, 3), dtype='uint8'))
        mask, conf = t.segment_large(model, image, tile=256, batch_size=2)
        self.assertEqual(mask.shape, (151, 235))
        self.assertTrue(np.isfinite(conf).all())
        self.assertTrue(all(not torch.equal(x[:, -1], x[:, -2]) for x in model.seen))

    def test_balanced_loss_ignores_unknown(self):
        scores = torch.randn(2, 8, 16, 16, requires_grad=True)
        target = torch.randint(0, 8, (2, 16, 16)); target[:, :3] = 255
        loss = im.BalancedLoss(torch.ones(8))(scores, target)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue((scores.grad[:, :, :3] == 0).all())

    def test_group_holdout(self):
        state = {'records': [{'id': str(i), 'name': name, 'source_split': split} for i, (name, split) in enumerate([
            ('train_1', 'train'), ('cityA_1', 'val'), ('cityA_2', 'val'), ('cityB_1', 'val'), ('cityC_1', 'val')])]}
        train, val, test = im.partitions(state)
        self.assertFalse({r['name'].rsplit('_', 1)[0] for r in val} & {r['name'].rsplit('_', 1)[0] for r in test})
        self.assertEqual(len(train) + len(val) + len(test), 5)
        self.assertFalse({r['name'].rsplit('_', 1)[0] for r in train} & {r['name'].rsplit('_', 1)[0] for r in val + test})

    def test_aligned_crops_and_ignore_encoding(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(im, 'CACHE', Path(directory)):
            Image.new('RGB', (512, 512), 'green').save(Path(directory) / 'one.jpg')
            Image.new('L', (512, 512), 7).save(Path(directory) / 'one.png')
            x, y = im.OEMData([{'id': 'one'}], True)[0]
            self.assertEqual(tuple(x.shape), (3, 256, 256)); self.assertTrue((y == 6).all())


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
