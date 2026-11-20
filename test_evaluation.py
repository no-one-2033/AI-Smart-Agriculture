import unittest
import numpy as np
import evaluate as e


class EvaluationTests(unittest.TestCase):
    def test_perfect_predictions_and_percentage_accounting(self):
        truth = np.array([[0, 1, 2], [3, 4, 5]], dtype='uint8')
        row = e.measures(truth, truth, np.ones_like(truth, dtype=float))
        report = e.summarize([row])
        self.assertEqual(report['mean_iou'], 1)
        self.assertEqual(report['coverage'], 1)
        self.assertEqual(report['mean_area_error_pp'], 0)
        self.assertEqual(report['expected_calibration_error'], 0)

    def test_abstention_is_not_hidden_from_area_errors(self):
        truth = np.zeros((2, 2), dtype='uint8')
        row = e.measures(truth, truth, np.zeros((2, 2)))
        self.assertEqual(row['signed_area_error_pp'][0], -100)
        report = e.summarize([row])
        self.assertEqual(report['coverage'], 0)
        self.assertIsNone(report['selective_accuracy'])

    def test_unknown_reference_pixels_are_excluded(self):
        truth = np.array([[0, 255]], dtype='uint8')
        row = e.measures(truth, np.array([[0, 1]]), np.ones((1, 2)))
        self.assertEqual(row['reference_pixels'], 1)
        self.assertEqual(sum(map(sum, row['confusion'])), 1)
        self.assertEqual(row['signed_area_error_pp'][1], 0)

    def test_reviewed_diagnostics_still_cannot_release(self):
        metrics = e.summarize([e.measures(np.arange(6).reshape(2, 3), np.arange(6).reshape(2, 3), np.ones((2, 3)))])
        gate = e.release_gate({'purpose': 'locked-diagnostic', 'metrics': metrics}, 'approved')
        self.assertFalse(gate['passed'])

    def test_nonfinite_metrics_fail_closed(self):
        metrics = e.summarize([e.measures(np.arange(6).reshape(2, 3), np.arange(6).reshape(2, 3), np.ones((2, 3)))])
        metrics['mean_iou'] = float('nan')
        self.assertFalse(e.release_gate({'purpose': 'prospective-unseen-test', 'metrics': metrics}, 'approved')['passed'])

    def test_reference_shape_and_invalid_codes_are_rejected(self):
        with self.assertRaises(ValueError):
            e.measures(np.zeros((2, 2)), np.zeros((1, 2)), np.ones((1, 2)))
        with self.assertRaises(ValueError):
            e.measures(np.array([[17]]), np.array([[0]]), np.ones((1, 1)))


class ProtectionTests(unittest.TestCase):
    def test_reencoded_review_image_is_rejected_and_metadata_tampering_fails(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from PIL import Image
        import pipeline as p
        import train as t
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'data'
            review = data / 'evaluation'
            review.mkdir(parents=True)
            manifest = {'version': 1}
            fingerprint = e.canonical_hash(manifest)
            (review / 'manifest.json').write_text(json.dumps(dict(manifest, fingerprint=fingerprint)))
            image = Image.new('RGB', (32, 32), 'green')
            encoded = root / 'reencoded.png'
            image.save(encoded, compress_level=0)
            protection = {'manifest_fingerprint': fingerprint, 'pixel_fingerprints': [t.pixel_fingerprint(image)]}
            (review / 'protection.json').write_text(json.dumps(dict(protection, fingerprint=e.canonical_hash(protection))))
            curated = data / 'curated'
            with patch.object(t, 'DATA', data), patch.object(t, 'ROOT', root), patch.object(t, 'MODELS', root/'models'), patch.object(t, 'RESULTS', root/'results'), patch.object(p, 'CURATED', curated), patch.object(p, 'MANIFEST', curated/'manifest.jsonl'):
                with self.assertRaises(ValueError):
                    p.ingest_items([{'image': encoded, 'label': 'Forest'}], 'classification', 'test')
                self.assertEqual(p.ingest_items([{'image': Image.new('RGB', (32,32), 'blue'), 'label':'Forest'}], 'classification', 'test')['added'], 1)
                manifest['version'] = 2
                (review/'manifest.json').write_text(json.dumps(dict(manifest, fingerprint=fingerprint)))
                with self.assertRaises(ValueError):
                    p.ingest_items([], 'classification', 'test')


class EvaluationRunTests(unittest.TestCase):
    def test_run_creates_results_and_uses_locked_tile_protocol(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from PIL import Image
        import train as t
        import landuse as lu
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'models').mkdir()
            (root/'models'/'test.pt').write_bytes(b'fixture')
            (root/'models'/'registry.json').write_text(json.dumps({'production':{'segmentation':'test.pt'}}))
            truth = np.arange(6, dtype='uint8').reshape(2,3)
            image = Image.new('RGB', (3,2))
            image.save(root/'image.png')
            Image.fromarray(truth).save(root/'mask.png')
            manifest = {'samples':[{'id':'fixture','source':'fixture','group':'scene','image':'image.png','mask':'mask.png'}], 'protocol':{'tile':512,'overlap':64,'confidence':.4}, 'fingerprint':'fixture', 'review_status':'pending'}
            with patch.object(t,'ROOT',root), patch.object(t,'MODELS',root/'models'), patch.object(t,'RESULTS',root/'new-results'), patch.object(e,'ROOT',root), patch.object(e,'load_verified_manifest',return_value=manifest), patch.object(t,'device_name',return_value='cpu'), patch.object(t,'build_from_checkpoint',return_value=(object(),{'taxonomy':'hierarchical-landuse-v1','class_codes':lu.CODES})), patch.object(t,'segment_large',return_value=(truth,np.ones((2,3)))) as segment, patch.object(t,'render_overlay',return_value=(image,None,None)):
                e.run()
                self.assertEqual(segment.call_args.kwargs['tile'],512)
                report=json.loads((t.RESULTS/'diagnostic_evaluation.json').read_text())
                self.assertEqual(report['metrics']['mean_iou'],1)
                self.assertFalse(report['release_gate']['passed'])


class ExplicitCandidateTests(unittest.TestCase):
    def test_unregistered_checkpoint_is_rejected_before_loading(self):
        import json,tempfile
        from pathlib import Path
        from unittest.mock import patch
        import train as t
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'registry.json').write_text(json.dumps({'production':{'segmentation':'parent.pt'},'segmentation':[{'file':'parent.pt'}]}))
            with patch.object(e,'load_verified_manifest',return_value={}),patch.object(t,'MODELS',root),patch.object(t,'build_from_checkpoint') as build:
                with self.assertRaises(ValueError):
                    e.run('../unregistered.pt')
                build.assert_not_called()
