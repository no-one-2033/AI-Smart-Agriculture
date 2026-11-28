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
    def test_multiscale_averages_probabilities_and_preserves_training(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__();self.head=nn.Sequential(nn.Conv2d(3,2,1));self.seen=[]
            def forward(self,x):
                self.seen.append(x.shape[-1])
                values=[4.,0.] if x.shape[-1]==64 else [0.,2.]
                return torch.tensor(values).view(1,2,1,1).expand(len(x),2,*x.shape[-2:])
        base=Model();model=t.MultiScaleSegmenter(base).eval();x=torch.zeros(1,3,64,64)
        prediction=model(x).exp()
        expected=(torch.tensor([4.,0.]).softmax(0)+torch.tensor([0.,2.]).softmax(0))/2
        torch.testing.assert_close(prediction[0,:,0,0],expected)
        self.assertEqual(base.seen,[64,32])
        base.seen.clear();model.train();raw=model(x)
        self.assertEqual(base.seen,[64]);self.assertEqual(float(raw[0,0,0,0]),4.)

    def test_multiscale_rejects_invalid_or_unbounded_scales(self):
        for scales in [(.5,1.),(1.,0.),(1.,float('nan')),(1.,2.)]:
            with self.assertRaises(ValueError):t.MultiScaleSegmenter(nn.Identity(),scales)
        for weights in [(0.,0.),(-1.,2.),(1.,float('nan')),(1.,)]:
            with self.assertRaises(ValueError):t.MultiScaleSegmenter(nn.Identity(),weights=weights)

    def test_multiscale_weighted_probability_mixture(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__();self.head=nn.Sequential(nn.Conv2d(3,2,1))
            def forward(self,x):
                values=[4.,0.] if x.shape[-1]==64 else [0.,2.]
                return torch.tensor(values).view(1,2,1,1).expand(len(x),2,*x.shape[-2:])
        model=t.MultiScaleSegmenter(Model(),weights=(.8,.2)).eval()
        actual=model(torch.zeros(1,3,64,64)).exp()[0,:,0,0]
        expected=.8*torch.tensor([4.,0.]).softmax(0)+.2*torch.tensor([0.,2.]).softmax(0)
        torch.testing.assert_close(actual,expected)

    def test_multiscale_checkpoint_keeps_loadable_base_weights(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);base=t.ResNet18UNet(6);base.inference_tile=512
            model=t.MultiScaleSegmenter(base).eval()
            meta={'task':'segmentation','class_codes':landuse.BARE_CODES,'class_names':landuse.BARE_NAMES,
                  'taxonomy':landuse.BARE_TAXONOMY,'inference_scales':[1.,.5],'inference_tile':512}
            with patch.object(t,'MODELS',root):
                path=t.record_checkpoint('segmentation',model,meta,.5,deploy=False)
                state=torch.load(path,map_location='cpu',weights_only=True)
                self.assertFalse(any(k.startswith('base.') for k in state['model']))
                loaded,_=t.build_from_checkpoint(path,'cpu')
                self.assertIsInstance(loaded,t.MultiScaleSegmenter)
                self.assertEqual(loaded.head[-1].out_channels,6)
                self.assertEqual(loaded.scales,(1.,.5))
                torch.testing.assert_close(loaded.base.head[-1].weight,base.head[-1].weight)

    def test_weak_scene_label_is_pooled_supervision_not_a_pixel_mask(self):
        scores=torch.zeros(1,6,8,8,requires_grad=True)
        target=torch.full((1,8,8),245,dtype=torch.long)
        loss=landuse.SceneAndPixelLoss()(scores,target)
        self.assertAlmostEqual(float(loss.detach()),.35*np.log(6),places=5)
        loss.backward()
        self.assertTrue((scores.grad[:,5]<0).all())
        self.assertTrue((scores.grad[:,:5]>0).all())

    def test_scene_loss_ignores_unknown_reference_and_supports_dense_replay(self):
        scores=torch.zeros(2,6,8,8,requires_grad=True)
        target=torch.full((2,8,8),255,dtype=torch.long)
        target[0]=245;target[1,:,:4]=0
        loss=landuse.SceneAndPixelLoss()(scores,target);loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue((scores.grad[1,:,:,4:]==0).all())

    def test_weak_scene_replay_preserves_desert_and_excludes_validation(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[{'id':str(i),'target':target,'fold':'train'} for i,target in enumerate([0,1,4,5])]
            rows += [{'id':'heldout','target':5,'fold':'val'}]
            (root/'manifest.json').write_text(json.dumps({'revision':'locked','records':rows}))
            with patch.object(landuse,'SCENE_ROOT',root):
                replay,validation=landuse.weak_scene_replay({'scene_revision':'locked'},4)
                self.assertEqual({r['target'] for r in replay.rows},{0,1,4,5})
                self.assertEqual([r['id'] for r in validation.rows],['heldout'])
                self.assertNotIn('heldout',[r['id'] for r in replay.rows])
                replay,_=landuse.weak_scene_replay({'scene_revision':'locked'},1)
                self.assertEqual(replay.rows[0]['target'],5)
                with self.assertRaisesRegex(ValueError,'revision'):
                    landuse.weak_scene_replay({'scene_revision':'different'},4)

    def test_bare_ground_has_a_real_supervised_output(self):
        labels=landuse.five_labels(np.arange(9,dtype='uint8'),'oem',bare_ground=True)
        np.testing.assert_array_equal(labels,[255,5,255,2,3,4,1,0,2])
        np.testing.assert_array_equal(landuse.five_labels(np.array([0,4,5,255]),'gid',bare_ground=True),[0,4,255,255])
        scores=torch.zeros(1,6,1,1,requires_grad=True)
        nn.CrossEntropyLoss()(scores,torch.tensor([[[int(labels[1])]]])).backward()
        self.assertLess(scores.grad[0,5,0,0],0)

    def test_bare_ground_transfer_preserves_original_bare_weights(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__();self.head=nn.Sequential(nn.Conv2d(3,8,1))
        model=Model(); original=model.head[-1].weight.detach().clone()
        landuse.five_from_oem(model,bare_ground=True)
        self.assertEqual(model.head[-1].out_channels,6)
        torch.testing.assert_close(model.head[-1].weight[5],original[0])
        torch.testing.assert_close(model.head[-1].weight[4],original[4])

    def test_bare_ground_reporting_conserves_pixels_without_other(self):
        mask=np.arange(6,dtype='uint8')[None]
        rows=t.percentages(mask,landuse.BARE_CODES,taxonomy=landuse.BARE_TAXONOMY)
        groups=t.grouped_cover(rows)
        self.assertEqual({r['land_type'] for r in rows},set(t.SEGMENTATION_HIERARCHY))
        self.assertEqual(sum(r['pixels'] for r in groups),6)
        self.assertEqual(next(r['pixels'] for r in groups if r['category']=='Bare ground'),1)
        self.assertNotIn('Other',{r['category'] for r in groups})
        self.assertEqual(len(t.SEGMENTATION_HIERARCHY['Bare ground']),2)
        self.assertNotIn('Bare ground',t.HIERARCHY)

    def test_bare_ground_replay_keeps_gid_shrub_out_of_new_class(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);gid=root/'gid';oem=root/'oem';gid.mkdir();oem.mkdir()
            state={'revision':'g','scenes':['train/scene'],'records':[{'id':'g','fold':'train','scene':'train/scene'}]}
            (gid/'manifest.json').write_text(json.dumps(state))
            (oem/'manifest.json').write_text(json.dumps({'revision':'o','records':[]}))
            for folder,ident,values in [(oem,'o',[1,5,7]),(gid,'g',[5,4,0])]:
                Image.new('RGB',(3,1)).save(folder/f'{ident}.jpg')
                Image.fromarray(np.array([values],dtype='uint8')).save(folder/f'{ident}.png')
            meta={'taxonomy':landuse.BARE_TAXONOMY,'gid_revision':'g','dataset_revision':'o',
                  'gid_scenes':['train/scene'],'dataset_fingerprint':'bare-six'}
            with patch.object(landuse,'ROOT',gid),patch.object(im,'CACHE',oem),patch.object(im,'partitions',return_value=([{'id':'o'}],[],[])):
                data,_,_,codes,_=landuse.incremental_data(meta)
                np.testing.assert_array_equal(np.asarray(data[0]['mask']),[[60,10,40]])
                np.testing.assert_array_equal(np.asarray(data[1]['mask']),[[0,10,40]])
                self.assertEqual(codes,[40,80,50,110,10,60])

    def test_five_heading_update_gate_catches_tree_collapse_despite_average_gain(self):
        before = [.3,.3,.3,.3,.8]
        after = [.8,.8,.8,.8,.1]
        self.assertGreater(np.mean(after),np.mean(before))
        self.assertFalse(pipeline.class_scores_preserved(before,after,.005))
        self.assertTrue(pipeline.class_scores_preserved(before,[.31,.31,.31,.31,.8],.005))
        self.assertFalse(pipeline.class_scores_preserved(before,[.3,.3,.3,.3,None],.005))
    def test_five_heading_canopy_is_direct_tree_supervision(self):
        raw = np.arange(9, dtype='uint8').reshape(3, 3)
        labels = landuse.five_labels(raw, 'oem')
        np.testing.assert_array_equal(labels.ravel(), [255,255,255,2,3,4,1,0,2])
        scores = torch.zeros(1, 5, 1, 1, requires_grad=True)
        nn.CrossEntropyLoss()(scores, torch.tensor([[[int(labels[1,2])]]])).backward()
        self.assertLess(scores.grad[0,4,0,0], 0)
        self.assertTrue((scores.grad[0,:4,0,0] > 0).all())

    def test_five_heading_ignores_unsupported_reference_not_predictions(self):
        np.testing.assert_array_equal(landuse.five_labels(np.array([0,1,2,3,4,5,255]), 'gid'),
                                      [0,1,2,3,4,255,255])
        rows = t.percentages(np.arange(5, dtype='uint8')[None], landuse.FIVE_CODES, taxonomy=landuse.FIVE_TAXONOMY)
        self.assertEqual({r['land_type'] for r in rows}, set(t.HIERARCHY))
        self.assertEqual(sum(r['pixels'] for r in rows), 5)
        self.assertEqual(sum(r['percentage'] for r in rows), 100)

    def test_five_heading_transfer_preserves_tree_channel(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__(); self.head = nn.Sequential(nn.Conv2d(3, 8, 1))
        model = Model()
        weights, bias = model.head[-1].weight.detach().clone(), model.head[-1].bias.detach().clone()
        model = landuse.five_from_oem(model)
        self.assertEqual(model.head[-1].out_channels, 5)
        torch.testing.assert_close(model.head[-1].weight[4], weights[4])
        torch.testing.assert_close(model.head[-1].bias[4], bias[4])
        torch.testing.assert_close(model.head[-1].weight[0], weights[6])
        with self.assertRaises(ValueError):
            landuse.five_from_oem(model)

    def test_five_heading_replay_uses_the_same_canopy_policy(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); gid = root/'gid'; oem = root/'oem'; gid.mkdir(); oem.mkdir()
            (gid/'manifest.json').write_text(json.dumps({'revision':'g','scenes':[],'records':[]}))
            (oem/'manifest.json').write_text(json.dumps({'revision':'o','records':[]}))
            Image.new('RGB',(3,1)).save(oem/'sample.jpg')
            Image.fromarray(np.array([[5,1,7]],dtype='uint8')).save(oem/'sample.png')
            meta = {'taxonomy':landuse.FIVE_TAXONOMY,'gid_revision':'g','dataset_revision':'o',
                    'gid_scenes':[],'dataset_fingerprint':'five'}
            with patch.object(landuse,'ROOT',gid), patch.object(im,'CACHE',oem), patch.object(im,'partitions',return_value=([{'id':'sample'}],[],[])):
                data, split, _, codes, _ = landuse.incremental_data(meta)
                np.testing.assert_array_equal(np.asarray(data[0]['mask']), [[10,0,40]])
                self.assertEqual(split['train'], [0])
                self.assertEqual(codes, [40,80,50,110,10])

    def test_curated_updates_can_preserve_five_heading_pixel_detail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new('RGB',(512,512)).save(root/'image.png')
            labels = np.full((512,512),40,dtype='uint8'); labels[:,255] = 10
            Image.fromarray(labels).save(root/'mask.png')
            with patch.object(t,'ROOT',root):
                image, mask = pipeline.CuratedSegmentation([{'image':'image.png','mask':'mask.png'}],
                    landuse.FIVE_CODES,train=False,size=512)[0]
            self.assertEqual(tuple(image.shape), (3,512,512))
            self.assertTrue((mask[:,255] == 4).all())
            self.assertTrue((mask[:,254] == 0).all())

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

    def test_cover_keeps_unmapped_pixels_uncertain(self):
        groups = {r['category']: r['pixels'] for r in t.grouped_cover([
            {'land_type': 'Cropland', 'pixels': 20}, {'land_type': 'Grassland', 'pixels': 10},
            {'land_type': 'Developed space', 'pixels': 5}, {'land_type': 'Roads', 'pixels': 5}])}
        self.assertEqual(groups['Agriculture'], 20)
        self.assertEqual(groups['Uncertain'], 10)
        self.assertNotIn('Other', groups)
        self.assertEqual(groups['Urban'], 5)

    def test_oem_names_and_main_groups(self):
        rows = t.percentages(np.array([[0, 1, 2]], dtype='uint8'), [30, 40, 50], taxonomy='openearthmap-v1')
        self.assertEqual({row['land_type'] for row in rows}, {'Rangeland', 'Agriculture land', 'Buildings'})
        main = {row['category']: row['pixels'] for row in t.grouped_cover(rows)}
        self.assertEqual((main['Uncertain'], main['Agriculture'], main['Urban']), (1, 1, 1))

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


class NativeTrainingTests(unittest.TestCase):
    def test_native_resolution_preserves_one_pixel_roads_and_training_fold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            pixels=np.zeros((512,512),dtype='uint8'); pixels[:,255]=3
            Image.new('RGB',(512,512),'green').save(root/'train.jpg')
            Image.fromarray(pixels).save(root/'train.png')
            rows=[{'id':'train','fold':'train'},{'id':'never-read-evaluation','fold':'test'}]
            with patch.object(landuse,'ROOT',root), patch.object(t,'DATA',root/'data'), patch.object(im,'partitions',return_value=([],[],[])):
                data=landuse.NativeLandUse(rows,{})
                image,mask=data[0]
                self.assertEqual(len(data),1)
                self.assertEqual(tuple(image.shape),(3,512,512))
                self.assertEqual(tuple(mask.shape),(512,512))
                self.assertEqual(int((mask==3).sum()),512)

    def test_native_source_mapping_keeps_partial_canopy_and_roads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            Image.new('RGB',(512,512)).save(root/'oem.jpg')
            labels=np.full((512,512),5,dtype='uint8');labels[:,255]=4
            Image.fromarray(labels).save(root/'oem.png')
            with patch.object(im,'CACHE',root), patch.object(t,'DATA',root/'data'), patch.object(im,'partitions',return_value=([{'id':'oem'}],[],[])):
                _,mask=landuse.NativeLandUse([],{})[0]
                self.assertEqual(int((mask==3).sum()),512)
                self.assertEqual(int((mask==6).sum()),512*511)


class RetentionSplitTests(unittest.TestCase):
    def test_forest_retention_holds_out_entire_scene_without_touching_test(self):
        state={'records':[
            {'id':'a','scene':'forest','fold':'train','counts':[2,2,2,2,100001,2]},
            {'id':'b','scene':'forest','fold':'train','counts':[2,2,2,2,0,2]},
            {'id':'c','scene':'other','fold':'train','counts':[2,2,2,2,0,2]},
            {'id':'d','scene':'test','fold':'test','counts':[2,2,2,2,100001,2]}]}
        result,scene=landuse.refinement_state(state)
        self.assertEqual(scene,'forest')
        self.assertEqual([row['fold'] for row in result['records']],['val','val','train','test'])
        self.assertEqual(state['records'][0]['fold'],'train')


class IncrementalRetentionTests(unittest.TestCase):
    def test_retention_scene_stays_out_of_future_replay_training(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);gid=root/'gid';oem=root/'oem';gid.mkdir();oem.mkdir()
            state={'revision':'gid','scenes':['forest','other','test'], 'records':[
                {'id':'a','scene':'forest','fold':'train'},
                {'id':'b','scene':'forest','fold':'train'},
                {'id':'c','scene':'other','fold':'train'},
                {'id':'d','scene':'test','fold':'test'}]}
            (gid/'manifest.json').write_text(json.dumps(state))
            (oem/'manifest.json').write_text(json.dumps({'revision':'oem'}))
            meta={'gid_revision':'gid','dataset_revision':'oem','gid_scenes':state['scenes'],'dataset_fingerprint':'fixture','training_config':{'retention_scene':'forest'}}
            with patch.object(landuse,'ROOT',gid),patch.object(im,'CACHE',oem),patch.object(im,'partitions',return_value=([],[],[])):
                _,split,*_=landuse.incremental_data(meta)
                self.assertEqual(len(split['train']),1)
                self.assertEqual(len(split['val']),2)
                self.assertEqual(len(split['test']),1)


class PinnedRetentionTests(unittest.TestCase):
    def test_more_data_does_not_move_the_locked_retention_scene(self):
        rows=[{'scene':name,'id':name,'fold':'train','counts':[1,1,1,1,100001,1]} for name in ['old-forest','new-forest']]
        result,scene=landuse.refinement_state({'records':rows},'old-forest')
        self.assertEqual(scene,'old-forest')
        self.assertEqual([r['fold'] for r in result['records']],['val','train'])


class PartialSupervisionTests(unittest.TestCase):
    def test_ambiguous_canopy_penalizes_water_without_forcing_forest(self):
        scores=torch.zeros(1,6,2,2,requires_grad=True)
        target=torch.full((1,2,2),6,dtype=torch.long)
        loss=landuse.PartialLandUseLoss(torch.ones(6))(scores,target)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue((scores.grad[:,1]>0).all())
        self.assertTrue((scores.grad[:,3]>0).all())
        for label in [0,2,4,5]:
            self.assertTrue((scores.grad[:,label]<0).all())

    def test_unknowns_have_zero_gradient_and_rangeland_preserves_allowed_set(self):
        scores=torch.zeros(1,6,2,2,requires_grad=True)
        target=torch.tensor([[[7,255],[7,255]]])
        loss=landuse.PartialLandUseLoss(torch.ones(6))(scores,target)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue((scores.grad[:,:,:,1]==0).all())
        self.assertTrue((scores.grad[:,0,:,0]<0).all())
        self.assertTrue((scores.grad[:,5,:,0]<0).all())
        self.assertTrue((scores.grad[:,1,:,0]>0).all())



class CalibrationInputTests(unittest.TestCase):
    def test_calibration_disables_random_augmentation_and_preserves_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            Image.new('RGB',(512,512),'green').save(root/'train.jpg')
            mask=np.zeros((512,512),dtype='uint8');mask[:,255]=3
            Image.fromarray(mask).save(root/'train.png')
            with patch.object(landuse,'ROOT',root),patch.object(t,'DATA',root/'data'),patch.object(im,'partitions',return_value=([],[],[])),patch.object(landuse.random,'random',side_effect=AssertionError('Calibration must not jitter or flip')):
                image,target=landuse.NativeLandUse([{'id':'train','fold':'train'}],{},training=False)[0]
                self.assertEqual(tuple(image.shape),(3,512,512))
                self.assertTrue((target[:,255]==3).all())
                self.assertTrue((target[:,254]==0).all())


class OverlayMeaningTests(unittest.TestCase):
    def test_residual_and_low_confidence_pixels_are_both_uncertain(self):
        image=Image.new('RGB',(2,1))
        mask=np.zeros((1,2),dtype='uint8')
        _,colors,valid=t.render_overlay(image,mask,[130],np.array([[1.,0.]]),.4)
        pixels=np.asarray(colors)
        np.testing.assert_array_equal(pixels[0,0],[116,123,137])
        np.testing.assert_array_equal(pixels[0,1],[116,123,137])
        self.assertEqual(valid.tolist(),[[False,False]])


class ResolutionRobustnessTests(unittest.TestCase):
    def test_stress_reduces_image_detail_without_changing_reference_mask(self):
        x=torch.zeros(1,3,512,512);x[:,:,:,255]=1
        y=torch.zeros(1,512,512,dtype=torch.long);y[:,:,255]=3
        data=torch.utils.data.TensorDataset(x,y)
        blurred,mask=landuse.ResolutionStress(data,side=160)[0]
        self.assertEqual(tuple(blurred.shape),(3,512,512))
        self.assertLess(float(blurred.max()),.8)
        torch.testing.assert_close(mask,y[0])

    def test_training_degradation_preserves_one_pixel_reference_roads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            pixels=np.zeros((512,512,3),dtype='uint8');pixels[:,255]=255
            Image.fromarray(pixels).save(root/'train.jpg',quality=95)
            labels=np.zeros((512,512),dtype='uint8');labels[:,255]=3
            Image.fromarray(labels).save(root/'train.png')
            with patch.object(landuse,'ROOT',root),patch.object(t,'DATA',root/'data'),patch.object(im,'partitions',return_value=([],[],[])),patch.object(landuse.random,'random',side_effect=[0.,1.,1.]),patch.object(landuse.random,'choice',return_value=128),patch.object(landuse.random,'randint',return_value=0),patch.object(landuse.transforms,'ColorJitter',return_value=lambda image:image):
                image,mask=landuse.NativeLandUse([{'id':'train','fold':'train'}],{},low_resolution=True)[0]
                restored=image*torch.tensor(t.STD)[:,None,None]+torch.tensor(t.MEAN)[:,None,None]
                self.assertLess(float(restored.max()),.8)
                self.assertTrue((mask[:,255]==3).all())
                self.assertEqual(int((mask==3).sum()),512)

    def test_frozen_batch_statistics_keep_affine_and_convolution_learning(self):
        for frozen in [False,True]:
            model=nn.Sequential(nn.Conv2d(3,2,1,bias=False),nn.BatchNorm2d(2))
            model.freeze_batch_norm=frozen
            old=model[0].weight.detach().clone()
            loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.rand(2,3,8,8),torch.zeros(2,8,8,dtype=torch.long)),batch_size=2)
            opt=torch.optim.SGD(model.parameters(),lr=.01)
            loss=t.train_epoch(model,loader,opt,torch.device('cpu'),t.new_scaler(False),nn.CrossEntropyLoss(),seg=True)
            self.assertTrue(np.isfinite(loss))
            self.assertEqual(int(model[1].num_batches_tracked),0 if frozen else 1)
            self.assertTrue(model[1].weight.requires_grad)
            self.assertFalse(torch.equal(old,model[0].weight))


class FlairSourceTests(unittest.TestCase):
    def test_plowed_fields_and_bare_soil_are_distinct_and_ambiguous_labels_ignored(self):
        import flair as f
        actual=f.labels(np.arange(20,dtype='uint8')[None,:])
        self.assertEqual(actual[0,4],5)
        self.assertEqual(actual[0,12],0)
        self.assertEqual(actual[0,11],0)
        self.assertEqual(actual[0,5],1)
        self.assertEqual(actual[0,8],255)
        self.assertEqual(actual[0,3],255)  # Impervious surface does not establish Roads.
        self.assertEqual(actual[0,19],255)
        with self.assertRaises(ValueError):f.labels(np.zeros((2,2,3),dtype='uint8'))

    def test_partial_zip_members_validate_crc_and_never_extract_paths(self):
        import flair as f
        import io,zipfile
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('labels/Z1/MSK_123.tif',b'paired source mask'*100)
        data=buffer.getvalue()
        with zipfile.ZipFile(io.BytesIO(data)) as archive:info=archive.infolist()[0]
        remote=f.RemoteZip('unused',len(data))
        remote.fetch=lambda start,length:data[start:start+length]
        self.assertEqual(remote.member(info),b'paired source mask'*100)
        info.CRC^=1
        with self.assertRaises(ValueError):remote.member(info)

    def test_range_reader_refuses_full_archive_response_before_reading_body(self):
        import flair as f
        from unittest.mock import MagicMock
        response=MagicMock();response.status_code=200;response.headers={}
        response.__enter__.return_value=response
        with patch('requests.get',return_value=response),patch.object(f.time,'sleep'):
            with self.assertRaises(ValueError):f.RemoteZip('unused',100).fetch(0,20)
        response.raw.read.assert_not_called()

    def test_geographic_folds_and_duplicate_images_are_verified(self):
        import flair as f
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[{'id':'a','fold':'train','source_split':'train-val','domain':'D013_2020','pixel_fingerprint':'a'},
                  {'id':'b','fold':'val','source_split':'train-val','domain':'D066_2021','pixel_fingerprint':'b'}]
            state={'revision':f.REVISION,'policy':f.POLICY,'records':rows}
            def write():
                value=dict(state,fingerprint=f.digest(state));(root/'manifest.json').write_text(json.dumps(value))
            write()
            with patch.object(f,'ROOT',root):
                self.assertEqual(len(f.load_manifest()['records']),2)
                rows[1]['domain']='D013_2020';write()
                with self.assertRaises(ValueError):f.load_manifest()
                rows[1]['domain']='D066_2021';rows[1]['pixel_fingerprint']='a';write()
                with self.assertRaises(ValueError):f.load_manifest()

    def test_validation_preserves_native_rgb_mask_alignment(self):
        import flair as f
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);Image.new('RGB',(512,512),'tan').save(root/'image.png')
            mask=np.full((512,512),4,dtype='uint8');mask[:,255]=12
            Image.fromarray(mask).save(root/'mask.png')
            with patch.object(f,'ROOT',root),patch.object(f.random,'random',side_effect=AssertionError('No validation augmentation')):
                image,target=f.FlairData([{'image':'image.png','mask':'mask.png'}])[0]
            self.assertEqual(tuple(image.shape),(3,512,512))
            self.assertTrue((target[:,255]==0).all())
            self.assertTrue((target[:,254]==5).all())


class FiveCategoryReportingTests(unittest.TestCase):
    def test_parent_shares_include_catalogue_without_fabricated_subtype_shares(self):
        rows=t.grouped_cover([{'land_type':'Water','pixels':30}, {'land_type':'Agriculture','pixels':50},
                              {'land_type':'Bare ground','pixels':20}])
        indexed={row['category']:row for row in rows}
        self.assertEqual(indexed['Water']['available_subcategories'],'River, SeaLake')
        self.assertEqual(indexed['Bare ground']['available_subcategories'],'Desert, Exposed soil / sand / rock')
        self.assertEqual(indexed['Agriculture']['percentage'],50.)
        self.assertEqual(sum(row['pixels'] for row in rows),100)
        self.assertFalse(any('subtype_percentage' in row for row in rows))

    def test_residual_pixels_are_not_renormalized_into_requested_categories(self):
        mask=np.array([[0,5,1,5]],dtype='uint8')
        accepted=np.ones(mask.shape,dtype=bool)
        values=t.percentages(mask,[40,80,50,110,10,130],accepted,'hierarchical-landuse-v1')
        counts={r['land_type']:r['pixels'] for r in values}
        shares={r['land_type']:r['percentage'] for r in values}
        self.assertEqual(set(counts),set(t.HIERARCHY)|{'Uncertain'})
        self.assertNotIn('Other',counts)
        self.assertEqual((shares['Agriculture'],shares['Water'],shares['Uncertain']),(25.,25.,50.))
        self.assertEqual(sum(counts.values()),mask.size)
        self.assertTrue(accepted.all())


class WaterRefinementTests(unittest.TestCase):
    def test_surface_replay_increases_bare_exposure_without_relabeling_fields(self):
        rows=[]
        for source in ['oem','gid']:
            for label in ([6,7,1] if source=='oem' else [1,0]):
                counts=[0]*9;counts[label]=512*512
                rows.append({'source':source,'counts':counts,'fold':'train'})
        before=[dict(row,counts=list(row['counts'])) for row in rows]
        chosen,counts=landuse.select_surface_replay(rows)
        self.assertEqual(counts['bare_unique'],1)
        self.assertEqual(chosen.count(2),3)
        self.assertEqual(rows,before)
        self.assertEqual(counts['unique_images'],5)

    def test_surface_selection_requires_bare_gain_and_retains_water(self):
        import copy
        source={'confusion':(np.eye(6)*100).tolist(),'per_class_iou':[.8]*6}
        baseline={'water':{'recall':.7,'precision':.9,'f1':.78,'crop_as_water_rate':.01},
                  'oem':copy.deepcopy(source),'gid':copy.deepcopy(source),'scene_dominant_accuracy':.8}
        candidate=copy.deepcopy(baseline)
        self.assertFalse(landuse.surface_retained_and_improved(baseline,candidate))
        candidate['oem']['per_class_iou'][5]=.82
        self.assertTrue(landuse.surface_retained_and_improved(baseline,candidate))
        candidate['water']['recall']=.68
        self.assertFalse(landuse.surface_retained_and_improved(baseline,candidate))
        candidate['water']['recall']=.7
        candidate['oem']['confusion'][0][5]=4
        self.assertFalse(landuse.surface_retained_and_improved(baseline,candidate))

    def test_replay_is_unique_and_excludes_evaluation_folds(self):
        rows=[]
        for source in ['oem','gid']:
            water,crop=(6,7) if source=='oem' else (1,0)
            for target in [water,crop]:
                counts=[0]*9;counts[target]=512*512
                rows.append({'source':source,'counts':counts,'fold':'train'})
        chosen,counts=landuse.select_water_replay(rows,per_group=1,general=2)
        self.assertEqual(len(chosen),4)
        self.assertEqual(len(set(chosen)),4)
        self.assertEqual(counts['oem_water'],1)
        self.assertEqual(counts['gid_crop_negative'],1)
        with self.assertRaises(ValueError):
            landuse.select_water_replay(rows+[dict(rows[0],fold='val')])

    def test_water_precision_recall_and_crop_false_positive_rate(self):
        cm=np.eye(6)*100;cm[0,1]=10;cm[1,0]=20
        stats=landuse.water_statistics({'confusion':cm.tolist(),'per_class_iou':[.7]*6})
        self.assertAlmostEqual(stats['precision'],100/110)
        self.assertAlmostEqual(stats['recall'],100/120)
        self.assertAlmostEqual(stats['crop_as_water_rate'],10/110)

    def test_gate_rejects_water_bias_that_converts_fields(self):
        import copy
        source={'confusion':(np.eye(6)*100).tolist(),'per_class_iou':[.8]*6}
        baseline={'water':{'recall':.7,'precision':.9,'f1':.78,'crop_as_water_rate':.01},
                  'oem':source,'gid':source,'scene_dominant_accuracy':.8}
        candidate=copy.deepcopy(baseline)
        candidate['water'].update(recall=.8,f1=.84)
        self.assertTrue(landuse.water_retained_and_improved(baseline,candidate))
        candidate['water']['crop_as_water_rate']=.03
        self.assertFalse(landuse.water_retained_and_improved(baseline,candidate))
        candidate['water']['crop_as_water_rate']=.01
        candidate['oem']['per_class_iou'][4]=.7
        self.assertFalse(landuse.water_retained_and_improved(baseline,candidate))
