import unittest
import hashlib
import io
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_mixed_results_show_subcategory_catalogue_with_parent_percentages(self):
        import train as t
        filename='fixture.pt'
        entry={'file':filename,'taxonomy':'six-land-groups-v1','score':0.1}
        image=Image.new('RGB',(6,1));upload=io.BytesIO();image.save(upload,format='PNG')
        app=AppTest.from_file(str(Path(__file__).with_name('app.py')))
        app.session_state['seg_result']={'original':image,'mask':np.arange(6,dtype='uint8')[None,:],
            'conf':np.ones((1,6)), 'meta':{'class_codes':[40,80,50,110,10,60],'taxonomy':'six-land-groups-v1'},
            'file':filename,'duration':0,'inference_protocol':2,'input_token':hashlib.sha256(upload.getvalue()).hexdigest()}
        with tempfile.TemporaryDirectory() as tmp:
            models=Path(tmp);(models/filename).touch()
            (models/'registry.json').write_text(json.dumps({'segmentation':[entry],'production':{'segmentation':filename}}))
            with patch.object(t,'MODELS',models),patch('streamlit.file_uploader',side_effect=lambda *a,**kw:upload if kw.get('key')=='seg_upload' else None):
                app.run(timeout=30)
        self.assertFalse(list(app.exception),str(list(app.exception)))
        table=next(df.value for df in app.dataframe if 'available_subcategories' in df.value.columns)
        self.assertEqual(table.loc[table.category=='Water','available_subcategories'].item(),'River, SeaLake')
        self.assertEqual(table.loc[table.category=='Bare ground','available_subcategories'].item(),'Desert, Exposed soil / sand / rock')
        self.assertTrue(any('not predicted subtypes' in caption.value for caption in app.caption))

    def test_dashboard_starts_without_uploads_or_downloads(self):
        app = AppTest.from_file(str(Path(__file__).with_name('app.py'))).run(timeout=30)
        self.assertFalse(list(app.exception), str(list(app.exception)))
        self.assertEqual([tab.label for tab in app.tabs],
                         ['Mixed-land map', 'Single-tile classification', 'Models & monitoring'])
