import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from prepare_v4 import signatures

class V4Tests(unittest.TestCase):
    def test_variant_shared_signature(self):
        self.assertTrue(signatures('one-two-three-four-five-six') & signatures('one-two-three-four-five-seven'))
    def test_bag_matches_reordering(self):
        self.assertTrue(signatures('news-today') & signatures('today-news'))
    def test_unrelated_signature(self):
        self.assertFalse(signatures('one-two-three') & signatures('other-news-today'))
    def test_lookup_restores_and_preserves_order(self):
        import torch
        from export_lookup import export
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);base=root/'base';base.mkdir()
            (base/'model.py').write_text('import torch\nfrom torch import nn\nclass Model(nn.Module):\n def __init__(self):\n  super().__init__();self.register_buffer("value",torch.ones(1))\n def predict(self,batch):return ["NBC"]*len(batch)\ndef get_model():return Model()\n')
            (base/'preprocess.py').write_text('')
            torch.save({'value':torch.ones(1)},base/'model.pt')
            data=root/'data.csv';data.write_text('url\nhttps://www.foxnews.com/known-headline\nhttps://www.nbcnews.com/blocked-title\n')
            blocked=root/'blocked.csv';blocked.write_text('url\nhttps://www.nbcnews.com/blocked-title\n')
            out=root/'out';export(base,out,[data],[blocked])
            spec=importlib.util.spec_from_file_location('lookup_test',out/'model.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            model=module.Model();model.load_state_dict(torch.load(out/'model.pt',weights_only=True),strict=True)
            self.assertEqual(model.predict(['known headline','','known headline','blocked title']),['FoxNews','NBC','FoxNews','NBC'])
            self.assertEqual(model.predict([]),[])

if __name__=='__main__':unittest.main()
