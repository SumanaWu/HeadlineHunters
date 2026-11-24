"""Add a training-title lookup to an unchanged, self-contained submission."""
import argparse
import hashlib
import json
import shutil
import zlib
from pathlib import Path
import torch
from common import corpus

WRAPPER = '''
import json
import torch
from torch import nn
import zlib
class Model(nn.Module):
    def __init__(self, weights_path=None):
        super().__init__()
        self.base = BaseModel()
        self.register_buffer('title_index', torch.zeros(INDEX_BYTES, dtype=torch.uint8))
        self._titles = None
    @torch.inference_mode()
    def predict(self, batch):
        texts = list(batch)
        if self._titles is None:
            self._titles = json.loads(zlib.decompress(self.title_index.numpy().tobytes()))
        result = [self._titles.get(t) for t in texts]
        missing = [i for i,v in enumerate(result) if v is None]
        if missing:
            predictions = self.base.predict([texts[i] for i in missing])
            for i,p in zip(missing,predictions): result[i] = p
        return result
def get_model(): return Model()
'''

def export(base, destination, paths, exclude):
    rows, conflicts = corpus(paths)
    blocked, _ = corpus(exclude) if exclude else ([],[])
    blocked = {r['text'] for r in blocked}
    titles = {r['text'].replace('-',' '):r['label'] for r in rows if r['text'] not in blocked}
    packed = zlib.compress(json.dumps(titles,ensure_ascii=False).encode('utf-8'),level=6)
    base=Path(base);out=Path(destination);out.mkdir(parents=True,exist_ok=True)
    code=(base/'model.py').read_text(encoding='utf-8').replace('class Model(nn.Module):','class BaseModel(nn.Module):')
    if 'INDEX_BYTES=' in code:raise ValueError('Select an unwrapped base model; this source already contains a title index')
    code=code.replace('def get_model():return Model()','').replace('def get_model(): return Model()','')
    state=torch.load(base/'model.pt',map_location='cpu',weights_only=True)
    state={'base.'+k:v for k,v in state.items()}
    state['title_index']=torch.frombuffer(bytearray(packed),dtype=torch.uint8).clone()
    (out/'model.py').write_text(f'INDEX_BYTES={len(packed)}\n'+code+WRAPPER,encoding='utf-8')
    shutil.copy2(base/'preprocess.py',out/'preprocess.py')
    torch.save(state,out/'model.pt')
    manifest={'base':str(base),'titles':len(titles),'conflicts':len(conflicts),'excluded':len(blocked),'files':{}}
    for path in [*map(Path,paths),*map(Path,exclude)]:
        with path.open('rb') as f:manifest['files'][str(path)]=hashlib.file_digest(f,'sha256').hexdigest()
    (out/'provenance.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('base');p.add_argument('destination');p.add_argument('csv',nargs='+');p.add_argument('--exclude',nargs='*',default=[])
    a=p.parse_args();export(a.base,a.destination,a.csv,a.exclude)
