"""Load ordinary FP32 tensors, then lazily quantize CPU Linear layers on first use."""
import argparse,json,shutil
from pathlib import Path

PATCH='''
# Retain a tensor-only FP32 checkpoint compatible with the course loader.
_quant_target = BaseModel if 'BaseModel' in globals() else Model
_float_predict = _quant_target.predict
def _cpu_int8_predict(self, batch):
    texts = list(batch)
    if not texts: return []
    if not getattr(self, '_int8_ready', False):
        self.eval()
        if hasattr(self, 'neural'):
            self.neural = torch.ao.quantization.quantize_dynamic(self.neural, {nn.Linear}, dtype=torch.qint8, inplace=False)
        else:
            torch.ao.quantization.quantize_dynamic(self, {nn.Linear}, dtype=torch.qint8, inplace=True)
        self._int8_ready = True
    return _float_predict(self, texts)
_quant_target.predict = _cpu_int8_predict
'''
def export(source,destination):
    source=Path(source);out=Path(destination);out.mkdir(parents=True,exist_ok=True)
    for name in ('model.pt','preprocess.py'):shutil.copy2(source/name,out/name)
    (out/'model.py').write_text((source/'model.py').read_text(encoding='utf-8')+PATCH,encoding='utf-8')
    (out/'provenance.json').write_text(json.dumps({'source':str(source),'precision':'lazy dynamic INT8 linear layers; checkpoint retained as FP32 tensors'},indent=2),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('destination');a=p.parse_args();export(a.source,a.destination)
