"""Check tensor restoration and fitted-reference parity without reporting fit-data accuracy."""
import argparse,importlib.util
from pathlib import Path
import joblib,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('submission');p.add_argument('artifact');a=p.parse_args();folder=Path(a.submission)
def load(file,name):
 s=importlib.util.spec_from_file_location(name,file);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
module=load(folder/'model.py','verify_fusion_model');prep=load(folder/'preprocess.py','verify_fusion_preprocess')
m=module.Model();sd=torch.load(folder/'model.pt',map_location='cpu',weights_only=True);assert set(sd)==set(m.state_dict());m.load_state_dict(sd,strict=True);m.eval()
fit=joblib.load(a.artifact);texts,_=prep.prepare_data(ROOT/'results/starter/dev.csv');texts=texts[:64]+['','café news','中文 news']
with torch.inference_mode():
 ids,mask=m.neural.tokenize(texts);logits=m.neural(ids,mask);ns=(logits[:,1]-logits[:,0]).numpy()
lin=fit['linear'];ls=lin['classifier'].decision_function(lin['vectorizer'].transform(texts))
expected=fit['meta'].predict(np.column_stack([ns,ls]));expected=['NBC' if p else 'FoxNews' for p in expected]
assert m.predict(texts)==expected;assert m.predict([])==[]
assert m.predict(texts)==sum([m.predict(texts[i:i+7]) for i in range(0,len(texts),7)],[])
print('PASS full tensor coverage, reference fusion parity, batch invariance, Unicode and empty input; no accuracy claim',flush=True)
