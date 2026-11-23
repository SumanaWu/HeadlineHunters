import argparse
import json
from pathlib import Path
import torch
from export_linear import PREPROCESS

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('experiment');p.add_argument('destination');a=p.parse_args()
 source=Path(a.experiment);out=Path(a.destination);out.mkdir(parents=True,exist_ok=True)
 vocab=json.loads((source/'tokenizer/tokenizer.json').read_text())['model']['vocab']
 encoded=json.dumps(vocab,ensure_ascii=False).encode()
 state=torch.load(source/'best.pt',map_location='cpu',weights_only=True)
 state['vocabulary']=torch.tensor(list(encoded),dtype=torch.uint8)
 runtime=Path(__file__).with_name('distilbert_runtime.py').read_text()
 (out/'model.py').write_text('VOCABULARY_BYTES='+str(len(encoded))+'\n'+runtime)
 (out/'preprocess.py').write_text(PREPROCESS)
 torch.save(state,out/'model.pt')
 print('EXPORTED',out)
