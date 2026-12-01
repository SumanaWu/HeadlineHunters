import argparse
import json
from pathlib import Path
import torch
from export_linear import PREPROCESS

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('experiment');p.add_argument('destination');a=p.parse_args()
 source=Path(a.experiment);out=Path(a.destination);out.mkdir(parents=True,exist_ok=True)
 vocab=json.loads((source/'tokenizer/tokenizer.json').read_text(encoding='utf-8'))['model']['vocab']
 encoded=json.dumps(vocab,ensure_ascii=False).encode()
 state=torch.load(source/'best.pt',map_location='cpu',weights_only=True)
 state['vocabulary']=torch.tensor(list(encoded),dtype=torch.uint8)
 runtime=Path(__file__).with_name('distilbert_runtime.py').read_text(encoding='utf-8')
 config=json.loads((source/'config.json').read_text(encoding='utf-8'))
 if config['model_type']=='bert':
  runtime=runtime.replace('class Model(nn.Module):','class TokenizerBase(nn.Module):').replace('def get_model():return Model()','')+'\n'+Path(__file__).with_name('bert_runtime.py').read_text(encoding='utf-8')
 elif config['model_type']!='distilbert':raise ValueError('Only validated BERT/DistilBERT can be exported')
 (out/'model.py').write_text('VOCABULARY_BYTES='+str(len(encoded))+'\n'+runtime)
 (out/'preprocess.py').write_text(PREPROCESS,encoding='utf-8')
 torch.save(state,out/'model.pt')
 print('EXPORTED',out)
