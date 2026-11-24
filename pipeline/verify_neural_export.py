"""Compare an exported DistilBERT tokenizer and logits with its training checkpoint."""
import argparse,importlib.util
from pathlib import Path
import torch
from transformers import AutoConfig,AutoModelForSequenceClassification,AutoTokenizer
from common import corpus

def verify(source,folder):
    source=Path(source);folder=Path(folder)
    spec=importlib.util.spec_from_file_location('parity_export',folder/'model.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    model=module.Model().eval();model.load_state_dict(torch.load(folder/'model.pt',weights_only=True,map_location='cpu'),strict=True)
    ref=AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(source,local_files_only=True)).eval()
    ref.load_state_dict(torch.load(source/'best.pt',weights_only=True,map_location='cpu'),strict=True)
    tok=AutoTokenizer.from_pretrained(source/'tokenizer',local_files_only=True)
    rows,_=corpus([Path(__file__).resolve().parents[1]/'Final Proj B/url_train.csv'])
    texts=[r['text'].replace('-',' ') for r in rows]+['café news','','中文 news']
    error=0.
    for i in range(0,len(texts),64):
        batch=texts[i:i+64];ids,mask=model.tokenize(batch)
        tokens=tok(batch,padding=True,truncation=True,max_length=64,return_tensors='pt')
        assert torch.equal(ids,tokens['input_ids']) and torch.equal(mask,tokens['attention_mask'])
        if i<128:
            with torch.inference_mode():error=max(error,float((model(ids,mask)-ref(**tokens).logits).abs().max()))
    assert error<1e-4,error
    print('PASS',len(texts),'tokenization cases; maximum logit error',error)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('submission');a=p.parse_args();verify(a.source,a.submission)
