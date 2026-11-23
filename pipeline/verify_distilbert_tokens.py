import importlib.util,json
from pathlib import Path
import torch
from transformers import AutoTokenizer
from common import corpus
ROOT=Path(__file__).resolve().parents[1];folder=ROOT/'submission/distilbert_epoch1'
spec=importlib.util.spec_from_file_location('standalone',folder/'model.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
m=module.Model();m.load_state_dict(torch.load(folder/'model.pt',map_location='cpu'),strict=True)
tokenizer=AutoTokenizer.from_pretrained(ROOT/'results/distilbert_v2/tokenizer',local_files_only=True)
rows,_=corpus([ROOT/'Final Proj B/url_train.csv']);texts=[r['text'].replace('-',' ') for r in rows]
for i in range(0,len(texts),128):
 ids,mask=m.tokenize(texts[i:i+128]);ref=tokenizer(texts[i:i+128],padding=True,truncation=True,max_length=64,return_tensors='pt')
 assert torch.equal(ids,ref['input_ids']);assert torch.equal(mask,ref['attention_mask'])
print('PASS all',len(texts),'starter unique headlines match reference WordPiece tokens')
