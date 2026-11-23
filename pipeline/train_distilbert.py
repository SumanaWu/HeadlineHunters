"""Resumable local DistilBERT fine-tuning on the immutable training split."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig
from common import corpus

ROOT=Path(__file__).resolve().parents[1]

def run(args):
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(4)
    device=args.device
    if device=='auto':
        device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; install CUDA PyTorch and check the NVIDIA driver')
    if device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable')
    print('DEVICE',device,flush=True)
    rows,_=corpus(args.csv)
    train=rows if args.full_refit else [r for r in rows if r['split']=='train'];dev=[] if args.full_refit else [r for r in rows if r['split']=='dev']
    order=lambda r:hashlib.sha256(('sample42:'+r['text']).encode()).hexdigest()
    train=sorted(train,key=order)[:args.max_train];dev=sorted(dev,key=order)[:3000]
    output=ROOT/'results'/args.name;output.mkdir(parents=True,exist_ok=True)
    fingerprint=hashlib.sha256(json.dumps([(r['text'],r['label']) for r in train+dev]).encode()).hexdigest()
    (output/'data_manifest.json').write_text(json.dumps({'fingerprint':fingerprint,'sources':args.csv,'train_rows':len(train),'dev_rows':len(dev)},indent=2))
    if args.initialize:
        initial=Path(args.initialize)
        tokenizer=AutoTokenizer.from_pretrained(initial.parent/'tokenizer',local_files_only=True)
        config=AutoConfig.from_pretrained(initial.parent,local_files_only=True);config.num_labels=2
        model=AutoModelForSequenceClassification.from_config(config)
        model.load_state_dict(torch.load(initial,map_location='cpu',weights_only=True),strict=True)
    else:
        tokenizer=AutoTokenizer.from_pretrained('distilbert/distilbert-base-uncased')
        model=AutoModelForSequenceClassification.from_pretrained('distilbert/distilbert-base-uncased',num_labels=2)
    tokenizer.save_pretrained(output/'tokenizer')
    model.config.save_pretrained(output)
    enc={}
    for name,rs in [('train',train),('dev',dev)]:
        if not rs:continue
        values=tokenizer([r['text'].replace('-',' ') for r in rs],padding='max_length',truncation=True,max_length=64,return_tensors='pt')
        enc[name]=(values,torch.tensor([int(r['label']=='NBC') for r in rs]))
    model.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    checkpoint=output/'resume.pt';start_epoch=0;start_batch=0;best=-1;step=0
    if checkpoint.exists():
        sd=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if sd['fingerprint'] != fingerprint:raise ValueError('Resume data fingerprint differs')
        model.load_state_dict(sd['model']);opt.load_state_dict(sd['optimizer'])
        for state in opt.state.values():
            for k,v in state.items():
                if isinstance(v,torch.Tensor):state[k]=v.cpu() if k=='step' else v.to(device)
        start_epoch=sd['epoch'];start_batch=sd['batch'];best=sd['best'];step=sd['step']
        if 'torch_rng' in sd:torch.set_rng_state(sd['torch_rng'])
        if device=='mps' and sd.get('mps_rng') is not None:torch.mps.set_rng_state(sd['mps_rng'])
        if device=='cuda' and sd.get('cuda_rng') is not None:torch.cuda.set_rng_state_all(sd['cuda_rng'])
    def save(epoch,batch):
        temporary=checkpoint.with_suffix('.tmp')
        torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,
                    'batch':batch,'best':best,'step':step,'fingerprint':fingerprint,
                    'cuda_rng':torch.cuda.get_rng_state_all() if device=='cuda' else None,
                    'torch_rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state() if device=='mps' else None},temporary)
        temporary.replace(checkpoint)
    begun=time.monotonic()
    batches=(len(train)+15)//16
    for epoch in range(start_epoch,args.epochs):
        indices=np.random.default_rng(42+epoch).permutation(len(train))
        model.train()
        for b in range(start_batch if epoch==start_epoch else 0,batches):
            idx=indices[b*16:(b+1)*16]
            inputs={k:v[idx].to(device) for k,v in enc['train'][0].items()}
            targets=enc['train'][1][idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss=model(**inputs,labels=targets).loss
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            warmup=max(1,int(batches*args.epochs*.1));scale=min(1.,(step+1)/warmup)
            for group in opt.param_groups:group['lr']=2e-5*scale
            opt.step();step+=1
            if step%100==0:
                print('STEP',step,'epoch',epoch+1,'loss',float(loss.detach().cpu()),'elapsed_s',round(time.monotonic()-begun),flush=True)
            if step%500==0:save(epoch,b+1)
        model.eval();correct=0
        with torch.no_grad():
            for i in range(0,len(dev),32):
                inputs={k:v[i:i+32].to(device) for k,v in enc['dev'][0].items()}
                pred=model(**inputs).logits.argmax(-1).cpu()
                correct+=int((pred==enc['dev'][1][i:i+32]).sum())
        acc=correct/len(dev) if dev else None
        record={'epoch':epoch+1,'dev_accuracy':acc,'dev_rows':len(dev),'train_rows':len(train),'device':device,'step':step,'full_refit':args.full_refit}
        print('EVALUATION',record,flush=True)
        with (output/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        if args.full_refit or acc>best:
            best=acc if acc is not None else -1;torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},output/'best.pt')
        save(epoch+1,0)
    print('COMPLETE best_dev',best,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['auto','cuda','mps','cpu'],default='auto');p.add_argument('--full-refit',action='store_true');p.add_argument('--initialize');p.add_argument('--name',default='distilbert_v2');p.add_argument('--max-train',type=int,default=50000);p.add_argument('--epochs',type=int,default=3)
    p.add_argument('csv',nargs='+');run(p.parse_args())
