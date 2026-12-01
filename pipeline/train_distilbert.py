"""Resumable local DistilBERT fine-tuning on the immutable training split."""
import argparse
import csv
import hashlib
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig
from common import corpus

ROOT=Path(__file__).resolve().parents[1]

def run(args):
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(4)
    device=args.device
    if device=='auto':
        device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; install CUDA PyTorch and check the NVIDIA driver')
    if device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable')
    print('DEVICE',device,flush=True)
    device_limit=22*1024**3
    if args.benchmark_updates and device=='cuda':
        free,total=torch.cuda.mem_get_info()
        reserve=max(0,device_limit-(total-free))
        if not reserve:
            raise RuntimeError('No sufficient VRAM below the 22 GiB benchmark limit')
        torch.cuda.set_per_process_memory_fraction(min(1.,reserve/total))
    if args.explicit_splits:
        rows=[]
        for path in args.csv:
            with open(path,encoding='utf-8-sig',newline='') as f:rows.extend(dict(r,text=r['text'],label=r['label'],split=r['split']) for r in csv.DictReader(f))
        if any(r['split'] not in ('train','dev') for r in rows):raise ValueError('Only train/dev files may be passed to explicit training')
    else:
        rows,_=corpus(args.csv)
    train=rows if args.full_refit else [r for r in rows if r['split']=='train'];dev=[] if args.full_refit else [r for r in rows if r['split']=='dev']
    order=lambda r:hashlib.sha256((f'sample{args.seed}:'+r['text']).encode()).hexdigest()
    if args.balanced:
        classes=[[r for r in train if r['label']==label] for label in ('FoxNews','NBC')]
        n=min(map(len,classes))
        if args.strict_balance:
            n=min(n,args.max_train//2)
        train=[r for group in classes for r in sorted(group,key=order)[:n]]
    train=sorted(train,key=order)[:args.max_train];dev=sorted(dev,key=order)[:args.dev_limit]
    if not train or (not args.full_refit and not dev):
        raise ValueError('Training or development split is empty')
    output=ROOT/'results'/args.name;output.mkdir(parents=True,exist_ok=True)
    settings={k:v for k,v in vars(args).items() if k not in ('csv','name')}
    for key, default in {'seed':42,'dev_limit':3000,'grad_accum':1,'strict_balance':False,
                         'difficulty_profile':None,'short_weight':1.,'half_epoch_eval':False,
                         'cpu_trim':False,'pad_to_multiple':1,'fused_adamw':False,'benchmark_updates':0,
                         'benchmark_warmup':15}.items():
        if settings[key]==default:
            del settings[key]  # Keep existing checkpoint fingerprints valid.
    for key in ('initialize','teacher','difficulty_profile'):
        if settings.get(key):
            with open(settings[key],'rb') as source:settings[key+'_sha256']=hashlib.file_digest(source,'sha256').hexdigest()
    fingerprint=hashlib.sha256(json.dumps({'rows':[(r['text'],r['label']) for r in train+dev],'settings':settings},sort_keys=True).encode()).hexdigest()
    manifest_path=output/'data_manifest.json'
    if (output/'resume.pt').exists() and manifest_path.exists() and json.loads(manifest_path.read_text())['fingerprint'] != fingerprint:
        raise ValueError('Resume configuration/data changed; choose a new experiment name')
    (output/'data_manifest.json').write_text(json.dumps({'fingerprint':fingerprint,'sources':args.csv,'train_rows':len(train),'dev_rows':len(dev),'settings':settings},indent=2))
    if args.initialize:
        initial=Path(args.initialize)
        tokenizer=AutoTokenizer.from_pretrained(initial.parent/'tokenizer',local_files_only=True)
        config=AutoConfig.from_pretrained(initial.parent,local_files_only=True);config.num_labels=2
        model=AutoModelForSequenceClassification.from_config(config)
        model.load_state_dict(torch.load(initial,map_location='cpu',weights_only=True),strict=True)
    else:
        tokenizer=AutoTokenizer.from_pretrained(args.model_id)
        model=AutoModelForSequenceClassification.from_pretrained(args.model_id,num_labels=2)
    tokenizer.save_pretrained(output/'tokenizer')
    model.config.save_pretrained(output)
    enc={}
    for name,rs in [('train',train),('dev',dev)]:
        if not rs:continue
        values={}
        for offset in range(0,len(rs),2048):
            chunk=tokenizer([r['text'].replace('-',' ') for r in rs[offset:offset+2048]],padding='max_length',truncation=True,max_length=args.max_length,return_tensors='pt')
            for key,value in chunk.items():
                if key not in values:values[key]=torch.empty((len(rs),args.max_length),dtype=value.dtype)
                values[key][offset:offset+len(value)]=value
        del chunk
        enc[name]=(values,torch.tensor([int(r['label']=='NBC') for r in rs]))
    teacher_logits=None
    teacher_cache=output/'teacher_logits.pt'
    if args.teacher and teacher_cache.exists():
        cached=torch.load(teacher_cache,map_location='cpu',weights_only=True)
        if cached['fingerprint']==fingerprint:
            teacher_logits=cached['logits']
    if args.teacher and teacher_logits is None:
        source=Path(args.teacher)
        tt=AutoTokenizer.from_pretrained(source.parent/'tokenizer',local_files_only=True)
        tc=AutoConfig.from_pretrained(source.parent,local_files_only=True)
        teacher=AutoModelForSequenceClassification.from_config(tc)
        teacher.load_state_dict(torch.load(source,map_location='cpu',weights_only=True),strict=True)
        teacher.to(device).eval();scores=[]
        with torch.inference_mode():
            for i in range(0,len(train),args.batch_size):
                inp=tt([r['text'].replace('-',' ') for r in train[i:i+args.batch_size]],padding=True,truncation=True,max_length=96,return_tensors='pt').to(device)
                with torch.autocast('cuda',dtype=torch.bfloat16) if device=='cuda' and args.bf16 else nullcontext():
                    scores.append(teacher(**inp).logits.float().cpu())
        teacher_logits=torch.cat(scores)
        temporary=teacher_cache.with_suffix('.tmp')
        torch.save({'fingerprint':fingerprint,'logits':teacher_logits},temporary)
        temporary.replace(teacher_cache)
        del teacher
        if device=='cuda':torch.cuda.empty_cache()
    # Keep master parameters in FP32; pretrained checkpoints may load as FP16.
    model.float().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01,
                         fused=True if args.fused_adamw else None)
    checkpoint=output/'resume.pt';start_epoch=0;start_batch=0;best=-1;step=0;stale=0
    if checkpoint.exists():
        if args.benchmark_updates:
            raise ValueError('Benchmark requires a fresh optimizer state')
        sd=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if sd['fingerprint'] != fingerprint:raise ValueError('Resume data fingerprint differs')
        model.load_state_dict(sd['model']);opt.load_state_dict(sd['optimizer'])
        for state in opt.state.values():
            for k,v in state.items():
                if isinstance(v,torch.Tensor):
                    state[k]=v.cpu() if k=='step' and not args.fused_adamw else v.to(device)
        start_epoch=sd['epoch'];start_batch=sd['batch'];best=sd['best'];step=sd['step']
        stale=sd.get('stale',0)
        if 'torch_rng' in sd:torch.set_rng_state(sd['torch_rng'])
        if device=='mps' and sd.get('mps_rng') is not None:torch.mps.set_rng_state(sd['mps_rng'])
        if device=='cuda' and sd.get('cuda_rng') is not None:torch.cuda.set_rng_state_all(sd['cuda_rng'])
    def save(epoch,batch):
        temporary=checkpoint.with_suffix('.tmp')
        torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,
                    'batch':batch,'best':best,'step':step,'fingerprint':fingerprint,'stale':stale,
                    'cuda_rng':torch.cuda.get_rng_state_all() if device=='cuda' else None,
                    'torch_rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state() if device=='mps' else None},temporary)
        temporary.replace(checkpoint)
    begun=time.monotonic()
    batches=(len(train)+args.batch_size-1)//args.batch_size
    updates_per_epoch=(batches+args.grad_accum-1)//args.grad_accum
    total_steps=updates_per_epoch*args.epochs
    amp=lambda: torch.autocast('cuda',dtype=torch.bfloat16) if device=='cuda' and args.bf16 else nullcontext()
    anchor,_=corpus([ROOT/'Final Proj B/url_train.csv'])
    anchors={r['text'] for r in anchor if r['split']=='train'}
    difficulty={}
    if args.difficulty_profile:
        with open(args.difficulty_profile,encoding='utf-8',newline='') as stream:
            difficulty={r['text']:float(r['weight']) for r in csv.DictReader(stream)}
        if set(difficulty) != {row['text'] for row in train}:
            raise ValueError('Difficulty weights must cover exactly the selected training sample')
    sample_weights=torch.tensor([
        (args.anchor_weight if row['text'] in anchors else 1.)
        * (args.short_weight if len(row['text'].split('-')) <= 10 else 1.)
        * difficulty.get(row['text'],1.)
        for row in train
    ],device=device)
    if not torch.isfinite(sample_weights).all() or sample_weights.min() <= 0:
        raise ValueError('Sample weights must be positive and finite')
    dev_totals={label:sum(row['label']==label for row in dev) for label in ('FoxNews','NBC')}
    train_lengths=enc['train'][0]['attention_mask'].sum(1) if args.cpu_trim or args.benchmark_updates else None
    timed_start=None;timed_rows=0;timed_tokens=0;external_reserved=0;timed_events=[]
    if args.benchmark_updates:
        if device!='cuda' or args.epochs!=1 or args.benchmark_updates+args.benchmark_warmup>=updates_per_epoch:
            raise ValueError('CUDA benchmark must fit within one complete training epoch')
        free,total=torch.cuda.mem_get_info()
        external_reserved=max(0,total-free-torch.cuda.memory_reserved())
    if args.benchmark_updates and (args.anchor_weight!=1. or difficulty or args.short_weight!=1.):
        raise ValueError('The matched throughput benchmark uses uniform sample weights')

    def evaluate(epoch, next_epoch, next_batch, halfway=False):
        nonlocal best, stale
        model.eval();correct=0;correct_by_label=[0,0]
        with torch.no_grad():
            for i in range(0,len(dev),32):
                inputs={k:v[i:i+32].to(device) for k,v in enc['dev'][0].items()}
                with amp():pred=model(**inputs).logits.argmax(-1).cpu()
                labels=enc['dev'][1][i:i+32]
                matches=pred==labels
                correct+=int(matches.sum())
                for label in (0,1):
                    correct_by_label[label]+=int((matches & (labels==label)).sum())
        acc=correct/len(dev) if dev else None
        record={'epoch':epoch+(.5 if halfway else 1),'dev_accuracy':acc,'dev_rows':len(dev),'train_rows':len(train),
                'device':device,'step':step,'full_refit':args.full_refit}
        if dev:
            record['dev_recall']={name:correct/dev_totals[name] if dev_totals[name] else None
                                  for name,correct in zip(dev_totals,correct_by_label)}
        print('EVALUATION',record,flush=True)
        with (output/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        if args.full_refit or acc>best:
            stale=0;best=acc if acc is not None else -1
            temporary=output/'best.tmp'
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},temporary)
            temporary.replace(output/'best.pt')
        else:stale+=1
        save(next_epoch,next_batch)
    for epoch in range(start_epoch,args.epochs):
        if dev and stale>=args.patience:
            break
        indices=np.random.default_rng(args.seed+epoch).permutation(len(train))
        model.train()
        for b in range(start_batch if epoch==start_epoch else 0,batches):
            idx=indices[b*args.batch_size:(b+1)*args.batch_size]
            if args.cpu_trim:
                width=int(train_lengths[idx].max())
                width=min(args.max_length,(width+args.pad_to_multiple-1)//args.pad_to_multiple*args.pad_to_multiple)
                inputs={k:v[idx,:width].contiguous().to(device) for k,v in enc['train'][0].items()}
            else:
                inputs={k:v[idx].to(device) for k,v in enc['train'][0].items()}
                width=int(inputs['attention_mask'].sum(1).max())
                inputs={k:v[:,:width] for k,v in inputs.items()}
            targets=enc['train'][1][idx].to(device)
            if b%args.grad_accum==0:
                opt.zero_grad(set_to_none=True)
            with amp():
                logits=model(**inputs).logits
                losses=torch.nn.functional.cross_entropy(logits.float(),targets,reduction='none')
                weights=sample_weights[idx]
                loss=(losses*weights).sum()/weights.sum()
                if teacher_logits is not None:
                    kl=torch.nn.functional.kl_div(torch.log_softmax(logits.float()/2,dim=-1),torch.softmax(teacher_logits[idx].to(device)/2,dim=-1),reduction='none').sum(-1)*4
                    loss=.3*loss+.7*(kl*weights).sum()/weights.sum()
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite training loss')
            window=min(args.grad_accum,batches-b//args.grad_accum*args.grad_accum)
            (loss/window).backward()
            if args.benchmark_updates and timed_start is not None:
                timed_rows+=len(idx)
                timed_tokens+=int(train_lengths[idx].sum())
            if (b+1)%args.grad_accum and b+1!=batches:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            warmup=max(1,int(total_steps*.1));scale=min(1.,(step+1)/warmup)*max(0.,(total_steps-step)/max(1,total_steps-warmup))
            for group in opt.param_groups:group['lr']=args.lr*scale
            opt.step();step+=1
            if args.benchmark_updates:
                if timed_start is not None:
                    event=torch.cuda.Event(enable_timing=True)
                    event.record()
                    timed_events.append(event)
                used=external_reserved+torch.cuda.max_memory_reserved()
                if used>device_limit:
                    raise RuntimeError(f'Benchmark allocator plus background exceeded 22 GiB: {used}')
                if step==args.benchmark_warmup:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    timed_start=time.perf_counter()
                    event=torch.cuda.Event(enable_timing=True)
                    event.record()
                    timed_events.append(event)
                if step==args.benchmark_warmup+args.benchmark_updates:
                    torch.cuda.synchronize()
                    elapsed=time.perf_counter()-timed_start
                    step_ms=[a.elapsed_time(b) for a,b in zip(timed_events,timed_events[1:])]
                    summary={'rows':timed_rows,'tokens':timed_tokens,'optimizer_steps':args.benchmark_updates,
                             'seconds':elapsed,'samples_per_s':timed_rows/elapsed,'effective_tokens_per_s':timed_tokens/elapsed,
                             'median_step_ms':float(np.median(step_ms)),'p95_step_ms':float(np.quantile(step_ms,.95)),
                             'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                             'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                             'peak_device_estimate_bytes':used,'micro_batch':args.batch_size,
                             'grad_accum':args.grad_accum,'cpu_trim':args.cpu_trim,'pad_to_multiple':args.pad_to_multiple,
                             'fused_adamw':args.fused_adamw,
                             'gpu':torch.cuda.get_device_name(),'torch':str(torch.__version__),'cuda':torch.version.cuda}
                    (output/'benchmark.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
                    print('BENCHMARK',summary,flush=True)
                    return
            if step%100==0:
                print('STEP',step,'epoch',epoch+1,'loss',float(loss.detach().cpu()),'elapsed_s',round(time.monotonic()-begun),flush=True)
            if args.half_epoch_eval and dev and b+1 < batches and step % updates_per_epoch == updates_per_epoch//2:
                evaluate(epoch,epoch,b+1,halfway=True)
                if stale>=args.patience:
                    break
                model.train()
                continue
            if step%500==0:save(epoch,b+1)
        if dev and stale>=args.patience:break
        evaluate(epoch,epoch+1,0)
        if dev and stale>=args.patience:break
    print('COMPLETE best_dev',best,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['auto','cuda','mps','cpu'],default='auto');p.add_argument('--full-refit',action='store_true');p.add_argument('--initialize');p.add_argument('--name',default='distilbert_v2');p.add_argument('--max-train',type=int,default=50000);p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--explicit-splits',action='store_true');p.add_argument('--teacher');p.add_argument('--balanced',action='store_true')
    p.add_argument('--model-id',default='distilbert/distilbert-base-uncased');p.add_argument('--lr',type=float,default=2e-5);p.add_argument('--batch-size',type=int,default=32);p.add_argument('--max-length',type=int,default=64);p.add_argument('--bf16',action='store_true');p.add_argument('--anchor-weight',type=float,default=1.);p.add_argument('--patience',type=int,default=2)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--dev-limit',type=int,default=3000)
    p.add_argument('--grad-accum',type=int,default=1);p.add_argument('--strict-balance',action='store_true')
    p.add_argument('--difficulty-profile');p.add_argument('--short-weight',type=float,default=1.)
    p.add_argument('--half-epoch-eval',action='store_true')
    p.add_argument('--cpu-trim',action='store_true');p.add_argument('--fused-adamw',action='store_true')
    p.add_argument('--pad-to-multiple',type=int,default=1)
    p.add_argument('--benchmark-updates',type=int,default=0);p.add_argument('--benchmark-warmup',type=int,default=15)
    p.add_argument('csv',nargs='+')
    args=p.parse_args()
    if min(args.grad_accum,args.dev_limit,args.batch_size,args.benchmark_warmup,args.pad_to_multiple)<1 or args.benchmark_updates<0:
        p.error('Training limits must be positive')
    if args.pad_to_multiple!=1 and not args.cpu_trim:
        p.error('--pad-to-multiple requires --cpu-trim')
    run(args)
