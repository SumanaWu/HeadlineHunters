"""Local, offline demo for the course video."""
import argparse,importlib.util
from pathlib import Path
import torch

def load(path,name):
 spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--submission',default='submission/weighted_v2');p.add_argument('--csv');p.add_argument('--headline',action='append');args=p.parse_args()
 folder=Path(args.submission);m=load(folder/'model.py','demo_model').Model();m.load_state_dict(torch.load(folder/'model.pt',map_location='cpu'),strict=True);m.eval()
 if args.csv:x,_=load(folder/'preprocess.py','demo_preprocess').prepare_data(args.csv)
 else:x=[t.replace('-',' ').lstrip('/').lower() for t in (args.headline or ['new study highlights rising costs of family health care','senators debate proposed changes to immigration policy','best gifts for travelers this holiday season'])]
 for text,label in zip(x,m.predict(x)):print(f'{label:7s} | {text}')
