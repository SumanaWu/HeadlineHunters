"""Fit sparse branches and calibrate fusion only on a separately reserved set."""
import argparse,csv,importlib.util,json,time
from pathlib import Path
import joblib,numpy as np,torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
def read(name, data):
    with (data/f'{name}.csv').open(encoding='utf-8',newline='') as f:rs=list(csv.DictReader(f))
    return [r['text'].replace('-',' ') for r in rs],np.array([int(r['label']=='NBC') for r in rs])
def run(neural, data=ROOT/'data/v4', out=ROOT/'results/v4_fusion'):
    train,y=read('train',data);dev,yd=read('dev',data);cal,yc=read('calibration',data)
    out.mkdir(parents=True,exist_ok=True)
    best=None;records=[]
    with threadpool_limits(limits=6):
        for feature in ('word','char'):
            vec=TfidfVectorizer(analyzer='word' if feature=='word' else 'char_wb',ngram_range=(1,2) if feature=='word' else (3,5),min_df=2,max_features=200000,dtype=np.float32,sublinear_tf=True)
            x=vec.fit_transform(train);xd=vec.transform(dev)
            for c in (.25,1.,4.):
                clf=LinearSVC(C=c,dual='auto',random_state=42,max_iter=3000,class_weight='balanced').fit(x,y)
                accuracy=float(accuracy_score(yd,clf.predict(xd)))
                record={'feature':feature,'C':c,'dev_accuracy':accuracy};records.append(record);print(record,flush=True)
                if best is None or accuracy>best['record']['dev_accuracy']:best={'vectorizer':vec,'classifier':clf,'ratio':None,'record':record}
    folder=Path(neural)
    spec=importlib.util.spec_from_file_location('v4_neural',folder/'model.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    model=module.Model().eval();model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True),strict=True)
    device='cuda' if torch.cuda.is_available() else 'cpu';model.to(device)
    def scores(texts):
        values=[]
        with torch.inference_mode():
            for i in range(0,len(texts),64):
                ids,mask=model.tokenize(texts[i:i+64]);logits=model(ids.to(device),mask.to(device));values.extend((logits[:,1]-logits[:,0]).cpu().tolist())
        return np.array(values)
    def features(texts):return np.column_stack([scores(texts),best['classifier'].decision_function(best['vectorizer'].transform(texts))])
    meta=LogisticRegression(C=1,random_state=42).fit(features(cal),yc)
    fd=features(dev)
    result={'rows':len(dev),'neural_accuracy':float(accuracy_score(yd,fd[:,0]>0)),'linear_accuracy':float(accuracy_score(yd,fd[:,1]>0)),'fusion_accuracy':float(accuracy_score(yd,meta.predict(fd)))}
    artifact={'linear':best,'meta':meta,'results':{'new_dev':result},'refit':{'calibration_rows':len(cal),'data_manifest':(data/'manifest.json').as_posix()}}
    joblib.dump(artifact,out/'fusion.joblib');(out/'metrics.json').write_text(json.dumps({'linear':records,'results':result,'coef':meta.coef_.tolist(),'intercept':meta.intercept_.tolist()},indent=2),encoding='utf-8')
    print(result,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('neural')
    p.add_argument('--data',type=Path,default=ROOT/'data/v4')
    p.add_argument('--output',type=Path,default=ROOT/'results/v4_fusion')
    args=p.parse_args();run(args.neural,args.data,args.output)
