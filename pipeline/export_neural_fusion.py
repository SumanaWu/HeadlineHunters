import argparse,json
from pathlib import Path
import joblib,torch
from export_linear import PREPROCESS
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--neural-source',default='submission/distilbert_v2');parser.add_argument('--artifact',default='results/neural_fusion/fusion.joblib');parser.add_argument('--destination',default='submission/neural_fusion');args=parser.parse_args()
a=joblib.load(ROOT/args.artifact);linear=a['linear'];vec=linear['vectorizer'];clf=linear['classifier'];meta=a['meta']
params=vec.get_params();keys=['analyzer','ngram_range','min_df','max_df','binary','lowercase','token_pattern','strip_accents','norm','use_idf','smooth_idf','sublinear_tf']
encoded=json.dumps({'config':{k:params[k] for k in keys},'vocabulary':{k:int(v) for k,v in vec.vocabulary_.items()}},ensure_ascii=False).encode()
base=torch.load(ROOT/args.neural_source/'model.pt',map_location='cpu',weights_only=True)
state={'neural.'+k:v for k,v in base.items()}
state.update({'linear_metadata':torch.tensor(list(encoded),dtype=torch.uint8),
 'linear_coef':torch.tensor(clf.coef_.ravel(),dtype=torch.float32),'linear_idf':torch.tensor(vec.idf_,dtype=torch.float32),
 'linear_intercept':torch.tensor(clf.intercept_,dtype=torch.float32),'mix_weight':torch.tensor(meta.coef_.ravel(),dtype=torch.float32),
 'mix_intercept':torch.tensor(meta.intercept_,dtype=torch.float32)})
runtime=(ROOT/args.neural_source/'model.py').read_text(encoding='utf-8').replace('class Model(nn.Module):','class NeuralModel(nn.Module):').replace('def get_model():return Model()','')
outer='''
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

class Model(nn.Module):
    def __init__(self,weights_path=None):
        super().__init__();self.neural=NeuralModel()
        self.register_buffer('linear_metadata',torch.zeros(LINEAR_METADATA_BYTES,dtype=torch.uint8))
        self.register_buffer('linear_coef',torch.zeros(LINEAR_FEATURES))
        self.register_buffer('linear_idf',torch.zeros(LINEAR_FEATURES))
        self.register_buffer('linear_intercept',torch.zeros(1))
        self.register_buffer('mix_weight',torch.zeros(2))
        self.register_buffer('mix_intercept',torch.zeros(1))
        self._vectorizer=None
    @torch.inference_mode()
    def predict(self,batch):
        texts=list(batch)
        if not texts:return []
        self.eval()
        if self._vectorizer is None:
            settings=json.loads(bytes(self.linear_metadata.tolist()).decode('utf-8'))
            self._vectorizer=TfidfVectorizer(vocabulary=settings['vocabulary'],**settings['config'])
            self._vectorizer.idf_=self.linear_idf.numpy()
        ls=np.asarray(self._vectorizer.transform(texts) @ self.linear_coef.numpy()).ravel()+self.linear_intercept.item()
        ids,mask=self.neural.tokenize(texts);logits=self.neural(ids,mask)
        ns=(logits[:,1]-logits[:,0]).numpy()
        score=ns*self.mix_weight[0].item()+ls*self.mix_weight[1].item()+self.mix_intercept.item()
        return ['NBC' if s>0 else 'FoxNews' for s in score]

def get_model():return Model()
'''
out=ROOT/args.destination;out.mkdir(parents=True,exist_ok=True)
(out/'model.py').write_text(f'VOCABULARY_BYTES={base["vocabulary"].numel()}\nLINEAR_METADATA_BYTES={len(encoded)}\nLINEAR_FEATURES={len(vec.vocabulary_)}\n'+runtime+outer)
(out/'preprocess.py').write_text(PREPROCESS,encoding='utf-8');torch.save(state,out/'model.pt')
(out/'provenance.json').write_text(json.dumps({'development_metrics_before_refit':a['results'],'refit':dict(a.get('refit') or {},neural_component=args.neural_source),'neural_source':args.neural_source},indent=2))
print('EXPORTED',out)
