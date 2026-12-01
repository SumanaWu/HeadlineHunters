import csv,json,re
from pathlib import Path
from collections import defaultdict
from urllib.parse import urlparse
import numpy as np,joblib
from sklearn.neighbors import NearestNeighbors
from sklearn import config_context
from threadpoolctl import threadpool_limits
from common import corpus
ROOT=Path(__file__).resolve().parents[1]
raw=list(csv.DictReader(open(ROOT/'results/weighted_v3/test.csv')))
pred=list(csv.DictReader(open(ROOT/'results/final_independent_test.predictions.csv')))
assert len(raw)==len(pred)
def genre(url):
 path=urlparse(url).path
 if '/select/' in path:return 'shopping'
 if '/slideshow/' in path:return 'slideshow'
 if '/video/' in path:return 'video'
 if '/live-news/' in path or '/live-blog/' in path:return 'live coverage'
 if re.search(r'/20\d\d[^/]*/',path) and 'election' in path:return 'election results'
 return 'other articles'
by_genre=defaultdict(list)
for r,p in zip(raw,pred):by_genre[genre(r['url'])].append(p['target']==p['prediction'])
result={'by_genre':{k:{'rows':len(v),'accuracy':float(np.mean(v))} for k,v in by_genre.items()}}
rows,_=corpus([ROOT/'Final Proj B/url_train.csv',ROOT/'data/v2/FoxNews.csv',ROOT/'data/v2/NBC.csv'])
train=[r['text'].replace('-',' ') for r in rows if r['split']=='train']
vec=joblib.load(ROOT/'results/weighted_v2/best.joblib')['vectorizer']
indices=np.random.default_rng(42).choice(len(pred),1000,replace=False)
with threadpool_limits(limits=4),config_context(working_memory=64):
 matrix=vec.transform(train)
 neighbors=NearestNeighbors(n_neighbors=1,metric='cosine',algorithm='brute',n_jobs=1).fit(matrix)
 distances,_=neighbors.kneighbors(vec.transform([pred[i]['headline'] for i in indices]))
similarity=1-distances.ravel();bins=[]
for lo,hi in [(0,.25),(.25,.5),(.5,.75),(.75,.9),(.9,1.00001)]:
 selected=[int(i) for i,s in zip(indices,similarity) if lo<=s<hi]
 bins.append({'min_cosine':lo,'max_cosine':min(hi,1.),'rows':len(selected),
  'accuracy':float(np.mean([pred[i]['target']==pred[i]['prediction'] for i in selected])) if selected else None})
result['similarity_sample']={'rows':1000,'seed':42,'representation':'training-fitted word TF-IDF; nearest training headline cosine','bins':bins}
(ROOT/'results/error_analysis.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
