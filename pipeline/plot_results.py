import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'output/figures';out.mkdir(parents=True,exist_ok=True)
base=json.loads((ROOT/'results/baseline/metrics.json').read_text())['dev_accuracy']
comparison=json.loads((ROOT/'results/fixed_dev_comparison.json').read_text())
fusion=json.loads((ROOT/'results/neural_fusion/metrics.json').read_text())['results']['anchor']
values=[base]+[r['fixed_starter_dev_accuracy'] for r in comparison]+[fusion['neural_accuracy'],fusion['fusion_accuracy']]
labels=['Retrained\ncourse baseline','Starter\nchar SVM','Collection v1\nword SVM','Collection v2\nbest model','Weighted\nword SVM','DistilBERT\nepoch 2','DistilBERT +\nword SVM']
fig,ax=plt.subplots(figsize=(8,4));ax.plot(range(len(values)),values,marker='o',color='#245d91')
for i,value in enumerate(values):ax.annotate(f'{value:.1%}',(i,value),xytext=(0,8),textcoords='offset points',ha='center')
ax.set_xticks(range(len(values)),labels);ax.set_ylabel('Accuracy on fixed starter development set')
ax.set_ylim(.60,.9);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/'fixed_development_comparison.png',dpi=200);plt.close(fig)
manifest=json.loads((ROOT/'data/v3/manifest.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(8,3.5))
for ax,key,title in zip(axes,['labels','splits'],['Publisher balance','Immutable headline-group splits']):
 counts=manifest[key];ax.bar(counts.keys(),counts.values(),color=['#245d91','#c26b30','#498061'][:len(counts)])
 ax.set_title(title);ax.set_ylabel('Unique headlines')
 for i,v in enumerate(counts.values()):ax.text(i,v,f'{v:,}',ha='center',va='bottom',fontsize=9)
 ax.set_ylim(0,max(counts.values())*1.16)
fig.tight_layout();fig.savefig(out/'dataset_overview.png',dpi=200);plt.close(fig)
print('Created figures in',out)
