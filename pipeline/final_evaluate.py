"""One-shot independent internal test after selecting the final candidate on development data."""
import argparse,csv,importlib.util,json,time
from pathlib import Path
from sklearn.metrics import classification_report,confusion_matrix
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('submission');p.add_argument('csv');p.add_argument('output');args=p.parse_args()
started=time.monotonic();spec=importlib.util.spec_from_file_location('official_evaluator',ROOT/'Final Proj B/eval_project_b.py');ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
folder=Path(args.submission);module=ev._dynamic_import(str(folder/'model.py'),'final_student_model');prep=ev._dynamic_import(str(folder/'preprocess.py'),'final_preprocess')
model=ev._instantiate_model(module);model=ev._load_checkpoint(model,str(folder/'model.pt'))
targets,hidden=ev._hide_answers(args.csv);x,_=prep.prepare_data(hidden);assert len(x)==len(targets)
preds,total,avg=ev._predict_in_batches(model,list(x),32);assert len(preds)==len(targets)
result={'submission':str(folder),'csv':args.csv,'rows':len(x),'accuracy':ev.accuracy_robust(preds,targets),
 'total_infer_s':total,'avg_infer_ms':avg,'evaluation_wall_s':time.monotonic()-started,
 'confusion_matrix_FoxNews_NBC':confusion_matrix(targets,preds,labels=['FoxNews','NBC']).tolist(),
 'classification_report':classification_report(targets,preds,labels=['FoxNews','NBC'],output_dict=True)}
path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2))
with path.with_suffix('.predictions.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['headline','target','prediction']);w.writerows(zip(x,targets,preds))
print(json.dumps(result,indent=2),flush=True)
