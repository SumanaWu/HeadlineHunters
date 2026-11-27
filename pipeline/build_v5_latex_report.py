"""Create the course report from the supplied LaTeX template and measured results."""
import argparse
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from v5_policy import approved_gpu_profile, missing_correct, officially_met, target_percent


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'results'
BASELINE = 75.5


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def leaderboard_plot(official, path):
    points = [('Course','baseline',BASELINE),('Weighted','SVM',84.0625),
              ('Refit','fusion',89.5),('v4','retained',97.35),
              ('v5','combined',98.325),('v5','coverage',98.4875)]
    batch_b = next((row for row in official if 'batch_b' in row['candidate']),None)
    if batch_b:
        points.append(('v5','batch B',batch_b['Accuracy']*100))
    compact = next((row for row in official if row['candidate'].replace(chr(92),'/').endswith('/compact')),None)
    if compact:
        points.append(('v5','compact',compact['Accuracy']*100))
    chart = Image.new('RGB',(1400,438),'white')
    draw = ImageDraw.Draw(chart)
    font_dir = Path('C:/Windows/Fonts')
    font = ImageFont.truetype(str(font_dir/'arial.ttf'),25)
    bold = ImageFont.truetype(str(font_dir/'arialbd.ttf'),25)
    left, right, top, bottom = 94, 1285, 44, 315
    def y(value):
        return bottom-(value-73)*(bottom-top)/28
    for value in (75,80,85,90,95,100):
        draw.line((left,y(value),right,y(value)),fill='#d9e3e8',width=2)
        draw.text((left-14,y(value)),f'{value}%',font=font,fill='#343e46',anchor='rm')
    axes = [(left+38+i*(right-left-76)/(len(points)-1),y(score))
            for i,(_,_,score) in enumerate(points)]
    draw.line(axes,fill='#146782',width=5)
    for (x, py),(label,sub,score) in zip(axes,points):
        draw.ellipse((x-7,py-7,x+7,py+7),fill='#146782')
        draw.text((x,py-12),f'{score:.4f}'.rstrip('0').rstrip('.')+'%',font=bold,fill='#164f66',anchor='mb')
        draw.text((x,bottom+19),label,font=font,fill='#343e46',anchor='mt')
        draw.text((x,bottom+49),sub,font=font,fill='#343e46',anchor='mt')
    chart.save(path)


def build(output):
    history = [item for item in load(RESULTS/'v5_official.json').values() if item['status']=='complete']
    history.sort(key=lambda item:item['timestamp'])
    best = max(history,key=lambda item:(item['Accuracy'],-item['Total infer (s)']))
    names = {'v5_combined_package':'v5 A combined','v5_coverage_package':'v5 A coverage',
             'v5_batch_b_coverage':'v5 B coverage','compact':'v5 compact index'}
    def name(item):
        return names[Path(item['candidate'].replace(chr(92),'/')).name]
    score = best['Accuracy']*100
    target = (f'The result meets our {target_percent()}\\% target.' if officially_met(best['Accuracy']) else
              f'The result is {missing_correct(best["Accuracy"],8000)} correct predictions short of the {target_percent()}\\% target.')
    index = RESULTS/'v5_compact_index.json'
    cascade = RESULTS/'v5_cascade_gate.json'
    speed = []
    if cascade.exists():
        report = load(cascade)
        if 'dev_speedup' in report:
            speed.append(f'The grouped sparse gate changed development latency by '
                         f'{-report["dev_speedup"]*100:+.1f}\\% at an accuracy change of '
                         f'{report["dev_accuracy_delta"]*100:+.2f} points. This was a local screen.')
    if index.exists():
        workloads = load(index)['workloads']
        memory = -workloads['all_hit_8000']['peak_rss_delta_bytes']/(1024**2)
        timing = -workloads['90pct_hit_8000']['inference_delta_s']
        speed.append(f'The compact full-key index preserved all ordered predictions on matched Windows workloads, '
                     f'reducing all-hit peak memory by {memory:.0f} MiB and 90\\%-hit inference time by {timing:.2f} seconds.')
    gpu = RESULTS/'v5_gpu_benchmark.json'
    if gpu.exists():
        profile = load(gpu).get('bert',{})
        if profile.get('status')=='complete':
            decision = profile['promotion']
            selected = approved_gpu_profile(profile).replace('_',' ')
            speed.append(f'The fastest matched BERT training profile changed throughput by {decision["speedup"]*100:+.1f}\\%. '
                         f'The accuracy-first rule selected {selected} for future BERT training.')
    ablation = RESULTS/'v5_remaining_ablations.json'
    weighting = ''
    if ablation.exists():
        trials = load(ablation)
        chosen = ('matched','short15','oof15')
        if all(trials.get(f'v5_half_epoch_{label}',{}).get('status')=='complete' for label in chosen):
            results = [next(r['dev_accuracy'] for r in trials[f'v5_half_epoch_{label}']['result']['epochs']
                            if r['epoch']==1) for label in chosen]
            weighting = ('A matched one-epoch experiment scored '
                         + ', '.join(f'{value*100:.2f}\\%' for value in results)
                         + ' for uniform, short-title and out-of-fold difficulty weighting, respectively.')
    substitutions = {
        'BEST_ACC':f'{score:.4f}', 'BEST_TIME':f'{best["Total infer (s)"]:.2f}',
        'TARGET_TEXT':target,'BEST_NAME':name(best),'OFFICIAL_STAMP':best['timestamp'],
        'GAIN':f'{score-75.5:.4f}','SPEED_TEXT':' '.join(speed),'ABLATION_TEXT':weighting,
        'OFFICIAL_ROWS':'\n'.join(
            f'{name(item)} & {item["Accuracy"]*100:.4f}\\% & {item["Total infer (s)"]:.2f} s \\\\'
            for item in history),
    }
    compact_official = next((row for row in history if name(row)=='v5 compact index'),None)
    substitutions['COMPACT_OFFICIAL'] = (
        f'The compact index achieved {compact_official["Accuracy"]*100:.4f}\\% at '
        f'{compact_official["Total infer (s)"]:.2f} seconds, the fastest official run among the tied candidates.'
        if compact_official else 'A was the faster of the tied official candidates available at this stage.')
    acceptance = RESULTS/'v5_compact_acceptance.json'
    substitutions['COMPACT_CPU']=''
    if acceptance.exists() and (cold:=load(acceptance).get('worst_cold_s')):
        substitutions['COMPACT_CPU'] = f'v5 compact index & {cold["windows"]:.2f} s & {cold["linux"]:.2f} s \\\\'
    supplied = (ROOT/'template').read_text(encoding='utf-8-sig')
    preamble, marker, _ = supplied.partition(r'\begin{document}')
    if not marker:
        raise ValueError('Expected a LaTeX document template')
    body = (ROOT/'pipeline/v5_report_body.latex').read_text(encoding='utf-8')
    body = re.sub(r'@@([A-Z_]+)@@',lambda match:substitutions[match.group(1)],body)
    output.mkdir(parents=True,exist_ok=True)
    leaderboard_plot(history,output/'v5_official_accuracy.png')
    source = output/'Project_B_Report_DRAFT.tex'
    source.write_text(preamble+r'''
\usepackage{graphicx,booktabs,tabularx}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\renewcommand{\arraystretch}{1.13}
\begin{document}
'''+body+'\n\\end{document}\n',encoding='utf-8')
    print(source)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    build(parser.parse_args().output)
