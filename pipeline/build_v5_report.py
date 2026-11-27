"""Build the editable five-page course report from verified v5 results."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from build_editable_report import ROOT, render
from v5_policy import officially_met, target_percent

RESULTS = ROOT/'results'
OUT = ROOT/'output/report'
FIG = ROOT/'output/figures'
BASELINE = 75.5


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def leaderboard_plot(official):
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
    path = FIG/'report_v5_leaderboard.png'
    chart.save(path)
    return path


def main(destination, pdf=None):
    official = [r for r in load(RESULTS/'v5_official.json').values() if r['status']=='complete']
    best = max(official,key=lambda r:(r['Accuracy'],-r['Total infer (s)']))
    profiles = RESULTS/'v5_remaining_ablations.json'
    ablations = load(profiles) if profiles.exists() else {}
    score = best['Accuracy']*100
    best_name = 'v5 Batch B coverage' if 'batch_b' in best['candidate'] else (
        'v5 combined' if 'combined' in best['candidate'] else 'v5 coverage')
    index_size = 1438545 if 'batch_b' in best['candidate'] else 1241173
    pending = (f'The result meets our {target_percent()}% target.' if officially_met(best['Accuracy']) else
               f'The {target_percent()}% target remains open.')
    items = []

    def p(text,style='BodyReport'):
        items.append({'type':'paragraph','style':style,'text':text})

    def h(text):
        p(text,'Heading1')

    def sub(text):
        p(text,'Heading2')

    def caption(text):
        p(text,'CaptionReport')

    def table(rows,widths):
        items.append({'type':'table','rows':rows,'widths':widths})

    def picture(path,height):
        items.append({'type':'image','file':str(path),'width':7.05,'height':height})

    def page():
        items.append({'type':'break'})

    p('HeadlineHunters News Source Classification','Title')
    caption('CIS 5190 Fall 2026 · Project B · Group 151595')
    caption('Geyang Wu · geyangwu@engineering.upenn.edu<br/>Yongyan Zhou · yongyanz@engineering.upenn.edu<br/>Jiayi Pan · jiayipan@engineering.upenn.edu')
    h('Task and data collection')
    p(f'The best verified submission, <b>{best_name}</b>, reaches <b>{score:.4f}% official accuracy</b> '
      f'and <b>{best["Total infer (s)"]:.2f} seconds</b> of CPU inference on the course leaderboard. '
      f'The provided baseline achieved 75.5%. {pending} The benchmark uses a fixed, hidden collection of 8,000 headline-only inputs.')
    p('We classify Fox News and NBC News using the last URL path segment. The course preprocessing removes the domain and section, percent-decodes the final segment, strips supported file suffixes, splits on hyphens and underscores, and drops every token containing a digit. We lowercase the retained words. For example, the tail new-york-district-3-results becomes new york district results. Publisher hostnames provide source labels. Model inputs contain the resulting words.')
    p('Starting with 4,800 course URLs, we collected additional links from both publishers’ public sitemaps. The crawler followed sitemap indexes and retained direct article and media URLs with their source sitemap, collection time, and available last-modified metadata. We cached compressed responses, spaced requests by at least 1.1 seconds per publisher, and recorded failures. Publisher metadata supports provenance and analysis. Article bodies were outside the training inputs.')
    table([['Frozen snapshot','Fitting pool','New development / calibration / audit','Lookup titles'],
           ['v4','831,621','10,000 / 10,000 / 10,000','897,822'],
           ['v5 Batch A','1,174,976','10,000 / 10,000 / 10,000','1,241,173'],
           ['v5 Batch B index experiment','197,534 additional eligible titles','Retains Batch A holdouts','1,438,545']],
          [1.70,1.85,2.32,1.18])
    p('Batch A found 249,062 new Fox and 129,524 new NBC titles after merge and conflict cleanup, before held-out and quarantine allocation. Batch B added eligible Fox titles from previously unprocessed archive sitemaps. The NBC follow-up yielded no new eligible titles. The Batch B trial uses a separately frozen index.')
    picture(FIG/'report_architecture.png',1.65)
    caption('Figure 1. Offline flow from the cleaned headline to an exact public-title match or a calibrated BERT and word SVM fallback.')

    page()
    h('Evaluation protocol and model development')
    p('We normalized and deduplicated titles, then quarantined equal normalized titles with conflicting source labels. For the new evaluation splits, we grouped titles by identical word multisets or shared consecutive five-word spans. We sampled whole groups, reserved 5,000 examples from each publisher per split, and excluded the new development, calibration, and audit groups from base fitting and title lookup. These string-level rules leave some semantic event overlap possible.')
    p('Early experiments compared a hashed neural baseline, word and character TF-IDF, logistic regression, linear SVM and NB-SVM. Archive-only development scores overstated transfer to the fixed starter subset. Better historical coverage and starter weighting improved that subset. The v4 teacher experiments compared DeBERTa and RoBERTa before distilling DistilBERT and BERT. The retained v4 student and word SVM were combined through a logistic fit on separate calibration predictions.')
    p('For v5 we ran matched 100,000-title pilots and used the same 10,000-title development set to choose learning rates. We expanded the selected DeBERTa and BERT configurations to 200,000 balanced examples. Training used an RTX 4090, AdamW, FP32 master weights, BF16 autocast, gradient clipping, warmup and decay, and effective batch size 64. The student used a maximum length of 64. Distillation used temperature 2, 30% label loss and 70% teacher KL loss. Its teacher scored only training examples.')
    table([['v5 training experiment','Development accuracy'],
           ['DeBERTa pilots at 5e-6 and 1e-5','75.19% / 77.75%'],
           ['BERT pilots at 1e-5 and 2e-5','76.57% / 77.60%'],
           ['DistilBERT pilot at 2e-5','76.61%'],
           ['Expanded DeBERTa teacher','82.27%'],
           ['Expanded supervised and distilled BERT','80.12% / 80.90%'],
           ['Word and character TF-IDF SVM, best C','73.54% / 72.17%'],
           ['Exported BERT and calibrated word-SVM fusion','80.91% / 81.28%']],
          [5.14,1.91])
    p('The word SVM uses unigram and bigram TF-IDF with up to 200,000 features. The character comparison uses within-word 3–5 grams. We chose the best regularization from 0.25, 1 and 4 on development data. The final v5 fusion used the selected word SVM and BERT score margins, with coefficients fitted only on calibration examples. The exported model scored 81.28% and led the comparison of v5 fallback options on development data.')
    training_path = RESULTS/'v5_followup_training.json'
    if training_path.exists():
        followup = load(training_path)
        rows = [
            ('v5_followup_bert_s314_a1_supervised','Seed 314 supervised'),
            ('v5_followup_bert_s314_a1_distilled','Seed 314 distilled'),
            ('v5_followup_bert_s42_a5_supervised','Seed 42 starter weight 5'),
            ('v5_followup_bert_s42_a10_supervised','Seed 42 starter weight 10'),
        ]
        if all(followup.get(key,{}).get('status')=='complete' for key,_ in rows):
            ordered = [f'{followup[key]["result"]["dev_accuracy"]*100:.2f}%' for key,_ in rows]
            p(f'On seed 314, distillation moved BERT from {ordered[0]} to {ordered[1]}. On seed 42, the '
              f'supervised starter weights 5 and 10 scored {ordered[2]} and {ordered[3]}, with '
              f'80.12% at weight 1. The small and inconsistent weighting gains favored keeping the reference weight.')
    ablation_rows = []
    for key,label in (('matched','Uniform control'),('short15','Short-title weight 1.5'),
                      ('oof15','Out-of-fold difficulty weight 1.5')):
        record = ablations.get(f'v5_half_epoch_{key}',{})
        if record.get('status')=='complete':
            scores = {epoch['epoch']:epoch['dev_accuracy'] for epoch in record['result']['epochs']}
            ablation_rows.append([label,f'{scores[.5]*100:.2f}%',f'{scores[1]*100:.2f}%'])
    if ablation_rows:
        sub('Matched weighting checks')
        p('We compared weighting on the same 100,000 training titles and inspected development accuracy at half an epoch and one epoch. Difficulty came from five grouped training folds, with extra weight for misclassified titles or those in the lowest confidence quintile of their fold.')
        table([['Weighting','Half epoch','One epoch'],*ablation_rows],[4.05,1.5,1.5])

    page()
    h('Official results and locked audit')
    p('The course reports accuracy and total CPU inference time on its fixed hidden headline set. We verified each result against the submission timestamp and the SHA-256 checksums of its three files. We used public data and fixed local splits to develop and validate the models before sending locally accepted candidates.')
    picture(leaderboard_plot(official),2.21)
    caption('Figure 2. Selected official accuracy milestones from the provided course baseline through v5.')
    rows = [['Course leaderboard version','Accuracy','CPU inference']]
    rows.append(['v4 retained','97.3500%','13.98 s'])
    for row in sorted(official,key=lambda x:x['timestamp']):
        variant = row['candidate'].replace(chr(92),'/').rsplit('/',1)[-1].replace('_',' ')
        rows.append([variant,f'{row["Accuracy"]*100:.4f}%',f'{row["Total infer (s)"]:.2f} s'])
    table(rows,[3.97,1.43,1.65])
    p('Batch A coverage reused the v4 fallback with the v5 index. The matching-index comparison with v5 combined changed only the fallback. Coverage led by 0.1625 percentage points, equal to 13 headlines at 8,000 examples. Enlarging the public index while retaining the v4 fallback raised the official score by 1.1375 percentage points and reduced reported inference time by 4.15 seconds.')
    p('On the independent 10,000-title v5 audit, v4 and the index-only Batch A candidate achieved 70.98%. The v5 combined candidate reached 82.15%, fixing 1,461 errors and introducing 344. Its paired group-bootstrap gain was 11.17 percentage points (95% interval 10.33 to 11.95). Recall was 80.22% for Fox and 84.08% for NBC. The local groups were excluded from lookup. The labeled mix of Fox articles and NBC videos creates a format confound and the official comparison favors the original fallback.')
    p('A post-freeze coverage probe sampled links from publisher section pages independently of the sitemap selection. Exact indexed matches rose from 47 of 262 in v4 to 113 of 262 in v5 Batch A. This measures a current public sample. The official hidden-set match rate remains unknown.')

    page()
    h('Exploratory error analysis and deployment')
    sub('Short headlines and format shift')
    p('Yongyan Zhou found that 1,020 of the 1,066 v4 development errors involved titles of ten words or fewer, and both base classifiers missed 599 of those short headlines. Expanding a character SVM from 100,000 to 300,000 training examples improved its standalone short-title score. Adding its margin to the fusion gained only 0.036 percentage points in grouped validation, with a 95% interval of −0.121 to +0.183.')
    p('A richer fusion using pooled BERT features and DistilBERT reached 90.20% on reused v4 development, compared with 89.34% previously. It then lost 4.84 points on a recent-publisher audit and 3.86 on an archive audit. Zhou tested a format specialist sharing eleven BERT layers, with a separately fine-tuned last block and a calibrated gate that capped its correction.')
    table([['Independent media cohort with 3,200 titles','Original','Gated specialist'],
           ['Accuracy','68.81%','70.72%'],
           ['Errors','998','937'],
           ['Fox recall','82.31%','83.63%'],
           ['NBC recall','55.31%','57.81%']], [3.95,1.55,1.55])
    p('The paired group-bootstrap improvement was 1.91 points (95% interval 1.16 to 2.66). The cohort mixed Fox articles with predominantly NBC videos, which limits the scope of the measured gain. Zhou’s offline three-file prototype preserved 10,000 development predictions and took 65.5 seconds of CPU inference in his local evaluator.')
    sub('CPU submission and profiling')
    p('We packaged model.py, preprocess.py and a tensor-only model.pt containing the network weights, vocabulary, linear terms and compressed title index. Inference uses PyTorch 2.9.1 on CPU, and returns one source label in original row order. It works without downloading weights or article content. We pressure-tested 8,000 and 16,000 rows under full, zero and 90% index hits, with three cold trials per workload on Windows and Ubuntu.')
    cpu_rows = [['16,000 all-miss rows, worst cold time','Windows','Ubuntu'],
           ['v4 retained','125.55 s','127.25 s'],
           ['v5 Batch A coverage','148.75 s','126.20 s'],
           ['v5 combined','118.20 s','125.56 s']]
    batch_path = RESULTS/'v5_batch_b_acceptance.json'
    if batch_path.exists():
        acceptance = load(batch_path)
        if acceptance.get('status')=='locally_accepted':
            cpu_rows.append(['v5 Batch B coverage',*(f'{acceptance["reports"][os]["worst_cold_s"]:.2f} s'
                                                   for os in ('windows','linux'))])
    table(cpu_rows,[4.11,1.47,1.47])
    p('The Batch A candidates satisfied the seven-minute CPU limit. The follow-up compared one, two and four threads, sequence limits of 64, 48 and 32, and feed-forward-only dynamic INT8. None cleared both the predefined speed and accuracy criteria on the fixed development set. We retained the FP32 configuration for course scoring.')
    cascade_path = RESULTS/'v5_cascade_gate.json'
    compact_path = RESULTS/'v5_compact_index.json'
    if cascade_path.exists() and compact_path.exists():
        cascade,compact = load(cascade_path),load(compact_path)
        peak_delta = compact['workloads']['all_hit_8000']['peak_rss_delta_bytes']/(1024**2)
        p(f'The sparse confidence gate was {cascade["status"].replace("_"," ")} by the grouped validation protocol. '
          f'The compact full-key index preserved ordered predictions on the three workloads and changed estimated '
          f'peak process memory by {peak_delta:+.0f} MiB in the 8,000-row all-hit case.')
    gpu_path = RESULTS/'v5_gpu_benchmark.json'
    if gpu_path.exists():
        gpu = load(gpu_path)
        bert = gpu.get('bert',{})
        if bert.get('status')=='complete':
            result = bert['promotion']
            p(f'The matched RTX 4090 benchmark kept 64 examples per optimizer update. The fastest BERT profile '
              f'changed median training throughput by {result["speedup"]*100:+.1f}% versus the original profile. '
              f'The quality gate selected {result["profile"].replace("_"," ")} for future uniformly weighted runs.')
    threads_path = RESULTS/'v5_cpu_threads.json'
    if threads_path.exists():
        threads = load(threads_path)
        p(f'Local CPU screening compared {", ".join(map(str,threads["screen_threads"]))} threads. '
          f'The matched latency and prediction checks selected {threads["selected_threads_for_local_tests"]} '
          f'threads for subsequent local testing.')

    page()
    h('Interpretation reproduction and contributions')
    p(f'The leading verified package contains <b>{index_size:,}</b> normalized public titles and records its training data and weights. '
      f'The official submission timestamp is <b>{best["timestamp"]}</b>. Its model checkpoint SHA-256 is '
      f'<b>{best["sha256"]["model.pt"][:16]}</b> (prefix). The complete hash is in the timestamped official record.')
    sub('What we learned')
    p('Coverage and fallback accuracy target different failure modes. The index expansion improved the official aggregate, and the newer fallback substantially improved classification on the locally held-out format mix. Their divergent rankings indicate that a development distribution must represent the deployment population for fallback selection. We cannot measure the official lookup hit rate from the released aggregate. The local hit-rate stress tests characterize latency under controlled workloads.')
    p('The corpus covers public URLs at different times and mixes articles and other publisher formats. Discovery changes as publisher pages and sitemaps change. Conservative near-duplicate grouping limits direct title overlap but does not remove all shared events. The A and B fingerprints, the official timestamps, and the recorded candidate hashes identify the exact evaluated artifacts. Further controlled analysis should include balanced article-only and video-only cohorts.')
    sub('Reproducing evaluation')
    p('Use the three files from the verified candidate archive as one package. Environment versions are pinned in the repository. Run the instructor’s eval_project_b.py with the package files and an evaluation CSV. CPU pressure-test JSON stores workload size, index hits, timings and peak RAM. The data package contains the frozen train, development, calibration and audit CSVs with SHA-256 checksums.')
    sub('Individual contributions')
    table([['Team member','Individual contribution'],
           ['Geyang Wu',f'Led data collection and cleaning, early baselines, sparse and neural model comparisons, teacher–student training, fusion, public-title retrieval, CPU export, and submission validation. His project iterations raised official accuracy from the 75.50% course baseline to {score:.4f}%, a gain of {score-BASELINE:.4f} percentage points. He led integration and reporting.'],
           ['Yongyan Zhou','Investigated short-title errors, expanded the character SVM, and tested pooled-feature fusion and a gated format specialist on separately collected cohorts. These achievements have effectively guided the model fine-tuning.'],
           ['Jiayi Pan','']], [1.37,5.68])
    sub('References and artifacts')
    caption('Course source. CIS 4190/5190 Fall 2026 Final Project, sections 1.5, 2.3.2 and 4, with the instructor’s evaluator and leaderboard.<br/>Methods. Wang and Manning (2012), Baselines and Bigrams. Devlin et al. (2019), BERT. Sanh et al. (2019), DistilBERT. He et al. (2021), DeBERTaV3.<br/>Artifacts. github.com/SumanaWu/HeadlineHunters, results/v5_official.json, results/v5_audit_comparison.json, and data/v5/a/manifest.json.')
    render(items,destination)
    if pdf is not None:
        from render_v5_pdf import render_pdf
        render_pdf(items,pdf)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUT/'Project_B_Report_DRAFT.docx')
    parser.add_argument('--pdf',type=Path)
    args=parser.parse_args()
    main(args.output,args.pdf)
