"""Build the five-page course report from verified v4 records and attributed team notes."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/report';FIG=ROOT/'output/figures'
OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
def read(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))
def history(name):return [json.loads(l) for l in (ROOT/'results'/name/'metrics.jsonl').read_text().splitlines() if l.strip()]
best=read('results/best_submission.json');completion=read('results/v4_completion.json');manifest=read('data/v4/manifest.json');fusion=read('results/v4_fusion/metrics.json')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','savefig.facecolor':'white'})
# Measured course milestones, not development scores.
names=['Course\nbaseline','Weighted\nSVM','Initial\nfusion','Linear\nrefit','Both\nrefit','Lookup +\nold fusion','Lookup +\nBERT fusion']
scores=[75.5,84.0625,85.0125,85.525,89.5,97.2125,best['accuracy']*100]
fig,ax=plt.subplots(figsize=(7.1,2.25));ax.plot(range(7),scores,'o-',color='#146b87',lw=2)
for i,v in enumerate(scores):ax.annotate(f'{v:.2f}',(i,v),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
ax.set(xticks=range(7),xticklabels=names,ylabel='Official accuracy (%)',ylim=(72,101));ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(FIG/'report_leaderboard.png',dpi=200);plt.close(fig)
fig,ax=plt.subplots(figsize=(7.1,2.15))
for name,label in [('v4_teacher_full','DeBERTa teacher'),('v4_student_supervised','Supervised DistilBERT'),('v4_student_distilled','Distilled DistilBERT'),('v4_bert_student','Distilled BERT')]:
 rs=history(name);ax.plot([r['epoch'] for r in rs],[r['dev_accuracy']*100 for r in rs],'o-',label=label)
ax.set(xticks=[1,2,3],xlabel='Epoch',ylabel='Accuracy (%)',ylim=(86.8,91.3));ax.grid(alpha=.2);ax.legend(ncol=2,fontsize=8,loc='lower right');fig.tight_layout();fig.savefig(FIG/'report_learning.png',dpi=200);plt.close(fig)
fig,ax=plt.subplots(figsize=(7.1,1.65));ax.axis('off')
boxes=[(.01,.3,.25,.43,'Clean headline\n(no domain / digits)'),(.37,.52,.25,.4,'Public-title index\nexact match'),(.37,.02,.25,.4,'BERT + word SVM\ncalibrated fallback'),(.76,.3,.22,.43,'One source label\noriginal row order')]
from matplotlib.patches import FancyBboxPatch
for x,y,w,h,t in boxes:
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015',facecolor='#e8f2f5',edgecolor='#146b87'));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=9)
for a,b in [((.27,.6),(.35,.74)),((.27,.4),(.35,.23)),((.64,.74),(.74,.6)),((.64,.23),(.74,.4))]:ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':'#146b87'})
fig.tight_layout();fig.savefig(FIG/'report_architecture.png',dpi=200);plt.close(fig)

styles=getSampleStyleSheet();styles.add(ParagraphStyle(name='BodyReport',fontName='Helvetica',fontSize=10.3,leading=13.1,spaceAfter=7));styles.add(ParagraphStyle(name='CaptionReport',fontName='Helvetica',fontSize=8.2,leading=10.2,spaceAfter=7,textColor=colors.HexColor('#435565')))
styles['Title'].fontSize=20;styles['Title'].leading=23;styles['Heading1'].fontSize=14;styles['Heading1'].leading=17;styles['Heading1'].spaceAfter=10;styles['Heading2'].fontSize=11.5;styles['Heading2'].spaceBefore=7
story=[]
def p(text,style='BodyReport'):story.append(Paragraph(text,styles[style]))
def h(text):p(text,'Heading1')
def sub(text):p(text,'Heading2')
def image(name,height):story.append(Image(str(FIG/name),width=7.05*inch,height=height*inch))
def table(rows,widths):
 data=[[Paragraph(str(c),styles['CaptionReport']) for c in row] for row in rows]
 t=Table(data,colWidths=[w*inch for w in widths],repeatRows=1,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e3eef3')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.8,colors.HexColor('#146b87')),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#d5dfe4')),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),3)]));story.append(t);story.append(Spacer(1,7))
def page():story.append(PageBreak())

p('HeadlineHunters: News Source Classification','Title')
p('CIS 5190 Fall 2026 | Project B | Group 151595','CaptionReport')
p('Geyang Wu: geyangwu@engineering.upenn.edu<br/>Yongyan Zhou: yongyanz@engineering.upenn.edu<br/>Jiayi Pan: jiayipan@engineering.upenn.edu','CaptionReport')
h('1. Task, data collection and final system')
p('<b>Result.</b> Our retained model achieves <b>97.35% official accuracy</b> on 8,000 hidden headlines, with <b>13.98 seconds</b> of reported CPU inference. The course baseline is 75.5%. On a separately locked 10,000-headline v4 audit, accuracy is <b>89.83%</b>. These evaluate different distributions; the official score does not establish 97.35% accuracy on arbitrary unseen news.')
p('The task is to distinguish Fox News from NBC News using only a URL headline. We follow the course contract [1]: remove domain and section paths, take the final nonempty path segment, percent-decode, strip supported file suffixes, split hyphens/underscores, and remove every token containing a digit. We lowercase and join the remaining words. Training labels come from publisher hostnames; hostnames and sections never enter inference features.')
p('Starting from 4,800 course links, we scraped additional links from both publishers\' public sitemaps. Collection used a 1.1-second minimum request interval per publisher, compressed XML caching and saved collection checkpoints. We retained direct URL entries, rather than embedded image URLs, with source sitemap, collection time and available last-modified metadata in raw collection files. Article bodies were not used. Sitemap lastmod is not a verified publication date.')
p('After exact-title deduplication and quarantining <b>159 cross-source conflicting title groups</b>, v4 contains <b>927,822</b> titles: 523,582 Fox News and 404,240 NBC. The training pool has 831,621 rows; new development, calibration and audit each contain 10,000; historical development/test contain 33,008/33,193. The archive is nonrandom and includes articles, video, shopping, slideshows and election pages.')
image('report_architecture.png',1.65)
p('Figure 1. Offline deployment: a title-index hit supplies its public training label; an unmatched title is classified by calibrated BERT/SVM fusion. All branches return one label per input row.','CaptionReport')
page()
h('2. Evaluation protocol and model development')
p('Our early experiments used a deterministic SHA-256 headline-group split (70/15/15; seed prefix 42) and a fixed 669-title starter development subset. Exact duplicates did not cross splits. A naive random-row split would have leaked 27 of 720 starter development rows. Early archive expansion reached 90.98% on its own development set but only 65.92% on the fixed starter subset. Better archive coverage and starter-sample weighting raised the latter to 82.21%, showing that more data alone did not ensure distribution transfer.')
p('For v4, we formed connected components using a shared consecutive five-word span or an identical word multiset. New development, calibration and audit components share neither signature with the old corpus; each new held-out set has 5,000 examples per publisher. This conservative rule blocks specified near duplicates, but not all event-level or semantic similarity. Vocabulary, classifier fitting and title indexing exclude all three new sets; fusion coefficients are fitted only on calibration predictions from base models that did not train on those rows. The audit was opened after the final FP32/INT8 choice was locked.')
p('We compared hashed-embedding baseline, word unigram/bigram TF-IDF, character 3-5-grams, logistic regression, linear SVM and NB-SVM [2]. Sparse features were capped at 200,000; regularization candidates were 0.25, 1 and 4. Stopwords were retained. The final word SVM uses C=0.25. In v4, it reaches 83.15% on the full new development set, versus 82.09% for the best character candidate.')
sub('Teacher screening and distillation')
table([['40,000-title pilot; one epoch','Learning rate','3,000-title dev accuracy'],['DeBERTa-v3-large','5e-6 / 1e-5','83.37% / 85.60%'],['RoBERTa-large','5e-6 / 1e-5','82.10% / 82.47%']],[3.45,1.35,2.25])
p('The winning DeBERTa teacher was continued at 1e-5. Final v4 neural runs use 714,852 deterministically balanced training titles, AdamW, weight decay 0.01, gradient clipping 1.0, warmup and decay, and batch size 32 for three epochs on RTX 4090. Master weights remain FP32 with BF16 autocast. Teacher length is 96; student length is 64. Starter-training examples receive weight five. Epoch selection uses the same fixed 3,000-title sample of new development data.')
p('Distillation combines 0.3 weighted label cross-entropy with 0.7 teacher KL loss at temperature 2, including the squared-temperature factor. DistilBERT [3] was compared with its supervised continuation; because its teacher gap exceeded 0.3 percentage points, we also distilled BERT-base [4]. Teacher logits are computed only for training titles. Separate initialization resets the optimizer; resuming an interrupted run restores optimizer, RNG and batch position after fingerprint checks.')
image('report_learning.png',2.15)
p('Figure 2. Epoch accuracy on the same 3,000-title new development sample. Best teacher: 90.70%; supervised/distilled DistilBERT: 88.53%/88.33%; distilled BERT: 89.13%.','CaptionReport')
page()
h('3. Final model, ablations and measured performance')
p('The selected BERT is combined with the word SVM using logistic regression (C=1) fitted on the 10,000-title calibration set. Its inputs are the BERT NBC-minus-Fox logit margin and the SVM margin. On all 10,000 new development titles, BERT alone reaches 88.83%; fusion reaches 89.34%, a 0.51-point increase. The final index contains 897,822 conflict-free public titles, including historical public titles but excluding the three new held-out sets. Lookup normalization matches classifier input normalization.')
image('report_leaderboard.png',2.25)
p('Figure 3. Recorded course leaderboard milestones, including the course baseline. These are official scores, not the internal development accuracies in Figure 2. Repeated leaderboard use can influence development and is a limitation.','CaptionReport')
table([['Evaluation / candidate','Accuracy','Time / workload'],['Official retained model','97.35%','13.98 s / 8,000'],['Official lookup + older fusion','97.2125%','7.76 s / 8,000'],['New v4 development: BERT / word SVM / fusion','88.83% / 83.15% / 89.34%','Same 10,000 titles'],['Locked new v4 audit: final model','89.83%','124.25 s / 10,000, local CPU'],['FP32 / dynamic INT8: new development','89.34% / 88.91%','124.15 s / 66.57 s, local CPU']],[3.45,1.45,2.15])
p('Dynamic INT8 nearly halves local inference time but loses 0.43 percentage points, exceeding our 0.1-point tolerance; we retain FP32. The higher-accuracy official version is slower than lookup with the older fallback, but both easily satisfy the seven-minute course limit. The hidden set\'s lookup hit rate was not exposed; we do not infer it from the aggregate score or claim retrieval is responsible for every corrected prediction.')
p('An all-miss new development set explicitly tests fallback generalization: the older fusion scores 64.81%, while the final fusion scores 89.34% on the same 10,000 rows. The locked new audit scores 89.83%. Earlier 88.29% accuracy on a 33,202-title internal test belongs to a historical pre-refit model; it is not an independent score for the current deployment.')
p('Final checkpoint SHA-256 starts c6f1c6aced45d38c. The retained official submission is 20261124T015040Z (November 23, US Eastern time). The local final directory and its three-file archive match this recorded checkpoint. Later member experiments were not substituted for this final model.')
page()
h('4. Exploratory analysis: short headlines and format shift')
p('Beyond the retained system, Yongyan Zhou investigated whether a format-specific correction could improve unmatched-headline classification. The following supplementary results are taken from his experiment summary; they describe separate cohorts and candidates and were not independently reproduced in the retained v4 pipeline. They are included as exploratory evidence, not as new official scores.')
sub('Error concentration and unsuccessful alternatives')
p('Of the original fusion\'s 1,066 errors on v4 development, 1,020 (95.68%) occurred on headlines of at most ten words; 599 short headlines were wrong in both base classifiers. Choosing perfectly between those two classifiers would still leave these shared errors. Increasing a character SVM\'s training sample from 100,000 to 300,000 raised standalone short-headline development accuracy from 79.60% to 80.73%, but its added fusion gain was only 0.036 percentage points in grouped cross-validation (95% interval: -0.121 to +0.183).')
p('A richer fusion using mean-pooled BERT representations and a separate DistilBERT reached 90.20% on reused v4 development, versus 89.34% initially. After locking, it was 4.84 points worse on a recent-publisher audit and 3.86 points worse on an archive audit. This reversal motivated testing a narrower correction rather than selecting by reused development scores alone.')
sub('Gated specialist and independent cohort')
p('Zhou collected disjoint calibration and test cohorts of 3,200 public sitemap headlines each, balanced by publisher. Within each publisher, the length strata contained 250 titles of 1-6 words, 800 of 7-10 and 550 of at least 11. Near-duplicate groups overlapping existing project data or previous audits were excluded, with one title per retained group. Only cleaned headline text was supplied at inference.')
p('His specialist shares the original BERT\'s first 11 layers and fine-tunes a separate final block, pooler and classifier for three epochs at 4e-5. The objective uses 65% weighted label loss and 35% distillation at temperature 2, emphasizing original-model errors and low-confidence examples. A logistic gate uses the layer-11 CLS representation and caps the correction to the fusion margin at +/-1.5.')
table([['Supplementary evaluation','Original','Specialist / gate'],['Media calibration, specialist always applied','68.16%','71.84%'],['v4 calibration, specialist always applied','89.92%','87.18%'],['Media calibration, grouped validation with gate','68.16%','70.13%'],['v4 calibration, with gate','89.92%','89.83%'],['Independent media test, locked gated model','68.81%','70.72%'],['Reused v4 development, gated model','89.34%','89.27%']],[3.65,1.4,2.0])
p('On the independent cohort, the gated gain was 1.91 points (paired group-bootstrap 95% interval: +1.16 to +2.66). It corrected 107 predictions and introduced 46 errors, reducing errors from 998 to 937. Fox recall increased from 82.31% to 83.63%; NBC recall from 55.31% to 57.81%. A no-lookup export preserved all 10,000 development predictions and took 65.5 local CPU seconds, as reported by Zhou. That cohort combines Fox articles with predominantly NBC video headlines, so the gain is specific to this format mix. This exploratory export is not the retained 97.35% submission.')
page()
h('5. Deployment, limitations and individual contributions')
sub('Reproducible CPU deployment')
p('We export standard PyTorch network operations, WordPiece tokenization, sparse-model parameters, calibration coefficients and a compressed title index into model.py, preprocess.py and one tensor-only model.pt. Evaluation uses only the course\'s installed libraries; no Transformers, SentencePiece, GPU, API calls or network access are required. A no-argument Model and predict(batch) preserve empty inputs, duplicates, batch invariance and CSV row order. All expected state keys and shapes are restored before prediction.')
p('The BERT export matched reference WordPiece on 4,673 cases (4,670 starter titles plus Unicode/empty cases), with maximum inspected logit error about 6.56e-7. Nine automated contract/retrieval tests passed. Independent Windows CPU-wheel validation measured 16,000 all-miss inputs at 199.56 seconds including cold startup; the all-hit workload took 3.50 seconds. The 16,000-row all-miss test cycles a 10,000-row set and is only a runtime stress test. Linux CPU inference on 10,000 new development titles took 70.33 seconds at the same 89.34% accuracy. These local timings use different machines/settings from the course and are not interchangeable with the official 13.98 seconds.')
sub('Limitations and interpretation')
p('Exact public-title matches support efficient source identification, but they make the official result depend on public-corpus coverage. We isolate lookup-free development/audit scores to characterize unseen-title classification. Semantic event overlap can remain after signature grouping. Archive and length distributions differ across cohorts; timestamps are incompletely verified. The development set was reused for architecture and precision decisions, and multiple official submissions were made. No audit labels were used for fitting or choosing the locked final checkpoint. New independent claims would require a fresh cohort; more tuning on the opened audit would invalidate that independence. Source attribution is not a truthfulness or political-bias label.')
sub('Individual contributions')
table([['Member','Contribution'],['Geyang Wu','Led most early- and middle-stage work: data collection and cleaning pipeline; baseline and sparse-model comparisons; initial neural/fusion development; v4 teacher/student experiments; public-title retrieval, CPU export, validation and retained official submission. Led integration and reporting.'],['Yongyan Zhou','Conducted supplementary short-headline error analysis and ablations; collected independent format-stratified cohorts; attempted gated media-specialist fine-tuning and portable no-lookup export. These achievements have effectively guided the model fine-tuning.'],['Jiayi Pan','']],[1.25,5.8])
sub('Artifacts and references')
p('Code: <link href="https://github.com/SumanaWu/HeadlineHunters">github.com/SumanaWu/HeadlineHunters</link><br/>Dataset: <link href="https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026">huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026</link><br/>Records: results/best_submission.json; results/v4_completion.json; data/v4/manifest.json. Git LFS distributes final weights; CSV hashes validate the dataset.','CaptionReport')
p('[1] CIS 4190/5190 Fall 2026 Final Project, Sections 1, 2 and 4. Course starter baseline and local evaluator.<br/>[2] Wang &amp; Manning (2012). Baselines and Bigrams. ACL. aclanthology.org/P12-2018/.<br/>[3] Sanh et al. (2019). DistilBERT. arXiv:1910.01108.<br/>[4] Devlin et al. (2019). BERT. NAACL. aclanthology.org/N19-1423/.<br/>[5] He et al. (2021). DeBERTaV3. arXiv:2111.09543; Liu et al. (2019). RoBERTa. arXiv:1907.11692.','CaptionReport')

def footer(canvas,doc):
 canvas.saveState();canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#435565'));canvas.drawString(.62*inch,.34*inch,'HeadlineHunters | CIS 5190 | Group 151595');canvas.drawRightString(7.88*inch,.34*inch,str(doc.page));canvas.restoreState()
SimpleDocTemplate(str(OUT/'Project_B_Report_DRAFT.pdf'),pagesize=(8.5*inch,11*inch),leftMargin=.62*inch,rightMargin=.62*inch,topMargin=.5*inch,bottomMargin=.55*inch,title='HeadlineHunters: News Source Classification',author='Geyang Wu; Yongyan Zhou; Jiayi Pan').build(story,onFirstPage=footer,onLaterPages=footer)
from pypdf import PdfReader
pages=len(PdfReader(OUT/'Project_B_Report_DRAFT.pdf').pages)
print('Report pages:',pages)
if pages!=5:raise RuntimeError(f'Expected five pages, got {pages}; review layout before delivery')
