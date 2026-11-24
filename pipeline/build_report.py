"""Render a five-page working report using measured results only."""
import json
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'output/report';out.mkdir(parents=True,exist_ok=True)
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='BodyTextCustom',fontName='Helvetica',fontSize=10.5,leading=13,spaceAfter=6))
styles.add(ParagraphStyle(name='SmallCustom',fontName='Helvetica',fontSize=8.5,leading=11,spaceAfter=6))
styles['Title'].fontSize=19;styles['Title'].leading=23
styles['Heading1'].fontSize=14;styles['Heading1'].spaceAfter=10
story=[]
def p(text,style='BodyTextCustom'):story.append(Paragraph(text,styles[style]))
def heading(text):p(text,'Heading1')
def table(data,widths=None):
 t=Table(data,colWidths=widths,hAlign='LEFT');t.setStyle(TableStyle([
 ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#245d91')),('TEXTCOLOR',(0,0),(-1,0),colors.white),
 ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTNAME',(0,1),(-1,-1),'Helvetica'),('FONTSIZE',(0,0),(-1,-1),9),
 ('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#cbd3db'))]))
 story.append(t);story.append(Spacer(1,10))
manifest=json.loads((ROOT/'data/v3/manifest.json').read_text())
p('HeadlineHunters: News Source Classification','Title')
p('CIS 5190 Fall 2026 | Project B | Group 151595','SmallCustom')
p('<b>WORKING DRAFT.</b> Measured models and data are versioned. Member names, actual contributions, and the course report template remain to be supplied.','SmallCustom')
heading('1. Problem and data collection')
p('We predict whether a news URL headline originated from Fox News or NBC News. The evaluator removes the domain, all section paths, and every headline token containing a digit. We therefore model the remaining headline words, rather than hostnames or article identifiers. Our objective is to improve classification accuracy while keeping offline CPU inference within the course limit of seven minutes.')
p('The course provides 4,800 links. Additional collection is required. We used public publisher sitemaps, with approximately one new request per second per publisher, cached XML, and resumable collection. We extracted direct article URL entries, avoiding image URLs embedded in the same XML. Coverage includes articles, videos, shopping recommendations and election-result pages. No article bodies or images were used as model features.')
p(f'After combining the starter and frozen collection snapshots, normalizing headlines, merging duplicates and quarantining 37 contradictory headline groups, the final published corpus contains <b>{manifest["unique"]:,} unique headlines</b>: {manifest["labels"]["FoxNews"]:,} FoxNews and {manifest["labels"]["NBC"]:,} NBC. The original 4,800 URLs reduce to 4,670 unique headlines. Sitemap coverage is not a random sample of all news.')
story.append(Image(str(ROOT/'output/figures/dataset_overview.png'),width=6.9*inch,height=3.02*inch))
v4_path=ROOT/'data/v4/manifest.json'
if v4_path.exists():
 v4=json.loads(v4_path.read_text(encoding='utf-8')); counts=v4['counts']
 p(f'Windows collection v4 contains {sum(counts.values()):,} conflict-free headlines, including {counts["train"]:,} training rows and 10,000 rows each for new development, calibration and final audit. Connected headline groups sharing a five-word span or identical word multiset are isolated; new held-out groups share no such signature with the old corpus. The published dataset remains v3 until v4 publication is verified.','SmallCustom')
p('Figure 1. Publisher balance and immutable headline-group splits in the final published collection v3.','SmallCustom')
story.append(PageBreak())
heading('2. Preprocessing and evaluation protocol')
p('For a full training URL, we infer the source label from an allowed publisher hostname. Input construction follows the course evaluator: take the final nonempty path segment, percent-decode it, strip HTML/PHP-style extensions, split on hyphens and underscores, and delete each token containing a digit. We then lowercase and join words with spaces. The resulting input contains neither source metadata nor section names. All 221,667 published dataset URLs were checked against the official hidden-input transformation, with zero input mismatches.')
p('Cleaning for training is separate from inference. We merge exact normalized headline duplicates and quarantine headlines assigned to both publishers. At inference, every CSV row is retained in its original order, including empty normalized titles. Cleaning must never silently shorten or reorder the evaluator input.')
p('Each normalized headline receives a stable SHA-256 hash of the seed prefix "42:" and its hyphenated text. The first 16 hexadecimal digits modulo 100 allocate 70% of groups to training, 15% to development and 15% to an independent internal test set. New collection follows the same rule. Exact duplicates cannot cross partitions, although related events, templates and near duplicates can remain. A naive seed-42 random-row split would place 27 of 720 starter development examples in exact overlap with training; our stable group split has zero such overlap. During model comparison, vocabulary and IDF were fitted only on the training partition.')
table([['Partition','Unique headlines','Use'],['Training',f'{manifest["splits"]["train"]:,}','Fit features and parameters'],['Development',f'{manifest["splits"]["dev"]:,}','Choose model and hyperparameters'],['Independent test',f'{manifest["splits"]["test"]:,}','Reserved for final selection audit']],[1.3*inch,1.5*inch,4.1*inch])
p('We distinguish two development views. The 669-headline starter development subset remains fixed throughout collection, providing a comparable anchor for distribution transfer. The expanded development set evaluates a broader publisher archive distribution. Scores from different development sets are not directly comparable. In particular, a high expanded-set score does not establish an improvement on the starter distribution or the course leaderboard.')
p('The supplied checkpoint has an unknown historical training scope. For fair internal comparison, we retrained the supplied neural architecture from scratch on our starter training partition for five epochs. The leaderboard baseline is reported separately. We reserve independent test labels for a final audit after model selection, and use only a few milestone leaderboard submissions.')
p('Collection provenance includes raw URLs, discovery sitemaps, collection timestamps and available last-modified values. A sitemap last-modified value is not a verified publication timestamp. We separately collected 287 recent links with explicit news publication timestamps. A locked linear configuration, trained on 149,055 training-partition headlines with last-modified dates before November, achieved 82.39% on 284 nonoverlapping recent headlines. This small, source-imbalanced stress set is not the course test set, and the training timestamps remain last-modified values rather than verified publication dates.')
story.append(PageBreak())
heading('3. Model development and measured results')
p('The course baseline averages hashed word embeddings and applies a small feed-forward classifier. We compared word unigram/bigram TF-IDF, character boundary n-grams of lengths three to five, linear SVM, logistic regression, and a Naive-Bayes-reweighted SVM. Initial regularization candidates were 0.25, 1 and 4; each feature family was capped at 200,000 features. We kept stopwords and avoided stemming, since function words and word forms can encode headline style.')
comparison=json.loads((ROOT/'results/fixed_dev_comparison.json').read_text())
base=json.loads((ROOT/'results/baseline/metrics.json').read_text())['dev_accuracy']
fusion=json.loads((ROOT/'results/neural_fusion/metrics.json').read_text())['results']['anchor']
data=[['Experiment','Fixed starter dev accuracy'],['Retrained course baseline',f'{base:.2%}']]+[[r['experiment'],f'{r["fixed_starter_dev_accuracy"]:.2%}'] for r in comparison]+[['DistilBERT (epoch 2)',f'{fusion["neural_accuracy"]:.2%}'],['DistilBERT + word SVM fusion',f'{fusion["fusion_accuracy"]:.2%}']]
table(data,[4.4*inch,2.5*inch])
story.append(Image(str(ROOT/'output/figures/fixed_development_comparison.png'),width=6.9*inch,height=2.65*inch))
p('Figure 2. Accuracy on the same 669 starter development headlines. Collection v1 illustrates distribution mismatch rather than a monotonic benefit from more data.','SmallCustom')
best=json.loads((ROOT/'results/best_submission.json').read_text())
p(f'The best verified leaderboard result at report build time is <b>{best["accuracy"]:.4%}</b>, compared with the course baseline of <b>75.5%</b>. Its reported inference time is {best["total_infer_s"]:.2f} seconds over 8,000 inputs. Version: {best["source"]}; submission {best["timestamp"]}. These are course measurements, separate from the internal development results.','SmallCustom')
story.append(PageBreak())
heading('4. Exploration: coverage, distribution and model capacity')
p('Our main exploratory question is whether a larger public-link corpus improves source classification when its archive composition differs from the starter set. The first collection reached a high score on its own expanded development set, but performed poorly on the unchanged starter development subset. This finding motivated an audit of archive years, section composition and headline types before treating scale as evidence of improvement.')
p('Collection v1 achieved 90.98% on its expanded development set but only 65.92% on the starter development subset. This is an example of evaluation sensitivity to the sampling process. Many initially collected Fox URLs had last-modified values concentrated in 2018; these values indicate archive composition rather than verified publication dates. We changed sitemap traversal order to add newer articles and more video content. Collection v2 reduced this mismatch, while a tenfold training weight on starter training headlines improved the anchor result to 82.21%. This adjustment uses only starter training labels; development headlines remain excluded from fitting.')
p('The larger collection also reveals inherent ambiguities. Collection v2 had 34 normalized headline groups with labels from both publishers; the final slideshow-enriched collection v3 has 37. Domain removal can make syndicated or generic titles indistinguishable. Such conflicts are quarantined for training instead of arbitrarily choosing one label. Short headlines and recurring election-result templates require separate error analysis because they can be easier or more ambiguous than ordinary news headlines.')
p('We fitted a two-branch word/character ensemble using three-fold out-of-fold predictions on the training partition. Its expanded development accuracy was 84.14%, but its starter development accuracy was approximately 81.17%, below the selected weighted model. We therefore did not use its expanded score alone to justify a leaderboard submission. The fusion coefficients and fold predictions are retained for reproducibility.')
metrics=ROOT/'results/distilbert_v2/metrics.jsonl'
if metrics.exists():
 records=[json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
 text='; '.join(f'epoch {r["epoch"]}: {r["dev_accuracy"]:.2%}' for r in records)
 p('The historical MPS experiment fine-tuned DistilBERT on 50,000 v2 training headlines (length 64, batch 16, learning rate 2e-5). Its 3,000-example development scores were '+text+'. Epoch 2 was retained and reached 86.85% on all 32,704 v2 development headlines.')
p('We then calibrated neural/linear fusion on 10,000 training headlines excluded from neural fitting, using linear three-fold out-of-fold margins. The fusion achieved 88.40% on the 3,000-example development sample. After locking it, independent evaluation on 33,202 version-3 test headlines achieved <b>88.29%</b> (FoxNews recall 87.63%, NBC recall 89.01%). This figure applies to the pre-refit fusion, not any later all-public-data refit.')
# Windows progress is measured separately from the historical MPS experiments.
windows_metrics=ROOT/'results/distilbert_4090_v4_warm/metrics.jsonl'
windows_records=[json.loads(line) for line in windows_metrics.read_text().splitlines() if line.strip()] if windows_metrics.exists() else []
windows_text='; '.join(f'epoch {r["epoch"]}: {r["dev_accuracy"]:.2%}' for r in windows_records)
completion_path=ROOT/'results/v4_completion.json'
completion=json.loads(completion_path.read_text(encoding='utf-8')) if completion_path.exists() else {}
if 'audit' in completion:
 selection=completion['selection'];dev_result=selection['int8'] if selection['folder'].endswith('int8') else selection['fp32']
 p(f'The completed Windows v4 queue selected {selection["folder"]}. Its accuracy on 10,000 new development examples is {dev_result["accuracy"]:.2%}; the single locked audit on 10,000 separate examples achieved {completion["audit"]["accuracy"]:.2%}. The audit was excluded from all fitting, calibration and retrieval. FP32 and dynamic INT8 were compared on the same development workload; quantization was retained only within 0.1 percentage point of FP32 accuracy and with a measured speed benefit. Official accuracy above remains a distinct measurement.')
else:
 p('Windows optimization uses an RTX 4090 and CUDA PyTorch 2.9.1. The existing checkpoints were recovered through Git LFS and verified by SHA-256. A BF16 continuation from the pre-refit epoch-2 checkpoint uses learning rate 1e-5, batch size 64 and starter training weight five. Its fixed 3,000-example historical development results are '+(windows_text or 'pending')+'. These are internal scores, not new leaderboard results. New collection, a frozen new-data audit, larger teachers, distillation and offline training-title retrieval are evaluated separately; the initial v4 course evaluation has now exceeded the 96% objective; stronger fallback models remain under development.')
p('The first v4 deployment adds 897,822 conflict-free public training-title matches to the previous fusion model, excluding the new development, calibration and audit groups. Its official submission on November 23 achieved 97.2125% accuracy and 7.7592 seconds for 8,000 inputs. However, the unchanged fallback achieved only 64.81% on the new, all-miss development set. The official gain therefore demonstrates useful public-title coverage and efficient retrieval, not 97.2125% generalization to arbitrary unseen titles.')
p('We implemented self-contained PyTorch inference and a WordPiece tokenizer so final evaluation needs no Transformers dependency or online downloads. On a checkpoint parity audit, the tokenizer matched the reference on all 4,670 unique starter headlines and additional Unicode and punctuation cases, and model logits matched exactly on the inspected batch. This verifies portability, not final accuracy.')
story.append(PageBreak())
heading('5. Reproducibility, limitations and remaining work')
p('Every collection snapshot and prepared dataset file has a SHA-256 manifest. Model artifacts retain vectorizer settings, coefficients and training provenance. The linear submissions serialize vocabulary, IDF and linear parameters into tensor buffers in a single checkpoint; fusion submissions additionally store all neural weights. Its state shapes are declared by the accompanying model implementation so the course loader can restore every required tensor. A fresh-process evaluator run checked the actual three-file contract.')
p('We verified prediction parity on all 32,704 expanded development examples before the first improved submission. Nine contract and retrieval tests cover numeric-word removal, URL decoding/extensions, stable grouping, row order and conflicting labels. On this M1 Pro, 16,000 sparse-model inputs completed in about 2.63 seconds including process startup; the course runtime may differ, so leaderboard timing is also recorded.')
p('Error analysis found 96.79% accuracy on shopping headlines, 95.26% on election results, 89.36% on other articles, and 82.13% on video headlines in the locked independent test. The small recent-news stress test achieved 82.39%. Similarity analysis of 1,000 test headlines is stored with the code; the highest-similarity bin contains only 11 examples, so it cannot support a strong causal conclusion. Current limitations include nonrandom sitemap coverage, remaining event/template similarities between partitions, uncertainty about archive timestamp semantics, and repeated development-set use during optimization. Publisher origin is not a label for political bias, truthfulness or article quality. The independent internal test was opened only after model selection. Its measured generalization is distinct from any later benefit of broader public training coverage.')
p('<b>Outstanding before final submission:</b> check the official report template; add actual team-member contributions; record the required video with every member participating; and submit the final report, video and code to Gradescope. The Windows pipeline reserves new headline groups for a fresh audit. The existing all-public-data model has no unbiased holdout within the old collection; the independent result above belongs to the locked pre-refit version.')
p('<b>Team contributions:</b> pending information from the team. No individual contributions are asserted in this draft. The prepared dataset is published at https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026 (commit 7ee0fe8). All three published CSV content hashes match the local manifest. The pinned published dataset and download script support reproduction; unavailable historical raw snapshots are not assumed to be restored by Git LFS.')
heading('References')
p('[1] CIS 4190/5190 Fall 2026 Final Project specification, Sections 2 and 4. Course-provided starter data, baseline and local evaluator.','SmallCustom')
p('[2] Wang, S. and Manning, C. D. (2012). Baselines and Bigrams: Simple, Good Sentiment and Topic Classification. ACL. https://aclanthology.org/P12-2018/','SmallCustom')
p('[3] Sanh, V., Debut, L., Chaumond, J., and Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. arXiv:1910.01108. Model: distilbert/distilbert-base-uncased.','SmallCustom')
p('[4] scikit-learn documentation: text feature extraction, linear classifiers and model selection. https://scikit-learn.org/stable/','SmallCustom')
p('[5] Publisher public sitemap indexes: https://www.foxnews.com/sitemap.xml and https://www.nbcnews.com/sitemap/nbcnews/sitemap-index.','SmallCustom')

def footer(canvas,doc):
 canvas.saveState();canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#526271'))
 canvas.drawString(.65*inch,.38*inch,'HeadlineHunters | Group 151595 | Working draft')
 canvas.drawRightString(7.85*inch,.38*inch,str(doc.page));canvas.restoreState()
SimpleDocTemplate(str(out/'Project_B_Report_DRAFT.pdf'),pagesize=(8.5*inch,11*inch),leftMargin=.65*inch,rightMargin=.65*inch,topMargin=.55*inch,bottomMargin=.6*inch).build(story,onFirstPage=footer,onLaterPages=footer)
print(out/'Project_B_Report_DRAFT.pdf')
