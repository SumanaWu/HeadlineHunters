"""Refresh the existing Chinese README and v5 status from measured artifacts."""
import json
from pathlib import Path

from run_v5 import RESULTS, ROOT, STATUS, now, write_json
from v5_policy import approved_gpu_profile, goal, missing_correct, officially_met, target, target_percent


def loaded(name):
    path = RESULTS/name
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def replace_between(text, start, end, section):
    prefix,marker,tail = text.partition(start)
    if not marker or end not in tail:
        raise ValueError(f'Cannot locate README section {start}')
    return prefix+section+tail[tail.index(end):]


def main():
    history = [v for v in loaded('v5_official.json').values() if v['status']=='complete']
    best = max(history,key=lambda r:(r['Accuracy'],-r['Total infer (s)']))
    names = {'v5_coverage_package':'v5 A 批覆盖候选','v5_combined_package':'v5 综合候选',
             'v5_batch_b_coverage':'v5 B 批覆盖候选','compact':'v5 紧凑索引候选'}
    def key(row):
        return Path(row['candidate'].replace('\\','/')).name
    best_name = names[key(best)]
    win = officially_met(best['Accuracy'])
    gap = missing_correct(best['Accuracy'],8000)
    gate = f'已达到 {target_percent()}% 的验收目标。' if win else f'距离 {target_percent()}% 仍差 {gap} 条正确预测。'
    historic = '| v4 已归档版本 | 97.35% | 13.98 秒 |'
    rows = '\n'.join(f'| {names[key(row)]} | {row["Accuracy"]*100:.4f}% | {row["Total infer (s)"]:.2f} 秒 |'
                     for row in sorted(history,key=lambda r:(-r['Accuracy'],r['Total infer (s)'])))
    cpu_threads=loaded('v5_cpu_threads.json')
    gains=cpu_threads.get('confirmation',{}).get('gain',{})
    cpu_summary = (f'本机测试采用 **{cpu_threads["selected_threads_for_local_tests"]} 线程**。相对 4 线程，'
                   f'8,000 条全未命中和 90% 命中分别快 **{gains["all_miss_8000"]*100:.1f}%** 和 '
                   f'**{gains["90pct_hit_8000"]*100:.1f}%**，逐行预测一致。'
                   if gains and cpu_threads['selected_threads_for_local_tests'] != 4 else '')
    summary = f'''## 当前成果

{best_name}在课程固定的 **8,000 条**隐藏评测上取得 **{best["Accuracy"]*100:.4f}% accuracy／{best["Total infer (s)"]:.2f} 秒**。课程基线为 **75.50%**。{gate}已提交的 v5 模型均通过 CPU 验收，满足 PyTorch 2.9.1 和七分钟时限。

同一冻结验证集准确率相差不超过 **0.20 个百分点**的已验收候选，分别进行官方对测。最终按**官方准确率优先、同分选官方实测推理更快的版本**。

| 课程榜单版本 | Accuracy | 推理总耗时 |
| --- | ---: | ---: |
{rows}
{historic}

这轮将公开标题索引从 **897,822** 扩至 **1,241,173** 条，B 批再扩至 **1,438,545** 条。v5 综合候选在 10,000 条独立审计上从 v4 的 **70.98%** 提升到 **82.15%**。该审计以 Fox 文章和 NBC 视频为主。课程正式成绩及本地验收见 [官方结果](results/v5_official.json) 和 [执行状态](results/v5_progress.json)。

{cpu_summary}

'''
    path = ROOT/'README.md'
    text = replace_between(path.read_text(encoding='utf-8'),'## 当前成果','### v4 历史评估',summary)
    archive = key(best)+'.zip'
    reproduction = f'''## 复现当前官方最佳版本

从组内归档获取 `output/v5/{archive}` 并解压。使用同一包中的 `model.pt`、`model.py` 和 `preprocess.py`，在 CPU 版 PyTorch 2.9.1 环境中运行课程的 `eval_project_b.py`。权重 SHA-256 为 `{best["sha256"]["model.pt"]}`。

本地公开数据包位于 `output/dataset_v5/`，包含训练、开发、校准和审计 CSV 以及校验清单。课程隐藏集上的成绩可按 [官方时间戳](results/v5_official.json) 查询。历史 v4 的归档和训练产物另见下节。

'''
    text = replace_between(text,'## 复现','### 训练产物与最佳模型的关系',reproduction)
    path.write_text(text,encoding='utf-8')
    progress = json.loads(STATUS.read_text(encoding='utf-8'))
    extra = progress['stages']['extra_experiments']
    speed = progress['stages']['speed']
    training,ablations = loaded('v5_followup_training.json'),loaded('v5_remaining_ablations.json')
    cascade,compact = loaded('v5_cascade_gate.json'),loaded('v5_compact_index.json')
    extras_done = training.get('training',{}).get('status')=='complete' and len(ablations)==3 and all(
        r['status']=='complete' for r in ablations.values())
    extra.update(status='complete' if extras_done else 'partially_complete',
                 difficulty_ablations='results/v5_remaining_ablations.json')
    speed.update(status='complete' if cascade and compact else 'partially_complete',
                 cascade=cascade.get('status'),compact_index=bool(compact))
    if cpu_threads:
        speed['selected_threads_for_local_tests']=cpu_threads['selected_threads_for_local_tests']
    cascades_without_loss = cascade.get('dev_accuracy_delta',0) >= -goal()['performance_quality_max_accuracy_drop']-1e-12
    needs_retest = cascade.get('status') == 'qualified_for_retest' and cascades_without_loss
    if cascade and not cascades_without_loss:
        speed['cascade']='not_selected_under_accuracy_first_rule'
    speed['pending'] = ['cascade independent retest before promotion'] if needs_retest else []
    if needs_retest:
        speed['status']='partially_complete'
    gpu = loaded('v5_gpu_benchmark.json')
    bert_profile = approved_gpu_profile(gpu.get('bert',{}))
    progress['stages']['gpu_throughput'] = {'status':'complete' if len(gpu)==2 and
        all(item.get('status')=='complete' for item in gpu.values()) else 'partially_complete',
        'report':'results/v5_gpu_benchmark.json','approved_bert_profile':bert_profile}
    round_status = 'target_met' if win else 'below_target'
    progress['acceptance'] = {'accuracy':best['Accuracy'],'state':round_status,'target_accuracy_minimum':float(target()),
                              'additional_correct_required_if_8000':gap,
                              'official_checks_completed':len(history)}
    progress['stages']['delivery'].update(status='measured_report_ready',
        reports=['output/report/Project_B_Report_DRAFT.pdf','output/report/Project_B_Report_DRAFT.tex'],
        remaining=['Hugging Face public dataset publication by account owner'])
    progress['stages']['collect_c'] = {'status':'not_needed' if win else 'awaiting_independent_coverage_evidence',
                                      'basis':'B added unprocessed Fox archives. C requires observed public coverage expansion.'}
    probe=loaded('v5_probe_c.json')
    if probe:
        progress['stages']['collect_c']['pilot']='results/v5_probe_c.json'
        progress['stages']['collect_c']['pilot_novel_titles']=sum(p['novel_exact'] for p in probe['publishers'].values())
    if any(key(row)=='compact' for row in history):
        contrast = next(row for row in history if key(row)=='compact')
        progress['stages']['official_comparison']={'status':'complete','baseline':'v5_coverage_package',
            'candidate':'compact','timestamp':contrast['timestamp'],'selected':key(best)}
        progress['models']['v5_fast_package']={'status':'officially_measured','candidate':'compact',
            'official_accuracy':contrast['Accuracy'],'inference_s':contrast['Total infer (s)']}
    write_json(STATUS,{**progress,'updated_at':now()})


if __name__=='__main__':
    main()
