"""Shared accuracy-first acceptance policy for the course evaluation."""
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP
import json
import os
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1]/'results/v5_experiments.json'


def goal():
    return json.loads(CONFIG.read_text(encoding='utf-8'))['goal']


def target():
    return Decimal(str(goal()['official_accuracy_minimum']))


def target_percent():
    return f'{target()*100:.2f}'


def officially_met(accuracy):
    return Decimal(str(accuracy)) >= target()


def required_correct(rows):
    return int((target()*rows).to_integral_value(rounding=ROUND_CEILING))


def missing_correct(accuracy, rows):
    observed = int((Decimal(str(accuracy))*rows).to_integral_value(rounding=ROUND_HALF_UP))
    return max(0,required_correct(rows)-observed)


def close_local_accuracy(first, second):
    margin = Decimal(str(goal()['local_accuracy_comparison_margin']))
    return abs(Decimal(str(first))-Decimal(str(second))) <= margin


def local_quality_pass(accuracy_delta, recall_deltas):
    allowed = float(goal()['performance_quality_max_accuracy_drop'])
    return accuracy_delta >= -allowed-1e-12 and min(recall_deltas) >= -allowed-1e-12


def approved_gpu_profile(benchmark):
    promotion = benchmark.get('promotion',{})
    quality = benchmark.get('quality',{})
    delta = quality.get('dev_accuracy_delta')
    recall = list(quality.get('dev_recall_delta',{}).values())
    if delta is None or not recall or not local_quality_pass(delta,recall):
        return 'baseline'
    return promotion.get('profile','baseline')


def approved_cpu_threads():
    report = CONFIG.parent/'v5_cpu_threads.json'
    if not report.exists():
        return 4
    result = json.loads(report.read_text(encoding='utf-8'))
    selected = result.get('selected_threads_for_local_tests',4)
    return min(selected, os.cpu_count() or selected)
