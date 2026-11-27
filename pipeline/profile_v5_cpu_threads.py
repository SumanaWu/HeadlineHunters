"""Screen CPU thread counts, then verify the best higher setting with matched cold runs."""
import json
import os

from cpu_acceptance_v5 import benchmark
from run_v5 import DATA, RESULTS, SUBMISSION, write_json


def run():
    source = SUBMISSION/'v5_batch_b_coverage'
    data = DATA.with_name('b')
    if not (source/'model.pt').exists():
        source = SUBMISSION/'v5_coverage_package'
        data = DATA
    small = {}
    for threads in (t for t in (12,16,20,24,28,32) if t <= (os.cpu_count() or 12)):
        path = RESULTS/f'v5_cpu_threads_screen_{threads}.json'
        benchmark(source,data,path,threads,1,[2048],True)
        small[threads] = json.loads(path.read_text(encoding='utf-8'))['groups']
    if not small:
        write_json(RESULTS/'v5_cpu_threads.json',{'package':source.name,'screen_threads':[],
                   'status':'not_run','reason':'No requested thread count fits this CPU'})
        return
    first = min(small)
    predictions = lambda item: {name:g['trials'][0].get('prediction_sha256') for name,g in item.items()}
    candidates = [threads for threads in small if predictions(small[threads]) == predictions(small[first])]
    elapsed = lambda threads: small[threads]['all_miss_2048']['median_inference_s']
    fastest = min(candidates,key=elapsed)
    result = {'package':source.name,'screen_threads':list(small),'selected_threads_for_local_tests':4,
              'fastest_screen_threads':fastest,
              'screen_all_miss_s':{threads:elapsed(threads) for threads in small}}
    report = RESULTS/f'v5_cpu_threads_confirm_{fastest}.json'
    benchmark(source,data,report,fastest,3,[8000],True)
    selected = json.loads(report.read_text(encoding='utf-8'))['groups']
    existing = RESULTS/f'v5_cpu_windows_{source.name}.json'
    baseline = json.loads(existing.read_text(encoding='utf-8'))['groups'] if existing.exists() else {}
    common = ('all_miss_8000','90pct_hit_8000')
    if not all(k in baseline and baseline[k]['trials'][0].get('prediction_sha256') for k in common):
        fallback = RESULTS/'v5_cpu_threads_confirm_4.json'
        benchmark(source,data,fallback,4,3,[8000],True)
        baseline = json.loads(fallback.read_text(encoding='utf-8'))['groups']
    matches = all(predictions(selected)[kind]==predictions(baseline)[kind] for kind in common)
    gains = {kind:1-selected[kind]['median_inference_s']/baseline[kind]['median_inference_s']
             for kind in common}
    result['confirmation'] = {'prediction_match':matches,'gain':gains}
    if matches and gains['all_miss_8000'] >= .05 and gains['90pct_hit_8000'] >= 0:
        result['selected_threads_for_local_tests']=fastest
    write_json(RESULTS/'v5_cpu_threads.json',result)


if __name__=='__main__':
    run()
