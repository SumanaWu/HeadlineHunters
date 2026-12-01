"""Verify the saved v5 A experiment and render its paired readout."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sys


ROLES = {'dev': 'v5 Dev', 'audit': 'v5 Audit', 'article_probe': 'A-internal article probe'}
MODELS = ('v5', 'control', 'treatment')


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify(source, output, result):
    import torch

    sys.path.insert(0, str(source))
    from train_mix import Tail
    from prepare_mix import register

    repo = source.parents[1]
    prep = register(repo)
    code = prep.module('v6_a_mix_verify_release', repo / 'submission/v5_release/model.py')
    model = Tail(code.NeuralModel())
    report = {}
    for arm in MODELS[1:]:
        f = source / f'{arm}_tail.pt'
        info = read(source / f'{arm}_fit.json')
        if digest(f) != info['weights_sha256']:
            raise ValueError(f'Changed trained {arm} weights')
        state = torch.load(f, map_location='cpu', weights_only=True)
        model.load_state_dict(state, strict=True)
        if not all(bool(torch.isfinite(weights).all()) for weights in state.values()):
            raise ValueError(f'Nonfinite weights in {arm}')
        report[arm] = {'sha256': info['weights_sha256'], 'tensors': len(state), 'bytes': f.stat().st_size}
    for role, data in result['cohorts'].items():
        if digest(source / f'{role}_predictions.csv') != data['predictions_sha256']:
            raise ValueError(f'Changed prediction file: {role}')
    release = result['frozen_release_before_and_after']
    if any(digest(repo / 'submission/v5_release' / k) != v['sha256'] for k, v in release.items()):
        raise ValueError('Frozen release SHA-256 differs')
    (output / 'verification.json').write_text(json.dumps({'strict_tail_restorations': report,
        'frozen_release_verified': True, 'prediction_digests_verified': sorted(result['cohorts'])}, indent=2) + '\n')


def render(source, output, result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cohorts = result['cohorts']
    notes = []
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axvline(0, color='#8b9299', linestyle='--', lw=1)
    for i, (role, name) in enumerate(ROLES.items()):
        row = cohorts[role]['treatment_vs_control']
        delta = row['delta_pp']
        low, high = row['group_bootstrap95_pp']
        ax.errorbar(delta, i, xerr=[[max(0., delta - low)], [max(0., high - delta)]], fmt='o', capsize=4,
                    color='#38687C', markersize=6)
        notes.append(name)
    ax.set_yticks(range(len(notes)), notes)
    ax.invert_yaxis()
    ax.set_xlabel('Accuracy difference in percentage points (95% group bootstrap interval)')
    ax.set_title('V5 A supervision · more NBC articles vs more NBC videos')
    ax.margins(x=.15, y=.25)
    fig.tight_layout()
    fig.savefig(output / 'a_mix_comparison.png', dpi=170)
    plt.close(fig)
    with (output / 'paired_summary.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(('dataset', 'scope', *MODELS, 'fixed', 'new_errors', 'treatment_minus_control_pp',
                    'ci95_low_pp', 'ci95_high_pp', 'p_mcnemar'))
        for role, name in ROLES.items():
            row = cohorts[role]
            pair = row['treatment_vs_control']
            w.writerow((name, row['scope'], *(row['models'][k]['accuracy'] for k in MODELS), pair['fixed'],
                        pair['new_errors'], pair['delta_pp'], *pair['group_bootstrap95_pp'], pair['mcnemar_exact_p']))


def write_report(source, output, x):
    from textwrap import dedent

    prefix = read(source / 'prefix.json')
    fit = {k: read(source / f'{k}_fit.json') for k in MODELS[1:]}
    report = dedent('''
    # V6 A — publisher-format training mixture

    ## Study design

    This supervised pilot starts from the verified `v5_release` weights and uses the published v5 A data only. The A train manifest contains no Fox video rows under the existing format rule. The two arms share 8,192 Fox ordinary articles, 2,048 NBC ordinary articles, and 2,048 NBC videos. The control adds 4,096 NBC videos. The treatment fills the same slots with 4,096 NBC ordinary articles matched by title length. This changes the article share within NBC from 25% to 75% while keeping outlet counts and optimizer budgets equal. URL and format metadata serve sampling and reporting. The model receives only course-cleaned headline words.

    One row per connected headline group was used. The selection excludes v5 Dev, Calibration, Audit and the previous v6 split groups. The article probe has 1,000 ordinary articles per outlet from distinct unused adaptation groups within A Train. The frozen v5 index contains the probe. Its no-index results are descriptive of an A-internal intervention, with no claim of independent generalization. V5 Dev and Audit are historical. The two adapted arms retain the original Word SVM and fixed fusion. There is no new calibrated decision threshold or search over mixtures.

    The first eleven BERT layers are frozen. The final block, pooler and classifier ran 512 updates per arm with batch 32, AdamW at 2e-5, weight decay 0.01, gradient clipping at 1.0 and seed 42. Both arms reuse the same FP16 prefix cache. The final block's CLS-only computation uses every active token for keys and values. Evaluation uses FP32 prefix states. Dev and Audit use the course input sanitizer and the archived frozen v5 decisions.

    ## Accuracy and paired readout

    | Cohort | Frozen v5 | Control | Treatment | Treatment vs control fixes / harms | Difference (pp) | 95% paired CI (pp) | McNemar p |
    | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
    ''').lstrip()
    for role, name in ROLES.items():
        row = x['cohorts'][role]
        acc = ' | '.join(f'{row["models"][k]["accuracy"]:.2%}' for k in MODELS)
        pair = row['treatment_vs_control']
        lo, hi = pair['group_bootstrap95_pp']
        report += f'| {name} | {acc} | {pair["fixed"]} / {pair["new_errors"]} | {pair["delta_pp"]:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {pair["mcnemar_exact_p"]:.4g} |\n'
    report += '\n| Cohort | Treatment vs v5 (pp) | Fox Recall change (pp) | NBC Recall change (pp) | Frozen v5 index hits |\n'
    report += '| --- | ---: | ---: | ---: | ---: |\n'
    for role, name in ROLES.items():
        row = x['cohorts'][role]
        delta = row['treatment_vs_v5']['delta_pp']
        refs = [100 * (row['models']['treatment']['labels'][k]['recall'] - row['models']['v5']['labels'][k]['recall'])
                for k in ('FoxNews', 'NBC')]
        report += f'| {name} | {delta:+.2f} | {refs[0]:+.2f} | {refs[1]:+.2f} | {row["index_hits_in_frozen_v5"]:,} |\n'
    report += f'\nShared prefix encoding took {prefix["seconds"]:.2f} s on {prefix["device"]}. CPU fitting took {fit["control"]["seconds"]:.2f} s for control and {fit["treatment"]["seconds"]:.2f} s for treatment. These are research runtime measurements. The run supplies no evidence about official CPU latency. Per-cohort inference times, confidence intervals, precision, recall, confusion matrices and error counts are in `comparison.json`.\n'
    report += '\n## Decision\n\n'
    guards = {
        'positive_ordinary_treatment_gain_0_50_pp': 'Article probe gain over the matched control of at least 0.50 points with a positive lower confidence bound',
        'no_more_than_0_50_pp_historical_overall_loss': 'Historical accuracy loss relative to v5 at most 0.50 points on each cohort',
        'no_more_than_0_50_pp_historical_publisher_recall_loss': 'Historical publisher recall loss relative to v5 at most 0.50 points',
        'historical_dev_minimum_gain_0_50_pp': 'Historical Dev gain relative to v5 of at least 0.50 points with a positive lower confidence bound',
        'fresh_independent_article_holdout': 'Fresh independent article holdout',
    }
    for guard, passed in x['guards'].items():
        report += f'- {guards[guard]}. **{"Pass" if passed else "Fail"}**.\n'
    control = [x['cohorts'][role]['control_vs_v5']['delta_pp'] for role in ROLES]
    treatment = [x['cohorts'][role]['treatment_vs_v5']['delta_pp'] for role in ROLES]
    report += (f'\nThe video-heavy control changed accuracy relative to v5 by {control[0]:+.2f} points on Dev, '
               f'{control[1]:+.2f} on Audit and {control[2]:+.2f} on the article probe. '
               f'The article-heavy treatment changed the same three scores by {treatment[0]:+.2f}, '
               f'{treatment[1]:+.2f} and {treatment[2]:+.2f} points. The paired replacement isolates a '
               'format-dependent trade-off on the sampled data. Neither arm qualified as a general fallback replacement.\n')
    report += dedent('''

    Advancement to an official submission requires an independent article audit, full deployment validation and explicit submission authorization. The experiment outputs research tails only. The two states passed strict CPU reload and digest verification. The published v5 files retained their official SHA-256 values.

    ## Reproduction

    Run from the v5 repository root in `news312`. Use a different experiment directory to preserve this run. The staged command accepts an absolute epoch deadline.

    ```sh
    new_run="$PWD/experiments/v6_a_mix_reproduction"
    experiment="$PWD/experiments/v6_a_mix"
    python -B "$experiment/train_mix.py" --repo "$PWD" --output "$new_run" --deadline "$(($(date +%s) + 1800))"
    python -B "$experiment/report_mix.py" --input "$new_run" --output "$new_run"
    ```

    AI assistance was used for the selection protocol, controlled training, paired analysis and artifact verification.
    ''')
    (output / 'EXPERIMENT_REPORT.md').write_text(report, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = read(args.input / 'comparison.json')
    if result['status'] != 'complete':
        raise ValueError('The experimental readout is incomplete')
    verify(args.input, args.output, result)
    render(args.input, args.output, result)
    write_report(args.input, args.output, result)


if __name__ == '__main__':
    main()
