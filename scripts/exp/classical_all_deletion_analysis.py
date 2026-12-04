"""Recompute registered classical all-deletion results from archived matrices."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t

from scripts.exp.classical_all_deletion import both_statistics, draw_indices

STATISTICS = ("Q_pair", "Q_pair_max", "Q_pair_p", "Q_pair_max_p")


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid p-values")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def fit_six_seeds(rows, statistic):
    slopes = []
    for seed in range(6):
        cells = sorted((r for r in rows if r['seed'] == seed), key=lambda r: r['n'])
        if [r['n'] for r in cells] != [64, 128, 256, 512]:
            raise ValueError("Incomplete registered fit window")
        v = np.array([r[statistic] for r in cells])
        if not np.isfinite(v).all() or (v <= 0).any():
            raise ValueError("Nonpositive or nonfinite registered fit statistic")
        slopes.append(float(-np.polyfit(np.log([r['n'] for r in cells]), np.log(v), 1)[0]))
    mean = float(np.mean(slopes))
    se = float(np.std(slopes, ddof=1) / np.sqrt(6))
    if not se > 0:
        raise ValueError("Zero standard error; do not report an ordinary t test")
    value = (mean - .5) / se
    half = float(student_t.ppf(.975, 5) * se)
    return dict(mean=mean, se=se, ci_low=mean-half, ci_high=mean+half,
                t=value, p=float(2 * student_t.sf(abs(value), 5)),
                per_seed=slopes, df=5)


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(bundle, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cells, controls, summaries, control_summaries, raw_hashes = [], [], [], [], {}
    for dataset in ['higgs', 'magic']:
        tag = 'kn-classical-' + dataset
        run = bundle.run(tag)
        rows = bundle.rows(tag)
        if len(rows) != 48 or any(r['status'] != 'complete' for r in rows):
            raise ValueError('Incomplete classical all-deletion measurement: ' + tag)
        dimensions = json.loads((run/'data_manifest.json').read_text())['arrays']
        ntrain = dimensions['X_train']['shape'][0]
        ntest = dimensions['X_test']['shape'][0]
        historical = {(r['model'], r['n'], r['seed']): r for r in bundle.rows('k13-refit-' + dataset)}
        raw_rows, subset_rows = [], []
        for row in rows:
            raw_path = run / row['raw_file']
            digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()
            assert digest == row['raw_sha256'], raw_path.name
            name = raw_path.relative_to(bundle.path).as_posix()
            bundle.read_files[name] = digest
            raw_hashes[name] = digest
            with np.load(raw_path, allow_pickle=False) as raw:
                n = row['n']
                assert np.array_equal(raw['deletion_indices'], np.arange(n))
                si, qi, ki = draw_indices(ntrain, ntest, n, row['seed'])
                for key, expected in [('support_indices', si), ('candidate_query_indices', qi), ('sampled_deletion_indices', ki)]:
                    assert np.array_equal(raw[key], expected), (name, key)
                p = raw['deletion_probabilities']
                m = raw['deletion_margins']
                bp, bm = raw['base_probabilities'], raw['base_margins']
                assert p.dtype.str == row['probability_dtype']
                assert p.shape == (n, row['n_query'], 2)
                assert np.array_equal(m, np.log(p[..., 1])-np.log(p[..., 0]))
                assert np.array_equal(bm, np.log(bp[..., 1])-np.log(bp[..., 0]))
                cp = raw['base_candidate_probabilities']
                selected = np.flatnonzero((np.log(cp[:, 1])-np.log(cp[:, 0]) > 0).astype(int) == raw['candidate_labels'])[:50]
                assert np.array_equal(selected, raw['selected_pool_positions'])
                assert np.array_equal(raw['query_indices'], qi[selected])
                assert np.array_equal(raw['query_labels'], raw['candidate_labels'][selected])
                assert np.array_equal(bp, cp[selected])
                full = both_statistics(m, bm, p, bp)
                sample = both_statistics(m[ki], bm, p[ki], bp)
                # For the maximum, independently use a centered range calculation.
                assert np.isclose(full['Q_pair_max'], ((m-bm).max(0)-(m-bm).min(0)).mean(), rtol=1e-12)
                for key, val in full.items():
                    assert np.isclose(val, row[key], rtol=1e-11, atol=1e-12), (name, key)
                for key, val in sample.items():
                    assert np.isclose(val, row['sampled_control'][key], rtol=1e-11, atol=1e-12), (name, key)
            ident = dict(dataset=dataset, model=row['model'], n=n, seed=row['seed'])
            raw_rows.append(dict(**ident, **full))
            subset_rows.append(dict(**ident, **sample))
            old = historical[(row['model'], n, row['seed'])]
            for stat in STATISTICS:
                controls.append(dict(**ident, statistic=stat, historical=old[stat], reconstructed=sample[stat],
                                     absolute_difference=abs(old[stat]-sample[stat]),
                                     relative_difference=abs(old[stat]-sample[stat])/max(abs(old[stat]),1e-30)))
            cells.append(dict(**ident, k=n, n_query=row['n_query'],
                              **{stat: full[stat] for stat in STATISTICS},
                              warnings=sum(row['warnings'].values()),
                              convergence_warnings=sum(v for k,v in row['warnings'].items() if k.startswith('ConvergenceWarning:')),
                              fits=row['fits'], raw_sha256=digest))
        for model in ['xgb', 'mlp']:
            for stat in STATISTICS:
                full = fit_six_seeds([r for r in raw_rows if r['model']==model], stat)
                sample = fit_six_seeds([r for r in subset_rows if r['model']==model], stat)
                old = fit_six_seeds([r for r in historical.values() if r['model']==model and r['n']<=512], stat)
                summaries.append(dict(dataset=dataset, model=model, statistic=stat, **full,
                                      holm_p=None, primary=(stat=='Q_pair_max')))
                matches = all(f"{sample[k]:.3f}" == f"{old[k]:.3f}" for k in ['mean', 'se'])
                control_summaries.append(dict(dataset=dataset, model=model, statistic=stat,
                                              historical_mean=old['mean'], historical_se=old['se'],
                                              reconstructed_mean=sample['mean'], reconstructed_se=sample['se'],
                                              displayed_mean_se_match=matches))
    primary = [r for r in summaries if r['primary']]
    assert len(primary)==4
    for row, p in zip(primary, holm([r['p'] for r in primary])):
        row['holm_p'] = float(p)
    report = dict(protocol='registered 2026-09-21; local CPU; fixed historical constructors',
                  windows=[64,128,256,512], seeds=list(range(6)), cells=len(cells),
                  fit_count=sum(c['fits'] for c in cells), failed_cells=0,
                  warnings=sum(c['warnings'] for c in cells),
                  convergence_warnings=sum(c['convergence_warnings'] for c in cells),
                  control_max_absolute_difference=max(r['absolute_difference'] for r in controls),
                  control_max_relative_difference=max(r['relative_difference'] for r in controls),
                  all_displayed_control_means_and_ses_match=all(r['displayed_mean_se_match'] for r in control_summaries),
                  primary_family='four new margin-scale maximum comparisons; Holm, two-sided t, df=5',
                  summaries=summaries, control_fits=control_summaries,
                  raw_prediction_files=raw_hashes)
    (output/'classical_all_deletion_analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    write_csv(output/'classical_all_deletion_cells.csv', cells)
    write_csv(output/'classical_all_deletion_controls.csv', controls)
    write_csv(output/'classical_all_deletion_control_fits.csv', control_summaries)
    write_csv(output/'classical_all_deletion_summary.csv', [dict(r,per_seed=';'.join(f'{a:.17g}' for a in r['per_seed'])) for r in summaries])
    assets(output, report)
    print('Classical all-deletion:',[(r['model'],r['dataset'],r['mean'],r['se'],r['t'],r['holm_p']) for r in primary])
    return report


def assets(output, report):
    lookup = {(r['model'],r['dataset'],r['statistic']):r for r in report['summaries']}
    macros = ['% Generated from raw classical all-deletion predictions.']
    for model in ['xgb','mlp']:
        for dataset in ['higgs','magic']:
            row=lookup[model,dataset,'Q_pair_max']
            name=model.title()+dataset.title()
            value=f"{row['mean']:.2f}"
            t=f"{row['t']:+.1f}"
            if abs(row['t'])>=3:t=r'\mathbf{'+t+'}'
            macros.append(r'\newcommand{\AllDeletion'+name+r'}{$'+value+r'$ ($'+t+r'$)}')
    (output/'classical_all_deletion_numbers.tex').write_text('\n'.join(macros)+'\n')
    lines=[r'\begin{table}[t]\centering\scriptsize',
           r'\caption{Registered completion of all-deletion classical influence on $64$--$512$ rows, six seeds and up to 50 clean-correct queries per cell. Entries are mean exponent (SE), with margin-scale maximum $t$ against $1/2$ and Holm-adjusted $p$ over these four new primary tests. This family is separate from the historical mapped correction. All statistics are finite-window estimates.\runref{kn-classical-higgs,kn-classical-magic}}',
           r'\label{tab:classical-all-deletion}',r'\setlength{\tabcolsep}{3pt}',
           r'\begin{tabular}{llrrrrrr}\toprule',
           r'& & \multicolumn{2}{c}{margin} & \multicolumn{2}{c}{probability} & & \\',
           r'Arm & data & mean & maximum & mean & maximum & $t_{\rm max}$ & $p_{\rm Holm}$ \\ \midrule']
    for model in ['xgb','mlp']:
        for dataset in ['higgs','magic']:
            r=lookup[model,dataset,'Q_pair_max']
            values=[lookup[model,dataset,s] for s in STATISTICS]
            entries=[f"${v['mean']:.3f}$ ({v['se']:.3f})" for v in values]
            p=r['holm_p'];ptext=f'{p:.4f}' if p>=.0001 else r'<10^{-4}'
            lines.append(('XGBoost hist.' if model=='xgb' else 'MLP')+' & '+dataset+' & '+' & '.join(entries)+f" & ${r['t']:+.2f}$ & ${ptext}$"+r' \\')
    lines += [r'\bottomrule\end{tabular}',r'\end{table}']
    (output/'classical_all_deletion_summary.tex').write_text('\n'.join(lines)+'\n')
