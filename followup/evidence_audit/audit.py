"""Independent, post-hoc evidence audit; no model calls and no expected-output input.

Run from any directory: python audit.py --bundle /path/to/runref_bundle --out /new/output
Only --out is written. Raw missing deletion predictions are never reconstructed.
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
from scipy.stats import t


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def mean_se_ci(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean()); se = float(values.std(ddof=1) / np.sqrt(len(values)))
    half = float(t.ppf(.975, len(values)-1) * se)
    return dict(mean=mean, SE=se, ci95_low=mean-half, ci95_high=mean+half)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--bundle',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    runs=a.bundle/'runs'; sizes=(64,128,256,512); seeds=tuple(range(6)); arms=('0','A','B','D')
    exponents={}; records=[]; mismatches=[]; contrasts=[]; inputs=[]; source_coverage=[]; runtime=[]
    for dataset in ('higgs','magic'):
        byarm={}
        for arm in arms:
            paths=list(runs.glob('*_t9l-arm'+arm+'-inf-'+dataset)); assert len(paths)==1
            path=paths[0]; raw=(path/'metrics.json').read_bytes(); rows=json.loads(raw)
            inputs.append(dict(path=str((path/'metrics.json').relative_to(a.bundle)),sha256=hashlib.sha256(raw).hexdigest()))
            prov=json.loads((path/'provenance.json').read_text())
            source_coverage.append(dict(run=path.name,files=sorted(p.name for p in path.iterdir()),
                 recorded_runner=prov['runner_script'],recorded_runner_sha256=prov['runner_script_sha256'],
                 run_time_source_snapshot_present=(path/'source').exists(),raw_deletion_matrices_present=bool(list(path.rglob('*.npz')))))
            cells={(r['n'],r['seed']):r for r in rows if r['n'] in sizes}; assert len(cells)==24
            assert set(cells)=={(n,s) for n in sizes for s in seeds}
            assert all(r['n_estimators']==1 and r['fixed_queries'] is False and r['k']==32 and r['n_query']==50 for r in cells.values())
            byarm[arm]=cells
            runtime.append(dict(dataset=dataset,arm=arm,cells=len(cells),wall_seconds=sum(r['wall_s'] for r in cells.values())))
            for scale,key in [('margin','Q_pair'),('probability','Q_pair_p')]:
                vals=[]
                for seed in seeds:
                    x=np.log(sizes); y=np.log([cells[n,seed][key] for n in sizes]); assert np.isfinite(y).all()
                    # Direct centered least-squares formula, separate from packaged fitting helper.
                    alpha=float(-np.dot(x-x.mean(),y-y.mean())/np.dot(x-x.mean(),x-x.mean())); vals.append(alpha)
                exponents[dataset,arm,scale]=np.asarray(vals)
                records.append(dict(dataset=dataset,arm=arm,scale=scale,statistic=key,window='64,128,256,512',n_seeds=6,**mean_se_ci(vals),per_seed=json.dumps(vals)))
        for arm in ('A','B','D'):
            for n,seed in sorted(byarm['0']):
                left,right=byarm['0'][n,seed],byarm[arm][n,seed]
                ml,mr=np.asarray(left['base_margins']),np.asarray(right['base_margins'])
                mismatches.append(dict(dataset=dataset,arm=arm,n=n,seed=seed,
                  sign_sequence_equal=bool(np.array_equal(ml>0,mr>0)),
                  base_margins_equal=bool(np.array_equal(ml,mr)),
                  base_probabilities_equal=bool(np.array_equal(left['base_p'],right['base_p'])),
                  deletion_indices_equal=left['row_indices']==right['row_indices'],
                  support_seed_equal=left['support_seed']==right['support_seed']))
            for scale in ('margin','probability'):
                delta=exponents[dataset,arm,scale]-exponents[dataset,'0',scale]; st=mean_se_ci(delta)
                p=float(2*t.sf(abs(st['mean']/st['SE']),5))
                contrasts.append(dict(dataset=dataset,contrast=arm+' minus 0',scale=scale,n_seed_pairs=6,**st,p_two_sided_unadjusted=p,per_seed=json.dumps(delta.tolist())))
    order=np.argsort([r['p_two_sided_unadjusted'] for r in contrasts]); previous=0.
    for rank,idx in enumerate(order):
        previous=max(previous,min(1.,(len(contrasts)-rank)*contrasts[idx]['p_two_sided_unadjusted']))
        contrasts[idx]['p_holm_12_posthoc']=previous
    summary={ds:{arm:dict(cells=24,sign_sequence_mismatches=sum(not r['sign_sequence_equal'] for r in mismatches if r['dataset']==ds and r['arm']==arm),base_margins_identical_cells=sum(r['base_margins_equal'] for r in mismatches if r['dataset']==ds and r['arm']==arm),base_probability_identical_cells=sum(r['base_probabilities_equal'] for r in mismatches if r['dataset']==ds and r['arm']==arm),deletion_indices_equal_cells=sum(r['deletion_indices_equal'] for r in mismatches if r['dataset']==ds and r['arm']==arm)) for arm in ('A','B','D')} for ds in ('higgs','magic')}
    warning_rows=[]
    for ds in ('higgs','magic'):
        path=next(runs.glob('*_kn-classical-'+ds)); rows=json.loads((path/'metrics.json').read_text())
        rows=[r for r in rows if r['model']=='mlp']; iterations=[v for r in rows for v in r['iterations']]
        warning_rows.append(dict(dataset=ds,mlp_cells=len(rows),fits=sum(r['fits'] for r in rows),stored_iteration_counts=len(iterations),iterations_equal_600=sum(v==600 for v in iterations),convergence_warnings=sum(v for r in rows for k,v in r['warnings'].items() if k.startswith('ConvergenceWarning:'))))
    npz=[]
    for path in sorted(a.bundle.rglob('*.npz')):
        with np.load(path,allow_pickle=False) as z:
            fields={key:dict(shape=list(z[key].shape),dtype=str(z[key].dtype)) for key in z.files}
        npz.append(dict(path=str(path.relative_to(a.bundle)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),kind='classical_deletion' if '/raw/' in str(path) else 'prior_match_data',fields=fields))
    for ds in ('higgs','magic'):
        path=next(runs.glob('*_rms-tabicl-'+ds)); prov=json.loads((path/'provenance.json').read_text())
        source_coverage.append(dict(run=path.name,files=sorted(p.name for p in path.iterdir()),recorded_runner=prov['runner_script'],recorded_runner_sha256=prov['runner_script_sha256'],run_time_source_snapshot_present=(path/'source').exists(),raw_deletion_matrices_present=bool(list(path.rglob('*.npz')))))
    report=dict(status='post_hoc_audit_of_historical_summaries_no_new_model_measurements',
        uncertainty='Unadjusted t intervals over six paired seed slopes; exploratory two-sided t tests with Holm adjustment over all 12 arm/dataset/scale contrasts. No confirmatory or simultaneous interval claim.',
        estimand='0/A/B condition on each arm\'s own first 50 correctly classified queries; D matches the shipped base query selection. Matching signs alone cannot prove query identity. Exact base arrays and unchanged preselection source path corroborate D pairing, but no actual query IDs survive.',
        query_comparison=summary,mlp=warning_rows,mlp_totals={k:sum(r[k] for r in warning_rows) for k in warning_rows[0] if k!='dataset'},historical_cpu_runtime=runtime,npz_counts=dict(total=len(npz),classical_deletion=sum(r['kind']=='classical_deletion' for r in npz),prior_match_data=sum(r['kind']=='prior_match_data' for r in npz)),inputs=inputs,source_coverage=source_coverage)
    dump(a.out/'audit.json',report); dump(a.out/'binary_inventory.json',npz)
    save_csv(a.out/'fingerprint_mean_pair_exponents.csv',records); save_csv(a.out/'fingerprint_paired_contrasts.csv',contrasts); save_csv(a.out/'fingerprint_query_comparison.csv',mismatches); save_csv(a.out/'mlp_warning_counts.csv',warning_rows)
    print(json.dumps(dict(query_comparison=summary,mlp_totals=report['mlp_totals'],npz_counts=report['npz_counts']),indent=2))

if __name__=='__main__':main()
