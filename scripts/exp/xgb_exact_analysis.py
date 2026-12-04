"""Recompute every registered exact-tree summary from immutable probabilities."""
from pathlib import Path
import csv
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dh_score
from spread_leave_one_out import leave_one_size_out
from xgb_exact_run import assert_supports, summarize_accuracy, SCHEDULE, CHECKPOINTS


def write_csv(path, rows):
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def complete_fit(rows, lo, hi, B):
    cells = [r for r in rows if lo <= r['n'] <= hi]
    expected = [2**i for i in range(int(np.log2(lo)), int(np.log2(hi))+1)]
    if [r['n'] for r in cells] != expected:
        raise ValueError('Incomplete registered window')
    excluded = [r['n'] for r in cells if r['ratio'] < 3]
    if excluded:
        return dict(n_min=lo, n_max=hi, excluded_sizes=excluded, eligible=False,
                    reason='No slope spanning a floor-excluded cell')
    return dict(n_min=lo, n_max=hi, excluded_sizes=[], eligible=True,
                **dh_score.score_window(cells,lo,hi,B))


def paired_fit(exact, checkpoint, lo, hi, B):
    aa={r['n']:r for r in exact}; bb={r['n']:r for r in checkpoint}
    ns=[2**i for i in range(int(np.log2(lo)),int(np.log2(hi))+1)]
    if any(n not in aa or n not in bb for n in ns):
        return dict(eligible=False, reason='Incomplete shared window')
    if any(aa[n]['ratio'] < 3 or bb[n]['ratio'] < 3 for n in ns):
        return dict(eligible=False, reason='Floor-excluded shared window')
    mats=[]
    for n in ns:
        assert_supports(aa[n]['support_indices'],[bb[n]],n,prefix=True)
        a,b=np.asarray(aa[n]['probs']),np.asarray(bb[n]['probs'])
        count=min(len(a),len(b)); mats.append((a[:count],b[:count]))
    def slopes(indices):
        va=[];vb=[]
        for (a,b),idx in zip(mats,indices):
            a,b=(a,b) if idx is None else (a[idx],b[idx])
            va.append(a.std(0,ddof=1).mean()); vb.append(b.std(0,ddof=1).mean())
        if min(va+vb)<=0:return None
        return [float(np.polyfit(np.log(ns),np.log(v),1)[0]) for v in [va,vb]]
    a,b=slopes([None]*len(ns));rng=np.random.default_rng(0);reps=[];redrawn=0
    while len(reps)<B:
        s=slopes([rng.integers(0,len(x),len(x)) for x,_ in mats])
        if s is None:redrawn+=1;continue
        reps.append(s[1]-s[0])
    lo_ci,hi_ci=np.percentile(reps,[2.5,97.5])
    return dict(eligible=True, sizes=ns, draw_counts=[len(a) for a,b in mats],
                slope_exact=a,slope_checkpoint=b,difference=b-a,
                ci_low=float(lo_ci),ci_high=float(hi_ci),redrawn=redrawn,
                verdict='FLATTER' if lo_ci>0 else ('STEEPER' if hi_ci<0 else 'LEVEL'))


def analyze(bundle,out,B):
    out=Path(out)
    rows=bundle.rows('xgb-exact-dh-higgs')
    acc=bundle.rows('xgb-exact-dh-higgs','accuracy.json')
    queries=json.loads((bundle.run('xgb-exact-dh-higgs')/'queries.json').read_text())
    assert [(r['n'],r['reps']) for r in rows]==SCHEDULE
    dh_score.check_disjoint(rows)
    old=bundle.rows('ap-xgb-dh-higgs');ref=bundle.rows('dh-v25-higgs')
    levels=[]
    for row,accuracy in zip(rows,acc):
        n=row['n'];assert n==accuracy['n']
        assert_supports(row['support_indices'],old,n)
        assert_supports(row['support_indices'],ref,n)
        assert_supports(row['support_indices'][:8],[accuracy],n)
        p,q=np.asarray(row['probs']),np.asarray(row['floor_probs'])
        assert p.shape==(row['reps'],50) and q.shape==(8,50)
        assert np.isfinite(p).all() and np.isfinite(q).all()
        assert ((p>=0)&(p<=1)).all() and ((q>=0)&(q<=1)).all()
        v,f=float(p.std(0,ddof=1).mean()),float(q.std(0,ddof=1).mean())
        assert v==row['sd_mean'] and f==row['floor_mean']
        assert row['ratio']==v/max(f,1e-12) and row['eligible']==(v>=3*f)
        assert row['floor_perm_seeds']==list(range(77000,77008))
        assert row['floor_support_indices']==row['support_indices'][0]
        ap=np.asarray(accuracy['probs']);assert ap.shape==(8,2000)
        assert np.array_equal(p[:8],ap[:,:50])
        check=summarize_accuracy(n,[np.asarray(s) for s in accuracy['support_indices']],ap,queries['labels'])
        for key in ['acc_mean','acc_sd','acc_t95','logloss_mean','logloss_sd','logloss_t95','brier_mean','brier_sd','brier_t95','per_support']:
            assert check[key]==accuracy[key],(n,key)
        levels.append(dict(n=n,R=len(p),spread=v,floor=f,ratio='inf' if f==0 else v/f,
                           legacy_ratio=row['ratio'],eligible=row['eligible'],
                           accuracy=check['acc_mean'],accuracy_sd=check['acc_sd'],
                           accuracy_ci_low=check['acc_t95'][0],accuracy_ci_high=check['acc_t95'][1]))
    write_csv(out/'xgb_exact_cells.csv',levels)
    fits=[complete_fit(rows,1024,hi,B) for hi in [8192,16384,32768]]
    fit_csv=[dict(n_min=f['n_min'],n_max=f['n_max'],eligible=f['eligible'],
                  slope=f.get('point'),ci_low=f.get('ci',[None,None])[0],ci_high=f.get('ci',[None,None])[1],
                  excluded_sizes=';'.join(map(str,f['excluded_sizes'])),
                  paired_resampling=f.get('paired_resampling'),bootstrap_replicates=B) for f in fits]
    write_csv(out/'xgb_exact_slopes.csv',fit_csv)
    pairs=[]
    for tag in CHECKPOINTS:
        checkpoint=bundle.rows(tag)
        for hi in ([8192] if tag=='dh-mitra-higgs' else [16384,32768]):
            pairs.append(dict(checkpoint=tag,n_min=1024,n_max=hi,
                              **paired_fit(rows,checkpoint,1024,hi,B)))
    sensitivity=[]
    for fit in fits:
        if fit['eligible']:
            sensitivity.append(dict(n_max=fit['n_max'],fits=leave_one_size_out(rows,1024,fit['n_max'],B,dh_score)))
    result=dict(bootstrap_replicates=B,bootstrap_seed=0,uncertainty='support-only; fixed queries',
                configuration='XGBoost exact-tree, 3.2.0, local CPU',cells=levels,
                windows=fits,paired_comparisons=pairs,leave_one_size_out=sensitivity)
    (out/'xgb_exact_analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    paired_rows=[]
    for p in pairs:
        paired_rows.append({k:p.get(k) for k in ['checkpoint','n_min','n_max','eligible','slope_exact','slope_checkpoint','difference','ci_low','ci_high','verdict']})
    write_csv(out/'xgb_exact_paired.csv',paired_rows)
    loo=[]
    for w in sensitivity:
        for f in w['fits']:
            loo.append(dict(n_max=w['n_max'],omitted_n=f['omitted_n'],
                 sizes=';'.join(map(str,f['included_sizes'])),draw_counts=';'.join(map(str,f['draw_counts'])),
                 slope=f.get('point'),ci_low=f.get('ci',[None,None])[0],ci_high=f.get('ci',[None,None])[1],
                 paired_resampling=f.get('paired_resampling'),inconclusive=f.get('inconclusive',False)))
    if loo:write_csv(out/'xgb_exact_leave_one_out.csv',loo)
    table=[r'\begin{table}[t]\centering\scriptsize',
      r'\caption{Separately registered XGBoost exact-tree, CPU, XGBoost 3.2.0: 100 depth-4 trees, learning rate 0.1, seed 0, one thread. Spread $V$ and order floor $F$ use 50 fixed queries; accuracy uses the first eight matching supports and 2000 fixed queries ($95\%$ support-level $t$ intervals). A zero observed floor gives $V/F=\infty$, without establishing exact invariance beyond these permutations.}',
      r'\label{tab:xgb-exact-cells}',r'\setlength{\tabcolsep}{5pt}',r'\begin{tabular}{rrrrcl}\toprule',
      r'$n$ & $R$ & $V$ & $F$ & $V/F$ & Accuracy ($95\%$ CI)\\\midrule']
    for row in levels:
        ratio=r'$\infty$' if row['floor']==0 else f"${row['ratio']:.3f}$"
        table.append(f"{row['n']:,} & {row['R']} & {row['spread']:.6f} & {row['floor']:.6f} & {ratio} & "
                     +f"${row['accuracy']:.4f}$ $[{row['accuracy_ci_low']:.4f},{row['accuracy_ci_high']:.4f}]$"+r' \\')
    table += [r'\bottomrule\end{tabular}',r'\end{table}']
    (out/'xgb_exact_cells.tex').write_text('\n'.join(table)+'\n')
    table=[r'\begin{table}[t]\centering\scriptsize',
      r'\caption{Exact-tree finite-range spread slopes with $10^4$ support-bootstrap percentile intervals. The last column ranges over leave-one-size-out point slopes; full omission intervals and draw counts are supplied in the reproduction outputs. Equal draw counts use paired indices across sizes; unequal counts use independent resampling at every size. None establishes an asymptotic rate.}',
      r'\label{tab:xgb-exact-slopes}',r'\begin{tabular}{lrrl}\toprule',
      r'Window & Slope & $95\%$ CI & One-size omission range\\\midrule']
    for f in fits:
        if f['eligible']:
            omissions=[q['point'] for w in sensitivity if w['n_max']==f['n_max'] for q in w['fits'] if q['omitted_n'] is not None and 'point' in q]
            table.append(f"$1024$--${f['n_max']:,}$ & ${f['point']:.3f}$ & $[{f['ci'][0]:.3f},{f['ci'][1]:.3f}]$ & $[{min(omissions):.3f},{max(omissions):.3f}]$"+r' \\')
        else:table.append(f"$1024$--${f['n_max']:,}$ & --- & --- & floor-excluded"+r' \\')
    table += [r'\bottomrule\end{tabular}',r'\end{table}']
    (out/'xgb_exact_slopes.tex').write_text('\n'.join(table)+'\n')
    from xgb_exact_paper import assets
    assets(result, out)
    print('Exact-tree:',[(f['n_max'],f.get('point'),f.get('ci')) for f in fits],flush=True)
    return result
