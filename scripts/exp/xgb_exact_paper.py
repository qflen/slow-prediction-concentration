"""Generate exact-tree manuscript number macros and paired comparison table."""
from pathlib import Path


def assets(result, out):
    out = Path(out)
    windows = {w['n_max']: w for w in result['windows']}
    cells = {c['n']: c for c in result['cells']}
    commands = {}
    for n, label in [(8192,'Short'), (16384,'Long'), (32768,'Full')]:
        fit = windows[n]
        if fit['eligible']:
            commands['Exact'+label+'Slope'] = f"{fit['point']:.3f}"
            commands['Exact'+label+'CI'] = f"[{fit['ci'][0]:.3f},{fit['ci'][1]:.3f}]"
    for n,label in [(16384,'Long'),(32768,'Full')]:
        commands['Exact'+label+'Accuracy'] = f"{cells[n]['accuracy']:.3f}"
    full = next(w for w in result['leave_one_size_out'] if w['n_max']==32768)
    values = [f['point'] for f in full['fits'] if f['omitted_n'] is not None]
    commands['ExactFullOmissionRange'] = f"[{min(values):.3f},{max(values):.3f}]"
    (out/'xgb_exact_numbers.tex').write_text(''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in commands.items()))
    lines = [r'\begin{table}[t]\centering\scriptsize',
        r'\caption{Paired spread-slope differences, checkpoint minus XGBoost exact-tree, on the same first $\min(R_{\rm checkpoint},R_{\rm exact})$ supports per size. Positive differences mean flatter checkpoint slopes. The same draw indices are resampled for both arms within each size, independently across sizes ($10^4$ resamples). Intervals are support-only and have no simultaneous-coverage claim; $32{,}768$-endpoint comparisons are descriptive. Checkpoint hardware follows Table~\ref{tab:spreaddh}; the exact-tree refit uses the laptop CPU.}',
        r'\label{tab:xgb-exact-paired}',r'\begin{tabular}{llrrl}\toprule',
        r'Checkpoint & Window & Difference & $95\%$ CI & Reading\\\midrule']
    names={'dh-mitra-higgs':'Mitra','dh-v25-higgs':'TabPFN v2.5','rh-v3-dh-higgs':'TabPFN v3',
           'rh-v1-dh-higgs':'TabPFN v1','rh-tabicl-dh-higgs':'TabICLv2','rh-tabfm-dh-higgs':'TabFM'}
    for p in result['paired_comparisons']:
        label=names[p['checkpoint']]
        if p['eligible']:
            lines.append(f"{label} & $1024$--${p['n_max']:,}$ & ${p['difference']:+.3f}$ & $[{p['ci_low']:+.3f},{p['ci_high']:+.3f}]$ & {('unresolved' if p['verdict'].lower() == 'level' else p['verdict'].lower())}"+r' \\')
        else:lines.append(f"{label} & $1024$--${p['n_max']:,}$ & --- & --- & excluded"+r' \\')
    lines += [r'\bottomrule\end{tabular}',r'\end{table}']
    (out/'xgb_exact_paired.tex').write_text('\n'.join(lines)+'\n')
