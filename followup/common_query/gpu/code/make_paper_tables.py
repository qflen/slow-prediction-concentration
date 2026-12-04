"""Generate CUDA-followup manuscript tables solely from archived analysis JSON."""
from pathlib import Path
import argparse,json,hashlib
ap=argparse.ArgumentParser();ap.add_argument('--analysis',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
r=json.loads(a.analysis.read_text());assert r['metadata']['analysis_status']=='complete_requested_gpu_grid'
def fmt(x):return f'{x:.3f}'
def signed(x):return f'{x:+.3f}'
def interval(row):return f"[{signed(row['ci95_low'])},{signed(row['ci95_high'])}]"
def summary(d,arm,scale):return next(x for x in r['exponent_summaries'] if x['dataset']==d and x['arm']==arm and x['scale']==scale and x['statistic']=='mean_pair')
def start(columns, placement='t'):return [r'\begin{table}['+placement+']',r'\centering\small',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{'+columns+'}',r'\toprule']
def finish(lines,caption,label,name):
 lines += [r'\bottomrule',r'\end{tabular}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\end{table}']
 (a.out/name).write_text('\n'.join(lines)+'\n')
lines=start('llrrrr', placement='H');lines += [r'Dataset & Scale & Shipped $\alpha$ & Off $\alpha$ & Paired $\Delta$ [95\% CI] & Holm $p$ \\',r'\midrule']
for t in r['primary_tests']:
 d,scale=t['dataset'],t['scale'];b=summary(d,'0',scale);off=summary(d,'A',scale)
 lines.append(f"{d} & {scale} & {fmt(b['mean'])} ({fmt(b['se'])}) & {fmt(off['mean'])} ({fmt(off['se'])}) & {signed(t['mean'])} {interval(t)} & {t['p_holm']:.5f}"+r' \\')
finish(lines,r'Prospective common-query TabPFN v2.5 follow-up: primary mean-pair influence exponents over $n=64,128,256,512$, $k=32$, six paired seeds, and the same 50 unfiltered queries per dataset. Exponents are means (SE); $\Delta$ is fingerprint off minus shipped. Intervals are ordinary $t_5$ intervals, not simultaneous. The four two-sided contrasts form one Holm family. CUDA fp32, one estimator; all 96 primary and 96 exploratory-control cells completed. Larger $\alpha$ means faster decay in this window, not an asymptotic guarantee or improved accuracy.','tab:common-query','common_query_primary.tex')
lines=start('lllrrr');lines += [r'Dataset & Scale & Control & $\alpha$ (SE) & Control minus shipped & 95\% CI \\',r'\midrule']
for d in ['higgs','magic']:
 for scale in ['probability','margin']:
  for arm in ['D','B']:
   t=next(x for x in r['exploratory_contrasts'] if x['dataset']==d and x['scale']==scale and x['arm_minus_0']==arm and x['statistic']=='mean_pair');b=summary(d,arm,scale)
   lines.append(f"{d} & {scale} & {arm} & {fmt(b['mean'])} ({fmt(b['se'])}) & {signed(t['mean'])} & {interval(t)}"+r' \\')
finish(lines,r'Exploratory mean-pair influence exponents on the common-query six-seed, four-size grid. D freezes the original-support CPU preprocessing pipeline and torch soft-clip state once; B pins the original full-support salt while refitting other preprocessing. These definitions differ from the historical controls. Seed-paired intervals are ordinary, unadjusted $t_5$ intervals and are outside the primary four-test family. D preserves retained fingerprints; B does not.','tab:common-query-controls','common_query_controls.tex')
lines=start('llrrr');lines += [r'Dataset & Metric & Shipped & Off minus shipped & 95\% CI \\',r'\midrule']
for d in ['higgs','magic']:
 for metric in ['accuracy','log_loss','brier']:
  t=next(x for x in r['exploratory_quality_contrasts'] if x['dataset']==d and x['arm_minus_0']=='A' and x['metric']==metric)
  b=sum(x[metric] for x in r['quality_per_seed'] if x['dataset']==d and x['arm']=='0')/6
  lines.append(f"{d} & {metric.replace('_',' ')} & {b:.4f} & {t['mean']:+.4f} & [{t['ci95_low']:+.4f},{t['ci95_high']:+.4f}]"+r' \\')
finish(lines,r'Exploratory original-base prediction quality on the same 50 unfiltered queries. Average the four sizes within each seed before paired inference over six seeds. Accuracy is a fraction; lower log loss and Brier score are better. Intervals are ordinary unadjusted $t_5$ intervals and do not establish equivalence. D and B equal shipped on the original base by construction. All per-cell and per-seed scores are archived.','tab:common-query-quality','common_query_quality.tex')
(a.out/'common_query_tables_provenance.json').write_text(json.dumps({'analysis_sha256':hashlib.sha256(a.analysis.read_bytes()).hexdigest(),'source':'archived probability-derived analysis; no expected-output substitution','tables':['common_query_primary.tex','common_query_controls.tex','common_query_quality.tex']},indent=2)+'\n')
