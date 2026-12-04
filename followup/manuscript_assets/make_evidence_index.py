"""Current manuscript locations and evidence links, retaining historical index separately."""
from pathlib import Path
import re,csv,json,argparse

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--bundle',type=Path,required=True);a=ap.parse_args()
 root=Path(__file__).resolve().parents[2];main=root/'writeup/paper/main.tex';index={}
 for p in [a.bundle/'INDEX.json',*sorted(a.bundle.glob('INDEX_ADDITIONS*.json'))]:index.update(json.loads(p.read_text())['tag_to_dirs'])
 old=list(csv.DictReader((root/'appendix_run_index.csv').open()))
 oldtags={}
 for r in old:oldtags.setdefault(r['latex_label'],set()).update(r['run_tags'].split(';'))
 oldtags['tab:probability-means']=oldtags.get('tab:k13',set())
 explicit={
 'tab:spread-main':{'ask4-mitra-higgs-var','ask3-mitra-magic-var','ask4-tabicl-higgs-var','c7-tabicl-magic-var','ask4-v25-higgs-var','ask4-v25-magic-var','ask4-v3-higgs-var','rh-v3-magic-var','ask1-v1-var-higgs','ask1-v1-var-magic','tfs-tabfm-higgs','tfs-tabfm-magic','ca-logreg-higgs','ca-logreg-magic','rh-logreg-c1e6-higgs','ma-c1e6-magic','dh-mitra-higgs','rh-tabicl-dh-higgs','dh-v25-higgs','rh-v3-dh-higgs','rh-v1-dh-higgs','rh-tabfm-dh-higgs','dh-logreg-higgs','rh-logreg-c1e6-dh-higgs'},
 'tab:main':{'k7-*','k8-tabpfn25-B','k11-magic-*','k12-magic-tabpfn3-B','t9l-arm0-inf-*','t9l-armA-inf-*','ask2-*','rh-v3-inf-higgs','rh-v3A-inf-higgs','v3defp-armA-inf-magic','rh-v3-exact-higgs','rh-v3A-exact-higgs','rh-v3-exact-magic','rh-v3A-exact-magic','kn-refit-higgs','kn-refit-magic','kn-classical-higgs','kn-classical-magic'},
 'tab:fingerprint-summary':{'t9l-arm0-inf-magic','t9l-armA-inf-magic','ask2-exact-v25-magic','ask2-exact-v25A-magic','dacc-*'},
 'tab:posthoc-joint-spread':{'dh-v25-higgs','rh-v3-dh-higgs','rh-tabicl-dh-higgs','rh-tabfm-dh-higgs','dh-logreg-higgs','xgb-exact-dh-higgs','ap-acc-dh-*'},
 'fig:spreadacc':{'dh-v25-higgs','rh-v3-dh-higgs','rh-tabicl-dh-higgs','rh-tabfm-dh-higgs','dh-logreg-higgs','xgb-exact-dh-higgs','ap-acc-dh-*'},
 }
 # Read the plotting source's literal map without importing/executing plotting code.
 import ast
 tree=ast.parse((root/'scripts/exp/make_figures.py').read_text())
 plotruns=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SPREAD_RUNS' for t in n.targets))
 explicit['fig:spread']={r.split('_',1)[1] for r in plotruns.values()}
 allruns=[x.name for x in (a.bundle/'runs').iterdir() if x.is_dir()]
 import fnmatch
 def resolve(tags):
  dirs=set();unresolved=[]
  for tag in tags:
   tag=tag.strip().replace('\\_','_')
   if not tag:continue
   found=index.get(tag,[]) or [r for r in allruns if fnmatch.fnmatch(r,'*_'+tag)]
   if not found:unresolved.append(tag)
   dirs.update(found)
  return sorted(dirs),unresolved
 rows=[]
 sources=[main,*sorted((main.parent/'tables').glob('*.tex')),root/'followup/robustness/table.tex']
 for p in sources:
  text=p.read_text()
  for m in re.finditer(r'\\begin\{(table|figure)\}.*?\\end\{\1\}',text,re.S):
   lab=re.search(r'\\label\{([^}]+)\}',m.group());
   if not lab:continue
   label=lab.group(1);tags=set()
   for refs in re.findall(r'\\runref\{([^}]+)\}',m.group()):tags.update(re.split(r',\s*',refs.replace('\n',' ')))
   tags.update(explicit.get(label,set()))
   if not tags:tags.update(oldtags.get(label,set()))
   if label.startswith('tab:xgb-exact'):tags={'xgb-exact-dh-higgs'}
   if label=='tab:xgb-exact-paired':tags.update({'dh-mitra-higgs','rh-tabicl-dh-higgs','dh-v25-higgs','rh-v3-dh-higgs','rh-v1-dh-higgs','rh-tabfm-dh-higgs'})
   if label=='tab:classical-all-deletion':tags={'kn-classical-higgs','kn-classical-magic'}
   if label=='tab:spread-loo':tags={'dh-*','rh-v3-dh-higgs','rh-v1-dh-higgs','rh-tabicl-dh-higgs','rh-tabfm-dh-higgs','rh-logreg-c1e6-dh-higgs','ap-xgb-dh-higgs','ap-knnsqrt-dh-higgs'}
   dirs,missing=resolve(tags)
   if missing:raise ValueError((label,missing))
   common_query = label in {'tab:common-query', 'tab:common-query-controls', 'tab:common-query-quality'}
   if not dirs and not common_query:raise ValueError('No evidence links for '+label)
   tier='Historical cell summaries and configuration records; raw deletion coverage varies by arm and is itemized in docs/EVIDENCE_GUIDE.md'
   if label=='tab:exactsup':tier='48 original TabICLv2 RMS matrices permit direct rescore; other historical foundation-model influence arms have stored cell summaries but their raw deletion matrices are outside this ZIP'
   if 'spread' in label or label.startswith('tab:xgb-exact') or label in {'tab:posthoc-joint-spread','fig:xgb-histogram'}:tier='Stored spread/floor summaries plus available probability matrices; raw coverage varies by run and is itemized in followup/evidence_audit/json_prediction_coverage.csv'
   if label in {'tab:spread-main','tab:posthoc-joint-spread','fig:spreadacc','fig:xgb-histogram'} or label.startswith('tab:xgb-exact'):tier='Genuine stored probability matrices with matching design/summary checks and recorded floor rules'
   if label=='tab:classical-all-deletion':tier='All 96 genuine classical deletion NPZ files, refitted and reconstructed sampled controls'
   if label in {'tab:accdh','tab:overlap'}:tier='Genuine stored probability matrices and support/block indices, with recorded accuracy/overlap summaries; design and inference limits retained'
   if label=='tab:witness':tier='Genuine mixture probability/order-floor matrices plus recorded label-flip and accuracy diagnostics'
   if label=='tab:dacc':tier='Recorded paired accuracy cell summaries on common unfiltered 200 queries; no equivalence claim'
   if label=='tab:models':tier='Checkpoint/configuration metadata, supplied provenance and cited public model disclosures'
   if common_query:
    tier='192 matched CUDA cells with raw deletion and per-call predictions; one checkpoint, two datasets, six support seeds, four sizes (64--512), 50 fixed unfiltered queries per dataset; primary four-test family and exploratory controls/quality separated'
    dirs=['followup/common_query/gpu/evidence/gpu-runs']
   rows.append(dict(kind=m.group(1),label=label,source_file=str(p.relative_to(root)),source_line=text[:m.start()].count('\n')+1,evidence_level=tier,run_tags=';'.join(sorted(tags)),run_directories=';'.join(dirs),new_analysis='followup/common_query/gpu/analysis/' if common_query else 'followup/robustness/' if label=='tab:posthoc-joint-spread' else ('followup/manuscript_assets/' if label=='fig:xgb-histogram' else '')))
 # New findings visible in prose as well as tables.
 for label,tags,path,level in [
 ('same-query frozen-stack corroboration',{'t9l-arm0-inf-*','t9l-armD-inf-*'},'followup/evidence_audit/fingerprint_paired_contrasts.csv','Independent summary refit plus base-array and source-path pairing checks; not fingerprint-only causality'),
 ('completed common-query experiment',set(),'followup/common_query/gpu/analysis/analysis.json','192 completed CUDA cells, 12672 archived prediction calls, common unfiltered queries/supports/deletions; 48 original TabICLv2 RMS matrices are included separately; other historical matrices are outside this ZIP and the principal August fingerprint ladder did not store matrices'),
 ]:
  dirs,_=resolve(tags);rows.append(dict(kind='prose/protocol',label=label,source_file=path,source_line=1,evidence_level=level,run_tags=';'.join(sorted(tags)),run_directories=';'.join(dirs),new_analysis=str(Path(path).parent)))
 out=root/'docs/EVIDENCE_INDEX.csv'
 with out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('Mapped',len(rows),'current tables/figures/new analyses')
if __name__=='__main__':main()
