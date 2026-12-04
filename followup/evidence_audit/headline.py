"""Independent headline/accuracy cross-check from supplied probability matrices."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.stats import t

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--bundle',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 runs=a.bundle/'runs';inputs={}
 def read(tag,name='metrics.json'):
  p=next(runs.glob('*_'+tag))/name;raw=p.read_bytes();inputs[str(p.relative_to(a.bundle))]=hashlib.sha256(raw).hexdigest();return json.loads(raw)
 labels=np.asarray(read('xgb-exact-dh-higgs','queries.json')['labels']);assert labels.shape==(2000,)
 accuracy=[]
 for model in ['v25','v3','tabicl','tabfm','mitra','logreg','logreg-c1e6','knnsqrt','xgb','xgb-exact']:
  rows=read('xgb-exact-dh-higgs','accuracy.json') if model=='xgb-exact' else read('ap-acc-dh-'+model)
  for r in rows:
   p=np.asarray(r['probs']);assert p.shape==(8,2000)
   acc=((p>.5)==labels).mean(1);pc=np.clip(p,1e-12,1-1e-12)
   ll=-(labels*np.log(pc)+(1-labels)*np.log1p(-pc)).mean(1)
   # Match the supplied accuracy runners' explicit 1e-12 probability clipping.
   np.testing.assert_allclose(acc,[q['acc'] for q in r['per_support']],atol=1e-14,rtol=0)
   np.testing.assert_allclose(ll,[q['logloss'] for q in r['per_support']],atol=1e-12,rtol=1e-12)
   half=t.ppf(.975,7)*acc.std(ddof=1)/np.sqrt(8)
   np.testing.assert_allclose([acc.mean()-half,acc.mean()+half],r['acc_t95'],atol=1e-14,rtol=0)
   accuracy.append(dict(model=model,n=r['n'],accuracy=float(acc.mean()),accuracy_sd=float(acc.std(ddof=1)),logloss=float(ll.mean()),supports=8,queries=2000))
 slopes=[]
 for tag in ['dh-v25-higgs','rh-v3-dh-higgs','rh-tabicl-dh-higgs','rh-tabfm-dh-higgs','dh-logreg-higgs','xgb-exact-dh-higgs']:
  rows=sorted([r for r in read(tag) if 1024<=r['n']<=16384],key=lambda r:r['n']);assert len(rows)==5
  x=np.log([r['n'] for r in rows]);v=np.array([np.asarray(r['probs']).std(0,ddof=1).mean() for r in rows]);y=np.log(v)
  slope=float(np.dot(x-x.mean(),y-y.mean())/np.dot(x-x.mean(),x-x.mean()))
  slopes.append(dict(tag=tag,slope=slope,n16384_spread=float(v[-1])))
 result=dict(status='independent verification from stored probabilities',query_label_scope='Exact-tree included labels plus recorded common held-out row order; historical query feature identities cannot be freshly verified without absent feature arrays',accuracy_cells=accuracy,principal_spread=slopes,inputs=inputs)
 (a.out/'headline_checks.json').write_text(json.dumps(result,indent=2)+'\n');print('Verified',len(accuracy),'accuracy/logloss/interval cells and',len(slopes),'headline spread slopes')
if __name__=='__main__':main()
