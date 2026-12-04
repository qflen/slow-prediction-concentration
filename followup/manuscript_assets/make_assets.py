"""Manuscript assets from genuine stored metrics; no model calls."""
from pathlib import Path
import argparse, json, csv, hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--bundle',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 p=next((a.bundle/'runs').glob('*_ap-xgb-dh-higgs'))/'metrics.json'
 rows=sorted([r for r in json.loads(p.read_text()) if 1024<=r['n']<=32768],key=lambda r:r['n'])
 ns=np.array([r['n'] for r in rows]);v=np.array([np.asarray(r['probs']).std(axis=0,ddof=1).mean() for r in rows]);f=np.array([np.asarray(r['floor_probs']).std(axis=0,ddof=1).mean() for r in rows])
 assert np.allclose(v,[r['sd_mean'] for r in rows],atol=1e-12)
 assert np.allclose(f,[r['floor_mean'] for r in rows],atol=1e-12)
 valid=v>=3*f
 plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
 fig,ax=plt.subplots(figsize=(4.6,2.05));ax.plot(ns[valid],v[valid],'-o',color='#5a3b8c',markersize=4,label='Included spread')
 ax.scatter(ns[~valid],v[~valid],facecolors='white',edgecolors='#5a3b8c',s=35,zorder=5,label='Excluded spread')
 ax.scatter(ns[f>0],3*f[f>0],marker='x',s=32,c='#ad491e',label='3 × order floor')
 for x,y,r in zip(ns[~valid],v[~valid],np.array([r['ratio'] for r in rows])[~valid]):ax.annotate(f'V/F = {r:.3f}',(x,y),xytext=(-6,-17),textcoords='offset points',ha='right',fontsize=8)
 ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(ns,[f'{n//1024}k' for n in ns]);ax.set_xlabel('Context rows (k = 1,024)');ax.set_ylabel('Probability spread');ax.set_ylim(.025,.21);ax.legend(frameon=False,fontsize=7.5,loc='upper right');ax.spines[['top','right']].set_visible(False)
 fig.tight_layout(pad=.4);fig.savefig(a.out/'fig_histogram_exclusions.pdf',metadata={'CreationDate':None,'ModDate':None});fig.savefig(a.out/'fig_histogram_exclusions.png',dpi=180);plt.close(fig)
 # Frozen stack corroboration from the independent refit, distinct from missing raw deletion data.
 src=Path(__file__).resolve().parents[1]/'evidence_audit'
 vals=list(csv.DictReader((src/'fingerprint_mean_pair_exponents.csv').open()))
 (a.out/'asset_provenance.json').write_text(json.dumps({'source':str(p.relative_to(a.bundle)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'histogram_window':[1024,32768],'excluded_sizes':ns[~valid].tolist(),'fit_shown':False,'all_deletion_predictions_reconstructed':False},indent=2)+'\n')
if __name__=='__main__':main()
