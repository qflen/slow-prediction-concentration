"""Inventory included run evidence without inferring absent predictions or source.

python inventory.py --bundle /path/to/runref_bundle --out /new/output
Runtime source hashes can differ after documented anonymization. A recorded hash,
local time, or receipt is not an independent timestamp authority.
"""
from __future__ import annotations
import argparse, collections, csv, hashlib, json
from pathlib import Path
import numpy as np

PREDICTION_FIELDS={'probs','floor_probs','base_margins','base_p','base','basep','D','DP','deletion_probabilities','deletion_margins','base_probabilities','base_candidate_probabilities'}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(1048576),b''):h.update(data)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--bundle',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    results=[]; compact=[]; jsonrows=[]
    for run in sorted((a.bundle/'runs').iterdir()):
        if not run.is_dir():continue
        files=sorted(p for p in run.rglob('*') if p.is_file())
        names=[str(p.relative_to(run)) for p in files]
        prov=json.loads((run/'provenance.json').read_text()) if (run/'provenance.json').exists() else {}
        configs=[n for n in names if 'config' in n and n.endswith('.json')]
        logs=[n for n in names if n.endswith('.log') or n=='log.txt']
        sources=[n for n in names if n.startswith(('source/', 'sources/'))]
        receipts=[n for n in names if 'receipt' in n and n.endswith('.json')]
        registrations=[n for n in names if 'preregister' in n and n.endswith('.md')]
        declarations={k:prov[k] for k in ('runner_script','runner_script_sha256','source_json','source_json_sha256','sources','started_utc','completed_utc','finished_utc','created_at','result_mtime','registration') if k in prov}
        source_checks=[]
        for name in sources:
            source_path=name.split('/',1)[1]; declared=prov.get('sources',{}).get(source_path)
            actual=sha(run/name)
            source_checks.append(dict(path=name,actual_sha256=actual,recorded_sha256=declared,matches_recorded=None if declared is None else declared==actual))
        arrays=[]
        for path in files:
            if path.suffix not in ('.npz','.npy'):continue
            if path.suffix=='.npz':
                with np.load(path,allow_pickle=False) as z: fields={key:dict(shape=list(z[key].shape),dtype=str(z[key].dtype)) for key in z.files}
            else:
                z=np.load(path,allow_pickle=False);fields={'array':dict(shape=list(z.shape),dtype=str(z.dtype))}
            arrays.append(dict(path=str(path.relative_to(run)),sha256=sha(path),fields=fields))
        json_prediction_files=[]
        for path in files:
            if path.suffix!='.json' or path.name in ('provenance.json','config.json','environment.json','data_manifest.json','registration_receipt.json') or 'source' in path.parts:continue
            try:o=json.loads(path.read_text())
            except (ValueError,UnicodeError):continue
            cells=o if isinstance(o,list) else []
            cells=[r for r in cells if isinstance(r,dict)]
            if path.name=='metrics.json':
                probabilities=[r for r in cells if 'probs' in r]
                jsonrows.append(dict(path=str(path.relative_to(a.bundle)),cells=len(cells),probability_matrix_cells=len(probabilities),influence_summary_cells=sum('Q_pair' in r for r in cells),raw_file_reference_cells=sum('raw_file' in r for r in cells),probability_shapes=json.dumps([{'n':r.get('n'),'rows':len(r['probs']),'queries':len(r['probs'][0]) if r['probs'] and isinstance(r['probs'][0],list) else None} for r in probabilities])))
            fields=collections.Counter(k for r in cells for k in r if k in PREDICTION_FIELDS)
            if fields:json_prediction_files.append(dict(path=str(path.relative_to(run)),cells=len(cells),prediction_field_cell_counts=dict(sorted(fields.items()))))
        item=dict(run=run.name,file_count=len(files),files=names,configuration_files=configs,log_files=logs,provenance_present=bool(prov),recorded_provenance=declarations,source_snapshots=source_checks,registration_files=registrations,receipt_files=receipts,prediction_array_files=arrays,json_prediction_fields=json_prediction_files,timing_limit='Any local timestamp or content hash records an assertion/order; it is not independent tamper-evident preregistration. Absence of source snapshots is not repaired by hashes.')
        results.append(item)
        compact.append(dict(run=run.name,files=len(files),configurations=len(configs),logs=len(logs),provenance=bool(prov),source_files=len(sources),registrations=len(registrations),receipts=len(receipts),binary_prediction_or_data_files=len(arrays),json_files_with_prediction_fields=len(json_prediction_files)))
    (a.out/'run_evidence_inventory.json').write_text(json.dumps(results,indent=2)+'\n')
    for name,rows in [('run_evidence_inventory.csv',compact),('json_prediction_coverage.csv',jsonrows)]:
        with (a.out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=dict(runs=len(results),runs_with_runtime_source_snapshots=sum(bool(r['source_snapshots']) for r in results),runs_with_local_receipt=sum(bool(r['receipt_files']) for r in results),npz_files=sum(len(r['prediction_array_files']) for r in results),metric_files=len(jsonrows),files_with_probs=sum(r['probability_matrix_cells']>0 for r in jsonrows),probs_cells=sum(r['probability_matrix_cells'] for r in jsonrows),influence_summary_cells=sum(r['influence_summary_cells'] for r in jsonrows))
    (a.out/'inventory_summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
