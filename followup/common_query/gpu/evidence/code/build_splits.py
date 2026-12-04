"""Rebuild historical splits from explicitly provided, hash-verified public caches."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def file_hash(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def array_record(a):
 a=np.ascontiguousarray(a)
 h=hashlib.sha256(str((a.shape,a.dtype.str)).encode());h.update(a.tobytes())
 return dict(shape=list(a.shape),dtype=a.dtype.str,sha256=h.hexdigest())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--requirements',type=Path,required=True);ap.add_argument('--higgs-cache',type=Path,required=True);ap.add_argument('--magic-cache',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 records=json.loads(args.requirements.read_text())['new_common_query_experiment_requirements']
 for dataset,target in [('higgs','class'),('magic','class:')]:
  source=getattr(args,dataset+'_cache');expected=next(x for x in records if x['role']==dataset+' input data')
  assert file_hash(source)==expected['cache_sha256'], 'Cache hash mismatch'
  frame=pd.read_parquet(source);columns=expected['columns'];X=frame[columns];y=frame[target];source_ids=np.arange(len(frame),dtype=np.int64)
  keep=(~X.isna().any(axis=1)&~y.isna()).to_numpy();X=X.loc[keep].reset_index(drop=True);y=y.loc[keep].reset_index(drop=True);source_ids=source_ids[keep]
  if dataset=='higgs':X=X.iloc[:50000];y=y.iloc[:50000];source_ids=source_ids[:50000]
  labels=y.astype('string');classes=sorted(labels.unique().tolist());assert len(classes)==2
  labels=labels.map({v:i for i,v in enumerate(classes)}).astype('int64').to_numpy()
  train,test=train_test_split(np.arange(len(labels)),test_size=.2,random_state=0,stratify=labels)
  values=X.to_numpy(dtype=np.float64)
  arrays=dict(X_train=values[train],y_train=labels[train],X_test=values[test],y_test=labels[test],train_row_ids=source_ids[train],test_row_ids=source_ids[test],train_cleaned_row_ids=train.astype(np.int64),test_cleaned_row_ids=test.astype(np.int64))
  if 'ID' in frame:
   ids=frame['ID'].to_numpy()[source_ids];assert np.issubdtype(ids.dtype,np.number)
   arrays.update(train_original_ID=ids[train],test_original_ID=ids[test])
  actual={key:array_record(a) for key,a in arrays.items()}
  for key,record in expected['alternative_array_manifest'].items():assert actual[key]==record,(dataset,key,actual[key],record)
  out=args.out/(dataset+'.npz')
  if out.exists():raise FileExistsError(out)
  np.savez_compressed(out,**arrays)
  validation=dict(dataset=dataset,status='verified_against_historical_split_array_hashes',npz_sha256=file_hash(out),source_cache_filename=source.name,source_cache_sha256=expected['cache_sha256'],source_openml_id=23512 if dataset=='higgs' else 1120,columns=columns,target=target,original_classes=classes,arrays=actual,row_identity='zero-based row ordinal in original cached parquet; cleaned-row indices also saved; MAGIC original ID column retained separately',selection='drop rows with missing features/target; HIGGS first50000; stratified80/20 random_state0; first50 unfiltered test queries',source_script_sha256=file_hash(__file__))
  (args.out/(dataset+'.validation.json')).write_text(json.dumps(validation,indent=2)+'\n')
  print(dataset,'verified',arrays['X_train'].shape,arrays['X_test'].shape,'npz_sha256',validation['npz_sha256'],flush=True)
if __name__=='__main__':main()
