#!/usr/bin/env python3
"""Independent CUDA evidence verifier; reads archive files, never calls models.

Uses no production analyzer function. All grid validation precedes independently
computed mean-pair slopes and the four seed-paired Holm tests. Requires numpy/scipy.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import numpy as np
from scipy.stats import t as student_t

DATASETS=('higgs','magic'); SIZES=(64,128,256,512); SEEDS=tuple(range(6)); ARMS=('0','A','D','B')
CHECKPOINT='5d7170e2d3af01f9c501bb09ec3bd12e9944f8604de18002c647873c6ec04a12'
PROTOCOL='362051858a657701a1a85b307a4e81bf4359e1efcd54c7fe0e086591498fb6dd'
RELEASED_PROTOCOL='f6ca993c40d60b1aea16170a56dabce1f1fcf2015a7b9c20af43763be03c3512'
RUNNER='689f2afca01044d20cb276f9f4015edfbd20028b77d6855ac395b2fe953721e4'
HELPER='c8549ac07580959f65e5767354c50bd0d60f1008f5d7198a3c3b4adaabd528ed'


def need(condition,message):
    if not condition: raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def ah(a):
    a=np.ascontiguousarray(a); h=hashlib.sha256(str((a.shape,a.dtype.str)).encode()); h.update(a.tobytes()); return h.hexdigest()


def canonical(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def read(path): return json.loads(Path(path).read_text())
def arrays(path):
    with np.load(path,allow_pickle=False) as z: return {k:z[k].copy() for k in z.files}


def same(a,b,label):
    need(a.dtype==b.dtype and a.shape==b.shape and np.array_equal(a,b),label)


def manifest(path,coverage=True):
    root=path.parent.resolve(); seen=set()
    for line in path.read_text().splitlines():
        expected,name=line.split('  ',1); pp=PurePosixPath(name)
        need(len(expected)==64 and not pp.is_absolute() and '..' not in pp.parts and '\\' not in name and name not in seen,'unsafe/duplicate manifest name')
        target=root/name
        need(target.resolve().is_relative_to(root) and target.is_file(),'manifest target absent/escaped')
        need(not any(p.is_symlink() for p in [target,*target.parents] if p.is_relative_to(root)),'manifest symlink')
        need(sha(target)==expected,'manifest hash mismatch: '+name);seen.add(name)
    if coverage:
        inventory={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p!=path}
        need(inventory==seen,'manifest coverage mismatch: '+str(sorted(inventory^seen)))
    return len(seen)


def design(d,n,seed):
    rng=np.random.default_rng(seed)
    s=rng.choice(len(d['X_train']),n,replace=False)
    unused=rng.choice(len(d['X_test']),240,replace=False)
    deleted=rng.choice(n,32,replace=False);q=np.arange(50,dtype=np.int64)
    keep=np.array([np.delete(np.arange(n,dtype=np.int64),i) for i in deleted])
    reorder=np.array([np.r_[k,i] for k,i in zip(keep,deleted)])
    out=dict(X_support=d['X_train'][s],y_support=d['y_train'][s],support_indices=s,support_original_row_ids=d['train_row_ids'][s],X_query=d['X_test'][q],y_query=d['y_test'][q],query_indices=q,query_original_row_ids=d['test_row_ids'][q],deletion_indices=deleted,keep_indices=keep,reordered_support_indices=reorder,historical_unused_candidate_pool=unused)
    for suffix in ('cleaned_row_ids','original_ID'):
        if 'train_'+suffix in d:
            out['support_'+suffix]=d['train_'+suffix][s];out['query_'+suffix]=d['test_'+suffix][q]
    return out


def check_prediction(p,m,q=50):
    need(p.shape==(q,2) and m.shape==(q,) and p.dtype.kind=='f' and m.dtype==np.float64,'prediction shape/dtype')
    need(np.isfinite(p).all() and np.isfinite(m).all() and (p>=0).all() and (p<=1).all(),'nonfinite/out-of-range prediction')
    need(np.allclose(p.sum(-1),1,atol=2e-6,rtol=0),'probability simplex')
    c=np.clip(p.astype(np.float64),1e-12,1-1e-12);v=np.log(c[:,1])-np.log(c[:,0])
    need(np.allclose(m,v,rtol=2e-10,atol=2e-10),'margin recomputation')
    return int(np.count_nonzero(c!=p.astype(np.float64)))


def pair_mean(x):
    # Direct enumeration independently checks the production order-statistic formula.
    x=np.asarray(x,np.float64)
    return float(np.mean([np.abs(x[i]-x[j]).mean() for i in range(32) for j in range(i+1,32)]))


def verify(root):
    counts={}; hashes={}; checks=[]; cells={}; configs=[]; diagnostic_summary=[]
    need(root.is_dir(),'input root missing')
    retrieval_entries=manifest(root/'RETRIEVAL_SHA256SUMS')
    shards=read(root/'SHARD_PLAN.json')['workers']
    need(len(shards)==4,'shard plan worker count')
    for i,shard in enumerate(shards):
        need(shard==dict(worker=i,physical_gpu=i,dataset='higgs' if i<2 else 'magic',support_seeds=[0,1,2] if i%2==0 else [3,4,5],sizes=list(SIZES),arms=list(ARMS)),'recorded shard plan differs')
    launcher=(root/'launch.py').read_text()
    need("env['CUDA_VISIBLE_DEVICES']=str(i)" in launcher and "('higgs',[0,1,2]),('higgs',[3,4,5]),('magic',[0,1,2]),('magic',[3,4,5])" in launcher,'launcher shard mapping')
    completion=read(root/'completion-receipt.json')
    need(completion['complete_cells']==192 and completion['full_status']==[dict(worker=i,exit_code=0) for i in range(4)],'completion receipt')
    hashes['launch.py']=sha(root/'launch.py');hashes['SHARD_PLAN.json']=sha(root/'SHARD_PLAN.json')
    # The portable payload has protocol/code and worker subtrees, not local CPU roots.
    protocol=root/'protocol/PROTOCOL.md';need(sha(protocol)==RELEASED_PROTOCOL,'released protocol differs from the documented public redaction')
    receipt=read(root/'protocol/FROZEN_RECEIPT.json')
    for rel,digest in receipt['files'].items():
        portable=rel.replace('gpu-protocol/','protocol/',1).replace('gpu-code/','code/',1)
        if portable=='protocol/PROTOCOL.md':
            need(digest==PROTOCOL and sha(root/portable)==RELEASED_PROTOCOL,'recorded original or released protocol mismatch')
        else:
            need(sha(root/portable)==digest,'frozen source/receipt mismatch: '+portable)
        hashes[portable]=sha(root/portable)
    hashes['protocol/PROTOCOL.md']=RELEASED_PROTOCOL
    inputs={}
    for d in DATASETS:
        p=root/'inputs'/f'{d}.npz';v=read(root/'inputs'/f'{d}.validation.json');data=arrays(p)
        need(v['dataset']==d and v['status']=='verified_against_historical_split_array_hashes','input status')
        need(sha(p)==v['npz_sha256'] and set(data)==set(v['arrays']),'input file/hash/key mismatch')
        for key,a in data.items():
            e=v['arrays'][key];need(list(a.shape)==e['shape'] and a.dtype.str==e['dtype'] and ah(a)==e['sha256'],'input array mismatch: '+d+'/'+key)
        expected={'higgs':((40000,28),(10000,28)),'magic':((15216,10),(3804,10))}[d]
        need((data['X_train'].shape,data['X_test'].shape)==expected,'input feature count/split shapes')
        need(len(v['columns'])==expected[0][1],'column count')
        inputs[d]=data;hashes[str(p.relative_to(root))]=sha(p)
    designs={(d,n,s):design(inputs[d],n,s) for d in DATASETS for n in SIZES for s in SEEDS}
    all_metadata=list((root/'gpu-runs').glob('worker*/cells/*/n*/seed*/*/metadata.json'))
    need(len(all_metadata)==192,'expected192cell metadata records')
    attempt_dirs=list((root/'gpu-runs').glob('worker*/cells/*/n*/seed*/*/attempt-*'))
    need(len(attempt_dirs)==192,'unexpected extra/failed attempt; retain and audit separately')
    need(len(list((root/'gpu-runs').rglob('cell.npz')))==192,'aggregate NPZ inventory')
    need(len(list((root/'gpu-runs').rglob('*.npz')))==13248,'full worker NPZ inventory')
    call_total=0;trace_calls=0;manifest_total=0;warnings_total=0;clip_total=0
    for worker in range(4):
        w=root/'gpu-runs'/f'worker{worker}'
        need(w.is_dir(),'worker missing')
        manifest_total+=manifest(w/'SHA256SUMS')
        config=read(w/'config.json');configs.append(config)
        need(config['execution_variant']=='fresh_cuda_grid_no_cpu_cells' and config['device']=='cuda' and config['precision']=='torch.float32','non-CUDA config')
        need(config['protocol_sha256']==PROTOCOL and sha(w/'PROTOCOL.md')==RELEASED_PROTOCOL and config['checkpoint_sha256']==CHECKPOINT,'worker provenance')
        need(config['intended_sizes']==list(SIZES) and config['intended_seeds']==list(SEEDS) and config['intended_arms']==list(ARMS) and config['primary_arms']==['0','A'],'intended grid differs')
        need(config['k']==32 and config['n_query']==50 and config['classifier_random_state']==0 and config['global_random_seeds']==0 and config['native_threads']==1 and config['n_preprocessing_jobs']==1 and config['n_estimators']==1,'common settings')
        need(config['source_hashes']=={'run_common_query.py':RUNNER,'common_query_arms.py':HELPER},'runner source version')
        for name,h in config['source_hashes'].items():need(sha(w/'sources'/name)==h,'archived inference source')
        for name,h in config['package_source_hashes'].items():need(sha(w/'sources/runtime'/name)==h,'archived runtime source')
        env=config['environment'];cuda=env['cuda']
        need(env['packages']['tabpfn']=='8.2.0' and env['packages']['torch']=='2.9.1+cu128' and env['torch_deterministic_algorithms'] is True,'runtime mismatch')
        need(cuda['selected_logical_device']==0 and cuda['visible_device_count']==1 and 'H100' in cuda['gpu_name'],'GPU selection/model')
        for name,value in dict(matmul_allow_tf32=False,cudnn_allow_tf32=False,float32_matmul_precision='highest',cudnn_benchmark=False,cudnn_deterministic=True,cublas_workspace_config=':4096:8').items():need(cuda[name]==value,'CUDA math setting: '+name)
        need(cuda['linked_cuda_version']=='12.8' and cuda['compute_capability']==[9,0],'CUDA/capability')
        need(all('580.126.09' in row for row in cuda['nvidia_smi_gpu_driver_rows']),'driver version')
        reg=read(w/'registration_receipt.json');need(reg['protocol_sha256']==PROTOCOL and reg['source_hashes']==config['source_hashes'],'worker registration')
        for d in DATASETS:
            need(read(w/'input_validation'/f'{d}.json')==read(root/'inputs'/f'{d}.validation.json'),'worker validation snapshot')
            need(config['inputs'][d]['npz_sha256']==sha(root/'inputs'/f'{d}.npz'),'worker input NPZ hash')
            need(config['inputs'][d]['validation_sha256']==sha(root/'inputs'/f'{d}.validation.json'),'worker validation hash')
        for key,expected in designs.items():
            d,n,s=key;a=arrays(w/'designs'/d/f'n{n}_s{s}.npz');need(set(a)==set(expected),'preevaluation design keys')
            for f in expected:same(a[f],expected[f],'preevaluation design '+str(key)+' '+f)
        invocations=list((w/'invocations').glob('*.json'));need(bool(invocations),'missing invocation')
        for path in invocations:
            inv=read(path);need(inv['status']=='complete','incomplete invocation')
            need(inv['settings_sha256']==canonical(config),'invocation settings')
        expected_d='higgs' if worker<2 else 'magic';expected_seeds=(0,1,2) if worker%2==0 else (3,4,5)
        paths=sorted(w.glob('cells/*/n*/seed*/*/metadata.json'));need(len(paths)==48,'worker cell count')
        for mp in paths:
            m=read(mp);key=(m['dataset'],m['n'],m['seed'],m['arm']);d,n,s,arm=key
            need(d==expected_d and s in expected_seeds and n in SIZES and arm in ARMS and key not in cells,'duplicate/wrong shard cell')
            need(m['cell_status']=='complete' and m['schema_version']==1 and m['k']==32 and m['n_query']==50 and m['calls']==66,'incomplete or wrong-cell schema')
            need(m['probability_class_order']==[0,1] and m['protocol_sha256']==PROTOCOL and m['settings_sha256']==canonical(config),'cell provenance')
            need(m['device']=='cuda' and m['precision']=='torch.float32' and m['native_threads']==1 and m['checkpoint_sha256']==CHECKPOINT and m['constructor_random_state']==0 and m['support_seed']==s,'cell execution')
            constructor=m['constructor']
            expected_ctor=dict(device='cuda',n_estimators=1,random_state=0,inference_precision='torch.float32',ignore_pretraining_limits=True,n_preprocessing_jobs=1,model_path={'checkpoint_sha256':CHECKPOINT},inference_config={'FINGERPRINT_FEATURE':False} if arm=='A' else None)
            for f,v in expected_ctor.items():need(constructor[f]==v,'constructor setting '+f)
            need(bool(m['arm_scheme']),'arm intervention not documented')
            expected=designs[(d,n,s)];sig=canonical(dict(settings_sha256=canonical(config),dataset=d,n=n,seed=s,arm=arm,design_arrays={f:ah(v) for f,v in expected.items()}))
            need(m['cell_signature']==sig,'cell signature')
            cell=mp.parent;ap=cell/m['attempt'];status=read(ap/'attempt_status.json')
            need(status['status']=='complete' and status['cell_npz_sha256']==m['cell_npz_sha256'] and sha(cell/'cell.npz')==m['cell_npz_sha256'],'completed-cell hash')
            a=arrays(cell/'cell.npz');ad=arrays(ap/'design.npz');need(set(ad)==set(expected),'attempt design keys')
            for f in expected:same(a[f],expected[f],'aggregate design '+str(key)+' '+f);same(ad[f],expected[f],'attempt design '+f)
            for f,shape in dict(base_probabilities=(50,2),base_repeat_probabilities=(50,2),base_margins=(50,),base_repeat_margins=(50,),reordered_base_probabilities=(32,50,2),deletion_probabilities=(32,50,2),reordered_base_margins=(32,50),deletion_margins=(32,50)).items():need(a[f].shape==shape,'aggregate shape '+f)
            same(a['base_probabilities'],a['base_repeat_probabilities'],'base repeat identity');same(a['base_margins'],a['base_repeat_margins'],'base margin repeat')
            need(m['base_repeat_max_abs_probability_difference']==0,'repeat metadata')
            records=[json.loads(line) for line in (ap/'calls.jsonl').read_text().splitlines()]
            expected_names=['base','base_repeat']+[name for j in range(32) for name in (f'reordered_base_{j:02}',f'delete_{j:02}')]
            need([r['call'] for r in records]==expected_names,'call records missing/duplicated/outoforder')
            need(len(list((ap/'calls').glob('*.npz')))==66,'call NPZ inventory')
            callclips=0;callwarnings=0
            warning_types=Counter()
            diagnostic=(n==256 and s==0);need(m['diagnostic_trace_arrays']==diagnostic,'trace policy')
            for r in records:
                name=r['call'];pred=ap/r['prediction_file'];need(pred.resolve().is_relative_to(ap.resolve()) and sha(pred)==r['sha256'],'call path/hash')
                x=arrays(pred);p,margin=x['probabilities'],x['margins']
                clipped=check_prediction(p,margin);callclips+=clipped;callwarnings+=len(r['warnings'])
                warning_types.update(w['category']+': '+w['message'] for w in r['warnings'])
                need(r['clipped_values']==clipped and r['probability_dtype']==p.dtype.str and r['fitted_n_estimators']==1 and r['call_status']=='complete','call fields')
                need(r['fitted_devices']==['cuda:0'],'actual CUDA device')
                need(r['n_query']==50 and r['seconds']>=0,'call query/time')
                if name=='base' or name=='base_repeat': prefix=name;idx=None
                elif name.startswith('reordered_base_'):prefix='reordered_base';idx=int(name[-2:])
                else:prefix='deletion';idx=int(name[-2:])
                apred=a[prefix+'_probabilities'] if idx is None else a[prefix+'_probabilities'][idx]
                amargin=a[prefix+'_margins'] if idx is None else a[prefix+'_margins'][idx]
                same(p,apred,'raw-to-aggregate probabilities');same(margin,amargin,'raw-to-aggregate margin')
                ns=n-1 if prefix=='deletion' else n;need(r['n_support']==ns,'call support count')
                if arm=='A':need(r['fingerprint_events']==[],'fingerprint present in A')
                else:
                    events=r['fingerprint_events'];need(len(events)==2 and [e['rows'] for e in events]==[ns,50],'fingerprint event shape')
                    if arm=='B':need(all(e['salt']==m['base_salt'] for e in events),'B salt mismatch')
                if diagnostic:
                    trace_calls+=1
                    need(x['cpu_pipeline_support_0'].shape[0]==ns and x['cpu_pipeline_transform_1'].shape[0]==50,'diagnostic transformed rowcounts')
                    if arm=='A':need(not any(f.startswith('fingerprint') for f in x),'A fingerprint trace')
                    else:need(x['fingerprint_values_0'].shape==(ns,1) and x['fingerprint_values_1'].shape==(50,1),'diagnostic fingerprint shapes')
                call_total+=1
            need(callclips==m['clipped_values'],'cell clipping count');clip_total+=callclips;warnings_total+=callwarnings
            need(dict(warning_types)==m['warnings'],'warning summary differs from call records')
            diag=read(ap/'diagnostics.json');need(len(diag)==32,'diagnostic count')
            for j,item in enumerate(diag):
                need(item['deletion_position']==j and item['deleted_support_position']==int(expected['deletion_indices'][j]),'diagnostic position')
                if arm=='D':need(item['retained_fingerprint_equal_original']==1 and item['query_fingerprint_exact_original'] is True and item['query_cpu_output_exact'] is True,'D instability')
                if arm=='B':need(item['salt_original']==item['salt_reordered']==item['salt_deleted']==m['base_salt'],'B diagnostic salt')
                if arm=='A':need(item['fingerprint_feature_absent'] is True,'A diagnostic fingerprint')
            if diagnostic:
                bt=arrays(ap/'calls/base.npz')
                for j,keep in enumerate(expected['keep_indices']):
                    dt=arrays(ap/'calls'/f'delete_{j:02}.npz');rt=arrays(ap/'calls'/f'reordered_base_{j:02}.npz');item=diag[j]
                    need(bool(np.array_equal(bt['cpu_pipeline_support_0'][keep],dt['cpu_pipeline_support_0']))==item['retained_cpu_output_exact'],'saved CPU retained equality')
                    need(bool(np.array_equal(bt['cpu_pipeline_transform_1'],dt['cpu_pipeline_transform_1']))==item['query_cpu_output_exact'],'saved query equality')
                    if arm!='A':
                        eq=float(np.mean(bt['fingerprint_values_0'][keep]==dt['fingerprint_values_0']));req=float(np.mean(rt['fingerprint_values_0'][:-1]==dt['fingerprint_values_0']))
                        need(eq==item['retained_fingerprint_equal_original'] and req==item['retained_fingerprint_equal_reordered_base'],'fingerprint equality recomputation')
                        need(bool(np.array_equal(bt['fingerprint_values_1'],dt['fingerprint_values_1']))==item['query_fingerprint_exact_original'],'query fingerprint recomputation')
                diagnostic_summary.append(dict(dataset=d,n=n,seed=s,arm=arm,retained_equal_min=min(x.get('retained_fingerprint_equal_original',1) for x in diag),query_cpu_exact_all=all(x['query_cpu_output_exact'] for x in diag)))
            cells[key]=(m,a)
    expected_keys={(d,n,s,a) for d in DATASETS for n in SIZES for s in SEEDS for a in ARMS}
    need(set(cells)==expected_keys,'full-grid key mismatch')
    need(all(c==configs[0] for c in configs),'worker common configs differ')
    for d,n,s in designs:
        base=cells[(d,n,s,'0')]
        for arm in ('A','D','B'):
            other=cells[(d,n,s,arm)]
            for field in designs[(d,n,s)]:same(base[1][field],other[1][field],'matched-arm design '+field)
            c0={k:v for k,v in base[0]['constructor'].items() if k!='inference_config'};ca={k:v for k,v in other[0]['constructor'].items() if k!='inference_config'};need(c0==ca,'matched constructor')
            if arm=='D':same(base[1]['base_probabilities'],other[1]['base_probabilities'],'0/D original base identity')
    need(call_total==12672 and trace_calls==528,'final call/trace count')
    # Scientific quantities are computed only after all checks above have passed.
    stats={};exponents=[]
    for key,(_,a) in sorted(cells.items()):
        for scale,x in [('probability',a['deletion_probabilities'][:,:,1]),('margin',a['deletion_margins'])]:
            value=pair_mean(x);need(np.isfinite(value) and value>0,'nonpositive meanpair endpoint');stats[key+(scale,)]=value
    x=np.log(np.array(SIZES,dtype=float));xc=x-x.mean();exps={}
    for d in DATASETS:
        for arm in ARMS:
            for scale in ('probability','margin'):
                for s in SEEDS:
                    y=np.log([stats[(d,n,s,arm,scale)] for n in SIZES]);b=-float(np.dot(xc,y-y.mean())/np.dot(xc,xc))
                    exps[(d,arm,scale,s)]=b;exponents.append(dict(dataset=d,arm=arm,scale=scale,seed=s,exponent=b))
    primary=[]
    for d in DATASETS:
        for scale in ('probability','margin'):
            differences=np.array([exps[(d,'A',scale,s)]-exps[(d,'0',scale,s)] for s in SEEDS]);mean=float(differences.mean());se=float(differences.std(ddof=1)/np.sqrt(6));need(se>0,'undefined zero-variance primary t')
            t=mean/se;p=float(2*student_t.sf(abs(t),5));delta=float(student_t.ppf(.975,5)*se)
            primary.append(dict(dataset=d,scale=scale,seed_differences=differences.tolist(),mean=mean,se=se,t=t,df=5,ci95=[mean-delta,mean+delta],p_two_sided=p))
    order=sorted(range(4),key=lambda i:primary[i]['p_two_sided']);previous=0
    for rank,i in enumerate(order):
        adjusted=min(1,max(previous,(4-rank)*primary[i]['p_two_sided']));primary[i]['p_holm']=adjusted;previous=adjusted
    checks=['all192gridkeysunique_complete','all96primarycellsvalid','fourworker_manifests_complete','recorded_original_and_released_protocol_source_checkpoint_hashes','every_fullinput_array_hash','all48cohort_designs_independently_reconstructed','all192worker_level_design_files','all192attempt_designs','common50unfilteredqueries','exact_paired_supports_and_deletions','original_retained_row_order','all12672callfiles_hashes_shapes_classes_margins','all12672rawcall_to_aggregate_exact','all192base_repeat_exact','all48zero_D_base_exact','all_cuda_devices_fp32_tf32off_deterministic','allcontrols_metadata_diagnostics','all528diagnostic_call_traces_verified','direct496pair_mean_independent','four_size_seed_slopes_independent','four_paired_t5_Holm_tests_independent']
    checks+=['full_retrieval_manifest_coverage','exact_shard_plan_and_launcher','all192attempts_complete_no_extra_attempts','full13248worker_npz_inventory','warning_summaries_match_raw_calls']
    return dict(status='passed',scope='Full fresh CUDA grid, independently checked without importing production analyzer',checks=checks,counts=dict(cells=192,primary_cells=96,cohorts=48,workers=4,attempts=192,npz_files=13248,calls=call_total,diagnostic_calls=trace_calls,manifest_entries=manifest_total,retrieval_entries=retrieval_entries,warnings=warnings_total,clipped_probability_values=clip_total),input_hashes=hashes,diagnostics=diagnostic_summary,per_seed_exponents=exponents,primary_tests=primary,cell_mean_pair=[dict(dataset=k[0],n=k[1],seed=k[2],arm=k[3],scale=k[4],mean_pair=v) for k,v in sorted(stats.items())],limitations=['Fixed50queries; seed-level inference only','D freezes specified CPU pipeline and TorchSoftClip stages, not all classifier state','B pins original salt, not guaranteed retained-map stability','Hashes/local timestamps are not independent preregistration','CPU pilots excluded entirely'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    need(not a.out.exists(),'output exists; refuse overwrite')
    try: result=verify(a.input.resolve())
    except Exception as e:
        result=dict(status='failed',error_type=type(e).__name__,error=str(e));a.out.write_text(json.dumps(result,indent=2)+'\n');raise
    result['verifier_sha256']=sha(__file__)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(status=result['status'],counts=result['counts'],primary_tests=result['primary_tests']),indent=2))
if __name__=='__main__':main()
