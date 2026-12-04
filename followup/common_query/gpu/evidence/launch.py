from pathlib import Path
import os,sys,json,hashlib,subprocess,datetime
root=Path('/workspace/common-query');mode=sys.argv[1]
shards=[('higgs',[0,1,2]),('higgs',[3,4,5]),('magic',[0,1,2]),('magic',[3,4,5])]
if mode=='preflight':
 (root/'SHARD_PLAN.json').write_text(json.dumps({'recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'workers':[{'worker':i,'physical_gpu':i,'dataset':d,'support_seeds':s,'sizes':[64,128,256,512],'arms':['0','A','D','B']} for i,(d,s) in enumerate(shards)]},indent=2)+'\n')
base=[str(root/'env/bin/python'),str(root/'code/run_common_query.py'),'--device','cuda','--checkpoint',str(root/'models/tabpfn-v2.5-classifier-v2.5_default.ckpt'),'--protocol',str(root/'protocol/PROTOCOL.md'),'--protocol-sha256',hashlib.sha256((root/'protocol/PROTOCOL.md').read_bytes()).hexdigest()]
for d in ['higgs','magic']:base+=['--'+d+'-split',str(root/'inputs'/(d+'.npz')),'--'+d+'-validation',str(root/'inputs'/(d+'.validation.json'))]
children=[]
for i,(d,seeds) in enumerate(shards):
 cmd=base+['--out',str(root/'gpu-runs'/('worker'+str(i))),'--datasets',d]
 if mode=='preflight':cmd+=['--check-runtime-only']
 elif mode=='pilot':cmd+=['--sizes','64','--seeds',str(seeds[0]),'--arms','0','A','D','B']
 elif mode=='full':cmd+=['--seeds',*[str(s) for s in seeds],'--arms','0','A','D','B','--resume']
 else:raise ValueError(mode)
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(i)
 log=(root/(mode+'-worker'+str(i)+'.log')).open('w')
 p=subprocess.Popen(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
 children.append((i,p,log))
 status=[]
 for_record={'worker':i,'pid':p.pid,'mode':mode,'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
 (root/(mode+'-worker'+str(i)+'.pid.json')).write_text(json.dumps(for_record,indent=2)+'\n')
for i,p,log in children:
 code=p.wait();log.close();status.append({'worker':i,'exit_code':code})
(root/(mode+'-status.json')).write_text(json.dumps(status,indent=2)+'\n')
print(json.dumps(status),flush=True)
raise SystemExit(0 if all(r['exit_code']==0 for r in status) else 1)
