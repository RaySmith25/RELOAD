"""Recompute tables from exported records. No inference, training or feature extraction."""
import collections
import csv
import hashlib
import json
from pathlib import Path
import random
import numpy as np

ROOT = Path(__file__).resolve().parent

def require(condition, label):
    if not condition:
        raise ValueError(label)

def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))

def table(name):
    with (ROOT / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))

def raw(name):
    with (ROOT / 'records' / (name+'.jsonl')).open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)

def verify_files():
    for row in table("MANIFEST_SHA256.csv"):
        b = (ROOT / row['relative_path']).read_bytes()
        require(len(b) == int(row['bytes']) and hashlib.sha256(b).hexdigest() == row['sha256'], row['relative_path'])

def bootstrap(n, primary):
    if primary:
        g = random.Random(20260831)
        return np.fromiter((g.randrange(n) for _ in range(n*50000)), dtype=np.int32).reshape(50000,n)
    return np.random.default_rng(20261107).integers(0,n,size=(20000,n))

def estimate(a, b, index, ratio=True):
    def combine(x,y):
        return x/y if ratio else x-y
    values = []
    for start in range(0,len(index),1000):
        ix=index[start:start+1000]
        values.append(combine(a[ix].mean(1),b[ix].mean(1)))
    lo,hi=np.quantile(np.concatenate(values),[.025,.975])
    return [float(x) for x in (combine(a.mean(),b.mean()),lo,hi)]

def paired(name, steps, batch, expected, arms):
    groups = collections.defaultdict(dict)
    for row in raw(name):
        if (row.get('steps',1000),row.get('batch',1)) != (steps,batch):
            continue
        key=tuple(row['image_ids']) if 'image_ids' in row else (row['sample_index'],row['seed'],row['class_label'])
        method=row['method']
        require(key not in groups[method], 'Duplicate row in '+name)
        groups[method][key]=row
        if name.startswith('T2'):
            require(row['clean_latency_eligible']==(name=='T2_dedicated'), 'eligibility')
            require(row['external_process_observed']==(name=='T2_shared'), 'sharing')
        require(row['active_ranks']==(1 if name=='T3' or method=='target' else 8), 'active ranks')
    first=sorted(next(iter(groups.values())))
    require(len(first)==expected and len(groups)==arms, 'case or arm count in '+name)
    require(all(sorted(d)==first for d in groups.values()), 'unpaired records')
    if name in ('T1','T3'):
        require([k[0] for k in first]==list(range(256)), 'sample index')
    else:
        require(sorted(i for key in first for i in key)==list(range(expected*batch)), 'ID coverage')
    def a(method,field):
        return np.array([groups[method][i][field] for i in first],dtype=float)
    out={'n_pairs':expected, 'seconds_per_batch':{},'mean_AL':{},'mean_calls':{}}
    for m in sorted(groups):
        t=a(m,'wall_seconds')
        out['seconds_per_batch'][m]=float(t.mean())
        out['mean_calls'][m]=float(a(m,'target_forwards').mean())
        if m!='target':
            out['mean_AL'][m]=float(a(m,'strict_al').mean())
            out.setdefault('round_ms',{})[m]=float(1000*t.sum()/a(m,'speculative_rounds').sum())
            out.setdefault('pooled_acceptance',{})[m]=float(a(m,'accepted_sum').sum()/a(m,'proposed_sum').sum())
    if name=='T3':
        return out
    f,r='free180','reload_role7000'
    left,right=a(f,'elapsed_s'),a(r,'elapsed_s')
    out['faster_pairs']=int((right<left).sum())
    out['percent_latency_reduction']=float(100*(1-right.mean()/left.mean()))
    if name=='T4':
        af,ar=a(f,'strict_al'),a(r,'strict_al')
        lower=ar<af
        timing={'pairs':expected,'faster':int((right<left).sum()),
                'lower_AL':int(lower.sum()),'faster_with_lower_AL':int((lower & (right<left)).sum())}
        for m in (f,r):
            rounds=a(m,'speculative_rounds')
            require(np.all(rounds>0) and np.array_equal(a(m,'elapsed_s'),a(m,'wall_seconds')),'round times')
            mean_rounds=float(rounds.mean())
            ms=out['round_ms'][m]
            t=out['seconds_per_batch'][m]
            require(abs(mean_rounds*ms/1000-t)<1e-10,'round factorization')
            timing[m]=dict(rounds=mean_rounds,ms=ms,seconds=t,al=out['mean_AL'][m],
                           calls=out['mean_calls'][m],draft=float(a(m,'drafter_forwards').mean()))
        timing['change_pct']={k:100*(timing[r][k]/timing[f][k]-1) for k in timing[f]}
        timing['time_saved_pct']=-timing['change_pct']['seconds']
        out['round_breakdown']=timing
    if name=='T2_shared':
        out['descriptive_ratio_only']=float(left.mean()/right.mean())
        return out
    idx=bootstrap(expected,name=='T1')
    out['speedup_over_FREE']=estimate(left,right,idx)
    out['AL_ratio']=estimate(a(r,'strict_al'),a(f,'strict_al'),idx)
    out['AL_delta']=estimate(a(r,'strict_al'),a(f,'strict_al'),idx,False)
    out['calls_saved']=estimate(a(f,'target_forwards'),a(r,'target_forwards'),idx,False)
    if 'target' in groups:
        out['speedup_over_target']=estimate(a('target','elapsed_s'),right,idx)
    return out

def training():
    t=read('protocol/training.json')
    e=read('protocol/early_budget.json')
    def estimate_cost(k):
        rec=t[k]
        return t['base_gpu_assumption']*rec['observed_hours']*(1+rec['missing_updates']/rec['executed_updates_approx'])
    full=estimate_cost('reload')+t['full_adapter_training_seconds']/3600
    free=estimate_cost('free')
    first=t['reload']['observed_hours']*30020/t['reload']['executed_updates_approx']
    early=4*(first+e['first_resume_window_hours'])+e['actual_new_adaptation_gpu_hours']
    interp=early-4*1194*e['first_resume_window_hours']/(85250-30020)
    train=t['stage_I_parameters']['trainable']
    adapter=t['stage_II_training_object_parameters']['trainable']
    require(29*1152*8==adapter and train<t['stage_I_parameters']['total'],'parameter accounting')
    return dict(reload_full=full,free_full=free,early_conservative=early,early_interpolated=interp,
                percent_difference=100*(early/free-1),percent_of_trainable_base=100*adapter/train)

def main():
    verify_files()
    result={'T1':paired('T1',1000,1,256,3),'T3':paired('T3',1000,1,256,7)}
    for s in (1000,250):
        for scenario in ('T2_dedicated','T2_shared'):
            result[f'{scenario}_{s}']=paired(scenario,s,1,128,2)
        for batch in ([1,2,4] if s==1000 else [1]):
            result[f'T4_{s}_b{batch}']=paired('T4',s,batch,256//batch,3)
            if 'T5' not in result:
                result['T5']={}
            result['T5'][f'{s}_b{batch}']=result[f'T4_{s}_b{batch}']['round_breakdown']
    result['training_GPU_hours_and_parameter_share']=training()
    single=collections.defaultdict(list)
    for rec in raw('single_gpu'):
        require(rec['batch_size']==1,'single GPU batch')
        single[rec['method']+'_'+str(rec['sampling_steps'])].append(rec['sampling_seconds'])
    require(len(single)==4 and all(len(v)==5000 for v in single.values()),'single GPU sample counts')
    result['single_gpu_seconds']={k:float(np.mean(v)) for k,v in single.items()}
    print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))

if __name__=='__main__':
    main()
