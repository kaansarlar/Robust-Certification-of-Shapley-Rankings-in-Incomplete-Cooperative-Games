"""Coverage-sensitive reduced-solver benchmark; no dense MILP above n=8."""
from pathlib import Path
import json, platform, time
from itertools import permutations
import numpy as np
import pandas as pd
import scipy
from pairwise import bracket, envelope
from reduced_margin import solve_pair
from completion import solve


def run():
    rng=np.random.default_rng(20261203)
    rows=[]
    for n in (5,6,8,10,12,15,20):
        N=1<<n
        ids=np.arange(N)
        for kind in ('sparse','dense','planted','mixed'):
            for rep in range(3 if n<=12 else 1):
                if n>=15 and kind=='dense':continue
                # Bounded score tables, including a deliberately mixed neutral pattern.
                l=np.zeros(N);u=np.ones(N);l[0]=u[0]=0.
                k=4 if kind=='sparse' else min(N-1,round(.25*(N-1))) if kind=='dense' else min(N-1,2*n)
                obs=rng.choice(ids[1:],k,replace=False)
                l[obs]=u[obs]=rng.uniform(.1,.9,k)
                if kind=='planted':
                    for j in range(n):l[1<<j]=u[1<<j]=.3
                    l[1]=u[1]=1.
                if kind=='mixed':
                    l[[1,2]]=u[[1,2]]=.1
                    l[[5,10]]=u[[5,10]]=.8
                    l[[6,9]]=u[[6,9]]=.2
                    # Neutral singleton scores remain unknown.
                    l[[4,8]]=0;u[[4,8]]=1.
                t=time.perf_counter();r=bracket(l,u,0,1);s= time.perf_counter()-t
                # Fixed split budget avoids conflating unresolved cases with failures.
                budget=500 if n<=10 else 50 if n<=15 else 2
                t=time.perf_counter();e=solve_pair(l,u,0,1,max_splits=budget);dt=time.perf_counter()-t
                assert e['lower_bound']>=r['lower_bound']-2e-9
                assert e['witness_margin']<=r['witness_margin']+2e-9
                q=e['witness_scores']; assert np.all(l<=q) and np.all(q<=u)
                if kind=='planted':assert e['lower_bound']>0
                exact=None;milp_time=None;milp_status='not_run'
                if n<=8:
                    known=np.flatnonzero(l==u)
                    try:
                        t=time.perf_counter();exact=solve(n,{int(s):float(l[s]) for s in known},1.,0,'min',contrast=1)['value'];milp_time=time.perf_counter()-t
                        assert e['lower_bound']<=exact+2e-7 and exact<=e['witness_margin']+2e-7
                        milp_status='verified'
                    except RuntimeError as exc:
                        milp_status=str(exc)
                rows.append(dict(n=n,kind=kind,rep=rep,fixed=int(np.sum(l==u)),screen_seconds=s,
                                 reduced_seconds=dt,root_gap=r['gap'],final_gap=e['gap'],resolved=e['resolved'],
                                 lower=e['lower_bound'],upper=e['witness_margin'],splits=e['splits'],
                                 pending=e['pending'],split_budget=budget,milp=exact,milp_seconds=milp_time,
                                 milp_status=milp_status))
                print(n,kind,rep,'resolved',e['resolved'],'splits',e['splits'],'seconds',round(dt,4),flush=True)
    out=Path(__file__).resolve().parent/'results';out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'reduced_scaling.csv',index=False)
    (out/'reduced_scaling_config.json').write_text(json.dumps(dict(seed=20261203,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
        scope='one ordered contrast per instance; pilot stress tests, not full ranking; split limit explicitly reported; n>=15 omits dense cases',reference='MILP only for n<=8'),indent=2)+'\n')

if __name__=='__main__':
    run()
