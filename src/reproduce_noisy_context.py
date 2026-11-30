"""Reproduce the independent-noise point-leader comparison used in the article."""
from pathlib import Path
import json, platform
import numpy as np
import pandas as pd
from run_acquisition import make_truth, estimate
from run_policy_comparison import LAYOUTS, fixed_plans, adaptive, verification


def run(out):
    n,seed,bootstrap=2000,20261108,1000
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    checks=verification()
    rows=[];contrasts=[];worlds=[]
    for fi,family in enumerate(('scalar','two_objective')):
        rng=np.random.default_rng(np.random.SeedSequence([seed,fi]))
        q=make_truth(rng,n,family);sensor=rng.normal(size=(n,44))
        boots=np.random.default_rng(seed+fi+700).integers(0,n,(bootstrap,n))
        for layout,masks in LAYOUTS.items():
            plans=fixed_plans(np.random.default_rng(seed+fi+200),n,masks)
            noise=.1*sensor
            plans['gp_ucb'],_=adaptive(q,plans['repeat'][:,:17],noise)
            for budget in (0,4,8,16,27):
                v={arm:estimate(q,s,noise,budget,'mean') for arm,s in plans.items()}
                if budget==0:
                    for arm in ('expand','gp_ucb'):
                        for k in range(5):np.testing.assert_array_equal(v[arm][k],v['repeat'][k])
                for arm,r in v.items():
                    valid=r[4];covered=np.array([len(set(row)) for row in plans[arm][:,:17+budget]])
                    rows.append(dict(family=family,layout=layout,budget=budget,arm=arm,n_worlds=n,n_unique_truth=int(valid.sum()),recovery=float(r[1][valid].mean()),mean_l1=float(r[0].mean()),tie_rate=float(r[2].mean()),regret=float(r[3].mean()),mean_observed_nonempty_supports=float(covered.mean())))
                    if budget==16:
                        worlds.append(pd.DataFrame(dict(family=family,layout=layout,arm=arm,world=np.arange(n),correct_top=r[1],unique_true_top=valid)))
                for arm,ref in (('expand','repeat'),('gp_ucb','repeat'),('gp_ucb','expand')):
                    d=np.where(v[ref][4],v[arm][1].astype(float)-v[ref][1].astype(float),np.nan)
                    lo,hi=np.nanquantile(np.nanmean(d[boots],axis=1),[.025,.975])
                    contrasts.append(dict(family=family,layout=layout,budget=budget,arm=arm,reference=ref,difference=float(np.nanmean(d)),ci_low=lo,ci_high=hi))
    s=pd.DataFrame(rows);p=pd.DataFrame(contrasts)
    s.to_csv(out/'noisy_context_summary.csv',index=False)
    p.to_csv(out/'noisy_context_paired.csv',index=False)
    pd.concat(worlds,ignore_index=True).to_csv(out/'noisy_context_budget16_worlds.csv',index=False)
    s[['family','layout','budget','arm','n_unique_truth','recovery']].to_csv(out/'noisy_context_recovery.csv',index=False)
    p[p.budget.eq(16)].to_csv(out/'noisy_context_budget16_paired.csv',index=False)
    (out/'noisy_context_config.json').write_text(json.dumps(dict(seed=seed,worlds_per_family=n,bootstrap=bootstrap,noise_sd=.1,pooling='mean',python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,checks=checks),indent=2)+'\n')
    print(s.query('budget==16').to_string(index=False))


if __name__=='__main__':
    run(Path(__file__).resolve().parent/'results')
