"""Paired evaluation of certificate-directed exact revelation."""
from pathlib import Path
import argparse, json, sys, time
import numpy as np
import pandas as pd
from certificate_acquisition import ContrastScreen, certificate_trace
from pairwise import bracket
from completion import weights, envelope
from run_acquisition import make_truth

MODES=['random','singleton_first','width','certificate']
LAYOUTS={'veto':[0,6,22,11,15],'nonveto':[0,6,21,11,29]}

def verify():
    rng=np.random.default_rng(873)
    for n in (2,3,4,5):
        sc=ContrastScreen(n)
        l=rng.uniform(0,.4,(6,1<<n));u=l+rng.uniform(0,.6,l.shape);u[:,0]=l[:,0]
        z=sc.bounds(l,u)
        for k in range(len(l)):
            for i,j in sc.pairs:
                assert abs(z[k,i,j]-bracket(l[k],u[k],i,j)['lower_bound'])<1e-12
        q=rng.uniform(0,1,1<<n);q[0]=0
        phi=weights(n)@envelope(q)
        a=sc.bounds(q,q)
        for i,j in sc.pairs:
            assert abs(a[i,j]-(phi[i]-phi[j]))<1e-12
    # Identical revealed data imply identical next actions under altered hidden truth.
    sc=ContrastScreen(5); q=np.linspace(0,1,32)
    l=np.zeros(32);u=np.ones(32);u[0]=0
    initial=LAYOUTS['veto']
    l[initial]=u[initial]=q[initial]
    q2=1-q;q2[initial]=q[initial]
    l2=np.zeros(32);u2=np.ones(32);u2[0]=0;l2[initial]=u2[initial]=q2[initial]
    for mode in MODES:
        assert sc.choose(l,u,mode,np.random.default_rng(1))==sc.choose(l2,u2,mode,np.random.default_rng(1))
    return {'batch_scalar_consistency':True,'complete_game_identity':True,'first_choice_hidden_truth_invariance':True}


def run(worlds,seed,bootstrap):
    checks=verify();sc=ContrastScreen(5);W=weights(5)
    out=Path(__file__).resolve().parent/'results';out.mkdir(exist_ok=True)
    rows=[];start=time.perf_counter()
    for fi,family in enumerate(('scalar','two_objective','quantized','planted')):
        rng=np.random.default_rng(np.random.SeedSequence([seed,fi]))
        q=make_truth(rng,worlds,'scalar' if family in ('scalar','quantized','planted') else 'two_objective')
        if family=='quantized':q=np.round(q*4)/4
        if family=='planted':
            q*=.85
            # A randomly planted singleton reaches the cap.
            for k in range(worlds):q[k,1<<int(rng.integers(5))]=1.
        true=np.array([W@envelope(z) for z in q])
        for layout,init in LAYOUTS.items():
            for k,z in enumerate(q):
                ix=np.flatnonzero(np.isclose(true[k],true[k].max(),atol=1e-9,rtol=0))
                true_top=int(ix[0]) if len(ix)==1 else -1
                for mi,mode in enumerate(MODES):
                    r=np.random.default_rng(np.random.SeedSequence([seed,fi,k,mi,0 if layout=='veto' else 1]))
                    tick=time.perf_counter()
                    leader,budget,seq,merits=certificate_trace(z,init,mode,r,sc)
                    elapsed=time.perf_counter()-tick
                    assert leader<0 or leader==true_top
                    assert true_top<0 or leader==true_top
                    assert all(b>=a-1e-10 for a,b in zip(merits,merits[1:]))
                    rows.append(dict(family=family,layout=layout,world=k,policy=mode,true_top=true_top,
                                     certified=leader>=0,leader=leader,budget=budget,seconds=elapsed,
                                     order=';'.join(map(str,seq))))
            print(family,layout,'complete',flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'certificate_worlds.csv',index=False)
    summary=[];contrasts=[]
    for (family,layout),g in df.groupby(['family','layout']):
        wide=g.pivot(index='world',columns='policy',values='budget')
        valid=g[g.policy.eq('random')].set_index('world').true_top>=0
        wide=wide.loc[valid]
        for policy,h in g.groupby('policy'):
            z=h[h.true_top>=0]
            summary.append(dict(family=family,layout=layout,policy=policy,worlds=len(h),
                                unique_truth=len(z),ties=len(h)-len(z),
                                certificates=int(h.certified.sum()),false_certificates=int(((h.leader!=h.true_top)&h.certified).sum()),
                                mean_budget=float(z.budget.mean()),median_budget=float(z.budget.median()),
                                rate_at_4=float((z.budget<=4).mean()),rate_at_8=float((z.budget<=8).mean()),
                                rate_at_16=float((z.budget<=16).mean()),mean_seconds=float(h.seconds.mean())))
            if policy!='random' and len(wide):
                d=(wide[policy]-wide['random']).to_numpy()
                draws=np.random.default_rng(np.random.SeedSequence([seed,77])).integers(0,len(d),(bootstrap,len(d)))
                ci=np.quantile(d[draws].mean(1),[.025,.975])
                contrasts.append(dict(family=family,layout=layout,policy=policy,difference=float(d.mean()),
                                      ci_low=float(ci[0]),ci_high=float(ci[1]),worlds=len(d)))
    pd.DataFrame(summary).to_csv(out/'certificate_summary.csv',index=False)
    pd.DataFrame(contrasts).to_csv(out/'certificate_paired_differences.csv',index=False)
    (out/'certificate_config.json').write_text(json.dumps(dict(seed=seed,worlds_per_family=worlds,bootstrap=bootstrap,
        policies=MODES,layouts=LAYOUTS,checks=checks,elapsed_seconds=time.perf_counter()-start,
        evidence='simulated noiseless exact score revelation; hypothetical outcome weights are heuristic',
        note='Budget counts distinct newly revealed supports. Tied truth games excluded from time-to-certificate means.'),indent=2)+'\n')
    print(pd.DataFrame(summary).to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worlds',type=int,default=64)
    p.add_argument('--seed',type=int,default=20261130);p.add_argument('--bootstrap',type=int,default=1000)
    a=p.parse_args();run(a.worlds,a.seed,a.bootstrap)
