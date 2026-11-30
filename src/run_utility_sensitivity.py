"""Recompute the seven retrospective utility settings without changing eligibility."""
from pathlib import Path
import numpy as np
import pandas as pd
from completion import envelope, weights
from run_magnetic import normalize, P

SETTINGS=((250,350,50),(225,325,50),(275,375,50),(250,350,25),
          (250,350,100),(200,300,50),(300,400,50))
OUT=Path(__file__).resolve().parent/'results'


def scores(frame,n,lo,hi,decay):
    distance=np.maximum.reduce([lo-frame.Ttr_K.to_numpy(),
                               np.zeros(len(frame)),frame.Ttr_K.to_numpy()-hi])
    utility=np.sqrt(np.exp(-distance/decay)*frame.DS2.to_numpy()/100)
    q=np.zeros(1<<n)
    np.maximum.at(q,frame['mask'].to_numpy(dtype=int),utility)
    v=envelope(q)
    return v, weights(n)@v


def main():
    raw,_,f,hc,_,_=normalize()
    assert (len(raw),len(f),len(hc))==(1113,140,71)
    rows=[]
    for lo,hi,d in SETTINGS:
        _,phi=scores(f,5,lo,hi,d)
        vh,ph=scores(hc,2,lo,hi,d)
        m=float(vh[1]-vh[2])
        assert abs(m-(ph[0]-ph[1]))<1e-12
        leaders=';'.join(p for p,x in zip(P,phi) if phi.max()-x<=1e-10)
        rows.append(dict(lo=lo,hi=hi,decay=d,catalog_leader=leaders,
                         hc_margin=m,hc_leader='H' if m>1e-10 else 'C' if m< -1e-10 else 'None',
                         **{f'phi_{p}':x for p,x in zip(P,phi)},
                         hc_phi_H=ph[0],hc_phi_C=ph[1]))
    OUT.mkdir(exist_ok=True)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'nims_utility_sensitivity.csv',index=False)
    print(df.to_string(index=False))

if __name__=='__main__':
    main()
