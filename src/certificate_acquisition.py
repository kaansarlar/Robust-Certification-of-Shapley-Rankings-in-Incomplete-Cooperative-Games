"""Noiseless support-revelation policies for strict Shapley rank certification."""
from itertools import permutations
from math import comb
import numpy as np


class ContrastScreen:
    """Vectorized lower bounds for independent support-score boxes."""
    def __init__(self, n):
        self.n = n
        self.N = 1 << n
        ids = np.arange(self.N)
        self.pairs = list(permutations(range(n), 2))
        self.neutral = np.array([ids[(ids & ((1 << i) | (1 << j))) == 0]
                                 for i, j in self.pairs])
        self.left = self.neutral | np.array([1 << i for i,j in self.pairs])[:,None]
        self.right = self.neutral | np.array([1 << j for i,j in self.pairs])[:,None]
        self.weights = np.array([1/((n-1)*comb(n-2,int(s).bit_count())) for s in self.neutral[0]])
        self.exclusive_j = np.array([((ids & (1<<j))!=0)&((ids & (1<<i))==0) for i,j in self.pairs])
        self.neither = np.array([(ids & ((1<<i)|(1<<j)))==0 for i,j in self.pairs])

    def envelope(self, x):
        x=x.copy()
        shape=x.shape
        for k in range(self.n):
            b=1<<k
            z=x.reshape(*shape[:-1],-1,2*b)
            np.maximum(z[...,:b],z[...,b:],out=z[...,b:])
        return x

    def bounds(self, l, u):
        """Input shape (..., 2^n); output (..., n, n) with +inf diagonal."""
        l,u=np.asarray(l,float),np.asarray(u,float)
        if l.shape!=u.shape or l.shape[-1]!=self.N:
            raise ValueError('Invalid score table shape.')
        if np.any(l>u) or np.any(l<0) or not np.isfinite(l).all() or not np.isfinite(u).all() or np.any(l[...,0]!=u[...,0]):
            raise ValueError('Invalid score intervals.')
        shape=l.shape[:-1]
        a=np.where(self.exclusive_j,u[...,None,:],l[...,None,:])
        b=np.where(self.neither,u[...,None,:],a)
        a,b=self.envelope(a),self.envelope(b)
        li=np.broadcast_to(self.left,(*shape,*self.left.shape))
        ri=np.broadcast_to(self.right,(*shape,*self.right.shape))
        d=np.take_along_axis(a,li,-1)-np.take_along_axis(a,ri,-1)
        e=np.take_along_axis(b,li,-1)-np.take_along_axis(b,ri,-1)
        v=np.sum(np.minimum(d,e)*self.weights,axis=-1)
        m=np.full((*shape,self.n,self.n),np.inf)
        for k,(i,j) in enumerate(self.pairs):
            m[...,i,j]=v[...,k]
        return m

    def merit(self,l,u):
        return self.bounds(l,u).min(-1).max(-1)

    def choose(self,l,u,mode,rng):
        """Select using current bounds only; no truth table is accepted."""
        choices=np.flatnonzero(u-l>1e-12)
        if len(choices)==0:
            raise ValueError('No uncertain support remains.')
        if mode=='random':
            return int(rng.choice(choices))
        if mode=='singleton_first':
            k=min(int(s).bit_count() for s in choices)
            return int(rng.choice([s for s in choices if int(s).bit_count()==k]))
        if mode=='width':
            # Weighted total contrast exposure: i-exclusive or j-exclusive
            # and neutral supports; avoid supports containing both.
            score=np.zeros(len(choices))
            for a,(i,j) in enumerate(self.pairs):
                for b,s in enumerate(choices):
                    if (s&(1<<i)) and (s&(1<<j)):
                        continue
                    other=int(s)&~((1<<i)|(1<<j))
                    score[b]+=sum(w for t,w in zip(self.neutral[a],self.weights)
                                  if int(t)&other==other)
            score*=u[choices]-l[choices]
        elif mode=='certificate':
            # Three hypothetical values, equal heuristic weights, not a prior.
            # Score by expected lower-bound merit after one revelation.
            C=len(choices)
            L=np.broadcast_to(l,(C,3,self.N)).copy()
            U=np.broadcast_to(u,(C,3,self.N)).copy()
            x=l[choices,None]+(u-l)[choices,None]*np.array([0.,.5,1.])
            L[np.arange(C)[:,None],np.arange(3),choices[:,None]]=x
            U[np.arange(C)[:,None],np.arange(3),choices[:,None]]=x
            score=self.merit(L,U).mean(1)
        else:
            raise ValueError(mode)
        tied=np.flatnonzero(np.isclose(score,score.max(),rtol=0,atol=1e-12))
        return int(choices[rng.choice(tied)])


def observe(q,l,u,s):
    """Simulation observation interface; never expose q to the policy."""
    if not l[s]<=q[s]<=u[s]:
        raise ValueError('Revealed score violates prior interval.')
    l=l.copy();u=u.copy();l[s]=u[s]=q[s]
    return l,u


def certificate_trace(q, observed, mode, rng, screen, tol=1e-9):
    """Return the first certified leader, budget, and support order."""
    l=np.zeros_like(q);u=np.ones_like(q)
    for s in observed:
        l,u=observe(q,l,u,s)
    order=[];merits=[]
    while True:
        margins=screen.bounds(l,u).min(-1)
        merits.append(float(margins.max()))
        leader=np.flatnonzero(margins>tol)
        assert len(leader)<=1
        if len(leader):
            return int(leader[0]),len(order),order,merits
        if not np.any(u-l>1e-12):
            return -1,len(order),order,merits
        s=screen.choose(l,u,mode,rng)
        assert s not in order and s not in observed
        l,u=observe(q,l,u,s)
        order.append(s)
