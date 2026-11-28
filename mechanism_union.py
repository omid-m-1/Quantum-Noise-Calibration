"""Parity-linear inference on a source-defined union of physical pair mechanisms.
For compensated independent singleton/pair events, x_e=-log(1-2r_e), and
log E[(-1)^S_A] = |A| log(1-2p)+2 sum_{e subset A} x_e.
Constraints: sum incident x_e <= -log(1-2p). Supports may overlap.
Exact physical-pattern likelihood uses sum-product on a spanning forest, summing
explicitly over non-tree edge variables. This is exponential in cycle rank.
"""
import numpy as np
from scipy.optimize import minimize,LinearConstraint,Bounds
from numba import njit
from pilot import Expanded
from bb_decoder import BP_OSD0
from scipy.special import logsumexp
@njit(cache=True)
def prob_one(e,r,t,tree_edges,children,child_edges,order,roots,extra,edges):
 total=0.
 for mask in range(1<<len(extra)):
  ee=e.copy();pr=1.
  for j in range(len(extra)):
   k=extra[j];b=(mask>>j)&1;pr*=r[k] if b else 1-r[k]
   if b:ee[edges[k,0]]^=1;ee[edges[k,1]]^=1
  msg=np.empty((len(e),2));
  for v in order:
   x=1.;y=0.
   for k in range(children.shape[1]):
    c=children[v,k]
    if c<0:break
    j=child_edges[v,k];a=(1-r[j])*msg[c,0];b=r[j]*msg[c,1];x,y=x*a+y*b,x*b+y*a
   a=t[v] if ee[v] else 1-t[v];b=1-a
   msg[v,0]=x*a+y*b;msg[v,1]=x*b+y*a
  for v in roots:pr*=msg[v,0]
  total+=pr
 return total
@njit(cache=True)
def probs(V,r,t,tree_edges,children,child_edges,order,roots,extra,edges):
 out=np.empty(len(V))
 for i in range(len(V)):out[i]=prob_one(V[i],r,t,tree_edges,children,child_edges,order,roots,extra,edges)
 return out
class Union:
 def __init__(self,ex):
  self.ex=ex;self.c=ex.c;self.p=ex.p;self.cap=-np.log(1-2*self.p);self.edges=np.array(sorted(set(sum([list(b) for b in ex.model.banks],[]))));self.M=len(self.edges)
  self.B=np.zeros((self.c.n,self.M));self.B[self.edges[:,0],np.arange(self.M)]=1;self.B[self.edges[:,1],np.arange(self.M)]=1
  a,b=ex.model.a,ex.model.b;supports=np.vstack([self.c.hx,self.c.hx[a]^self.c.hx[b]]);A=2*(supports[:,self.edges[:,0]]&supports[:,self.edges[:,1]]).astype(float);self.keep=np.any(A,axis=1);self.A=A[self.keep];self.log0=supports[self.keep].sum(1)*np.log(1-2*self.p)
  mu=np.exp(self.log0);self.w=mu**2/np.maximum(1-mu**2,.01);self.H=self.A.T@(self.w[:,None]*self.A);self.lam=.015*np.mean(np.diag(self.H));self.H=self.H+self.lam*np.eye(self.M)
  self.ext=Expanded(self.c,[tuple(e) for e in self.edges]);self.dec=BP_OSD0(self.ext,self.p,20)
  # deterministic spanning forest, root-to-leaf order and extra edges
  adj=[[] for _ in range(self.c.n)]
  for j,(u,v) in enumerate(self.edges):adj[u].append((v,j));adj[v].append((u,j))
  seen=set();tree=set();roots=[];order=[];children=[[] for _ in adj];cedges=[[] for _ in adj]
  for v in range(self.c.n):
   if v in seen:continue
   roots.append(v);seen.add(v);stack=[v]
   while stack:
    i=stack.pop();order.append(i)
    for j,k in adj[i]:
     if j in seen:continue
     seen.add(j);tree.add(k);children[i].append(j);cedges[i].append(k);stack.append(j)
  D=max(map(len,children));ch=np.full((self.c.n,D),-1,int);ce=ch.copy()
  for i,ids in enumerate(children):ch[i,:len(ids)]=ids;ce[i,:len(ids)]=cedges[i]
  self.args=(np.array(sorted(tree)),ch,ce,np.array(order[::-1]),np.array(roots),np.array(sorted(set(range(self.M))-tree),int),self.edges)
  assert len(self.args[-2])<=10
 def rates(self,x):
  r=-np.expm1(-x)/2;t=-np.expm1(-self.cap+self.B@x)/2
  return np.clip(r,1e-12,.499),np.clip(t,1e-12,.499)
 def project(self,x):
  x=np.maximum(x,0)
  for i in range(self.c.n):
   ids=self.B[i]>0;ss=x[ids].sum()
   if ss>self.cap*.999:x[ids]*=self.cap*.999/ss
  return x
 def fit(self,mean,simple=False):
  b=np.log(np.clip(mean[self.keep],.025,.9999))-self.log0;g=self.A.T@(self.w*b)
  x=self.project(g/np.maximum(np.diag(self.H),1e-12))
  if simple:return x
  # Quadratic convex objective and linear marginal feasibility. Tiny ridge prior.
  def fun(v):return .5*v@self.H@v-g@v,self.H@v-g
  fit=minimize(fun,x,jac=True,method='SLSQP',bounds=Bounds(0,self.cap*.999),constraints=[LinearConstraint(self.B,0,self.cap*.999)],options={'maxiter':100,'ftol':1e-9})
  if not fit.success and np.max(self.B@fit.x)>self.cap+1e-6:raise RuntimeError(fit.message)
  return self.project(fit.x)
 def sample(self,x,N,rng):
  r,t=self.rates(x);e=(rng.random((N,self.c.n))<t).astype(np.uint8);z=(rng.random((N,self.M))<r).astype(np.uint8)
  for j,(u,v) in enumerate(self.edges):e[:,u]^=z[:,j];e[:,v]^=z[:,j]
  return e
 def decode(self,s,x):
  r,t=self.rates(x);pr=np.r_[t,r];z,_,_=self.dec.decode(s,np.log((1-pr)/pr));e=self.ext.physical(z);assert np.array_equal(self.c.syndrome(e),s);return e
 def logprob(self,V,x):
  r,t=self.rates(x);return np.log(np.maximum(probs(V,r,t,*self.args),1e-300))
 def true_bank(self,seed,scenario):
  rng=np.random.default_rng(seed);x=np.zeros(self.M)
  if scenario=='unseen_disjoint':
   count=len(self.ex.model.banks[0]);used=set()
   for j in rng.permutation(self.M):
    u,v=self.edges[j]
    if u in used or v in used:continue
    x[j]=-np.log(1-2*.054);used.update((u,v))
    if (x>0).sum()==count:break
   assert (x>0).sum()==count
  else:
   # Random overlapping support, with physically feasible marginals.
   x[rng.permutation(self.M)[:int(1.6*len(self.ex.model.banks[0]))]]=self.cap*.72;x=self.project(x)
  return x
