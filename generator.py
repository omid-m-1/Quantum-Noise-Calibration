"""Generator-trained, mechanism-constrained rate inference with a logical contrast objective.
All labels in training originate from independently generated synthetic source compositions.
Test inputs consist only of syndrome calibration and query syndromes.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.special import logsumexp
from study import Engine,learn_erm,posterior
from mechanism_union import Union
from union_controls import nnls_fit,raw_fit
import torch
from torch import nn
torch.set_num_threads(1)
class Features:
 def __init__(self,U):
  self.U=U;D=U.A.T*U.w[None,:];self.inv=np.linalg.solve(U.H,D);self.diag=D/np.diag(U.H)[:,None];g=U.B.T@U.B;np.fill_diagonal(g,0);self.g=g/np.maximum(g.sum(1,keepdims=True),1)
 def make(self,mean,N):
  U=self.U;b=np.log(np.clip(mean[U.keep],.025,.9999))-U.log0;d=self.diag@b/U.cap;r=self.inv@b/U.cap;res=self.diag@(b-U.A@(r*U.cap))/U.cap
  return np.stack([d,r,self.g@d,self.g@r,res,np.full(U.M,np.log(N/140)),np.log(np.diag(U.H))/5,U.B.T@(U.B.sum(1)-1)/6],-1).astype('float32')
def generate(U,rng):
 x=np.zeros(U.M);used=set();matching=rng.random()<.5;count=int(rng.integers(max(2,int(.1*U.c.n)),int(.3*U.c.n)+1))
 for j in rng.permutation(U.M):
  a,b=U.edges[j]
  if matching and (a in used or b in used):continue
  x[j]=U.cap*rng.uniform(.3,.99);used.update((a,b))
  if np.count_nonzero(x)>=count:break
 return U.project(x)
class Net(nn.Module):
 def __init__(self,U,use_moments):
  super().__init__();self.use_moments=use_moments;self.register_buffer('B',torch.tensor(U.B,dtype=torch.float32));self.register_buffer('ends',torch.tensor(U.edges.T,dtype=torch.long));g=U.B.T@U.B;np.fill_diagonal(g,0);self.register_buffer('G',torch.tensor(g/np.maximum(g.sum(1,keepdims=True),1),dtype=torch.float32));self.f=nn.Sequential(nn.Linear(8 if use_moments else 2,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU());self.h=nn.Sequential(nn.Linear(64 if use_moments else 32,32),nn.SiLU(),nn.Linear(32,1))
 def forward(self,x):
  h=self.f(x if self.use_moments else x[...,[0,5]]);h=torch.cat([h,self.G@h],-1) if self.use_moments else h;v=torch.sigmoid(self.h(h).squeeze(-1));a=(v@self.B.T)/.999;scale=torch.maximum(torch.ones_like(v),torch.maximum(a[...,self.ends[0]],a[...,self.ends[1]]));return v/scale

def latent(U,s,x):
 r,t=U.rates(x);p=np.r_[t,r];return U.dec.decode(s,np.log((1-p)/p))[0]
def prepare(U,F,N,seed):
 rng=np.random.default_rng(seed);X=[];Y=[];Z=[];T=[];Mask=[]
 for i in range(N):
  x=generate(U,rng);n=int(rng.choice([42,70,140,350]));sy=U.sample(x,n,rng)@U.c.hx.T%2;f=F.make(U.ex.model.moments(sy).mean(0),n);X.append(f);Y.append(x/U.cap);guess=U.project(np.maximum(f[:,1],0)*U.cap);avg=U.project(np.full(U.M,.25*U.cap));r,t=U.rates(x);zz=(rng.random((5,U.c.n+U.M))<np.r_[t,r]).astype(np.uint8);zs=[];ts=[];ms=[]
  for z in zz:
   s=U.ext.syndrome(z);truth=U.ext.physical(z);arr=np.unique([latent(U,s,q) for q in (guess,avg,x,U.project(guess*2),np.zeros(U.M))],axis=0);hit=np.array([not U.c.logical_failure(U.ext.physical(v)^truth) for v in arr]);pad=np.zeros((5,len(z)),np.float32);pad[:len(arr)]=arr;pos=np.zeros(5,bool);pos[:len(arr)]=hit;mask=np.zeros(5,bool);mask[:len(arr)]=1;zs.append(pad);ts.append(pos);ms.append(mask)
  Z.append(zs);T.append(ts);Mask.append(ms)
 return [torch.tensor(np.array(a),dtype=d) for a,d in zip([X,Y,Z,T,Mask],[torch.float32,torch.float32,torch.float32,torch.bool,torch.bool])]
def fit(U,data,use_moments,lam,seed,epochs,initial=None):
 torch.manual_seed(seed);net=Net(U,use_moments);X,Y,Z,T,M=data;cut=int(.85*len(X));tr=torch.arange(cut);va=torch.arange(cut,len(X));opt=torch.optim.AdamW(net.parameters(),lr=.002 if initial is None else .0006,weight_decay=1e-4)
 if initial is not None:net.load_state_dict(initial)
 def loss(i):
  v=net(X[i]);mse=((v-Y[i])**2).mean();x=v*U.cap;r=-torch.expm1(-x)/2;t=-torch.expm1(-U.cap+x@net.B.T)/2;pr=torch.cat([t,r],-1).clamp(1e-5,.499);sc=(Z[i]*torch.logit(pr)[:,None,None,:]).sum(-1).masked_fill(~M[i],-1e9);ok=T[i].any(-1);ll=(torch.logsumexp(sc,-1)-torch.logsumexp(sc.masked_fill(~T[i],-1e9),-1))[ok].mean() if ok.any() else mse*0;return mse+lam*ll,mse,ll
 best=float('inf');state=None;log=None
 for ep in range(epochs):
  net.train()
  for ix in tr[torch.randperm(len(tr))].split(64):
   opt.zero_grad();l,_,_=loss(ix);l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
  net.eval()
  with torch.no_grad():
   vals=[float(v) for v in loss(va)]
   if vals[0]<best:best=vals[0];state={k:v.detach().clone() for k,v in net.state_dict().items()};log=vals
 return state,log

def train(n,N):
 start=time.monotonic();U=Union(Engine(n));F=Features(U);data=prepare(U,F,N,17001+n);print('prepared',n,round(time.monotonic()-start,1),flush=True);nets={};logs={}
 for name,use_moments in [('simple_learned',False),('moment_rate',True)]:nets[name],logs[name]=fit(U,data,use_moments,0,7103,45)
 for lam in [.025,.1]:
  name=f'logical_{lam}';nets[name],logs[name]=fit(U,data,True,lam,7103,25,nets['moment_rate'])
 torch.save({'nets':nets,'logs':logs,'N':N},f'model_{n}.pt');print('trained',n,logs,round(time.monotonic()-start,1),flush=True)
def target(U,seed,kind):
 if kind!='heterogeneous':return U.true_bank(seed,kind)
 rng=np.random.default_rng(seed);x=np.zeros(U.M);used=set()
 for j in rng.permutation(U.M):
  a,b=U.edges[j]
  if a in used or b in used:continue
  x[j]=U.cap*rng.uniform(.65,.99);used.update((a,b))
  if np.count_nonzero(x)>=int(.17*U.c.n):break
 return U.project(x)
def run(arg):
 n,seed,cal,ep=arg;start=time.monotonic();ex=Engine(n);U=Union(ex);F=Features(U);nets={}
 for name,sd in torch.load(f'model_{n}.pt',weights_only=True)['nets'].items():
  net=Net(U,name!='simple_learned');net.load_state_dict(sd);net.eval();nets[name]=net
 erm,_,_=learn_erm(ex,seed+910000,15);rows=[]
 for ci,kind in enumerate(['unseen_disjoint','unseen_overlap','heterogeneous']):
  x=target(U,seed*19+830000+ci,kind);rng=np.random.default_rng(seed*29+81000+ci);cs=U.sample(x,cal,rng)@ex.c.hx.T%2;m=ex.model.moments(cs);mean=m.mean(0);center=U.fit(mean);nnls=nnls_fit(U,mean);raw=raw_fit(U,mean,center);simple=U.fit(mean,True);xs=[U.fit(m[rng.integers(len(m),size=len(m))].mean(0)) for _ in range(3)];wb=np.array([ex.model.fit(mean)]+[ex.model.fit(m[rng.integers(len(m),size=len(m))].mean(0)) for _ in range(3)])
  with torch.no_grad():learned={k:U.project(v(torch.tensor(F.make(mean,cal))[None])[0].numpy()*U.cap) for k,v in nets.items()}
  models={'individual':simple,'NNLS':nnls,'raw_moment':raw,'joint':center,**{f'boot{i}':q for i,q in enumerate(xs)},**learned};E=U.sample(x,ep*14,rng);S=E@ex.c.hx.T%2;errs={}
  for truth,s in zip(E,S):
   b,out,u,t,sec=ex.pool(s);y=ex.tag(truth,b);V=np.unique(np.concatenate([u,np.array([U.decode(s,v) for v in models.values()])]),axis=0);assert np.all(V@ex.c.hx.T%2==s);tt=np.array([ex.tag(v,b) for v in V]);ss=np.unique(tt);bm=ex.mass(V,tt,ss)
   def sel(v):return int(ss[np.argmax(v)])
   pred={'BP_OSD0':0,'ERM':sel(bm@erm),'regular_mechanism':sel(bm@ex.source),'bank_bootstrap':sel(posterior(bm,wb).mean(0))};lp={k:U.logprob(V,v) for k,v in models.items()};lm={k:np.array([logsumexp(v[tt==j]) for j in ss]) for k,v in lp.items()}
   for k,v in lm.items():
    if not k.startswith('boot'):pred[k]=sel(v)
   pred['joint_bootstrap']=sel(logsumexp(np.stack([lm['joint']]+[lm[f'boot{i}'] for i in range(3)]),axis=0));tlp=U.logprob(V,x);pred['true_model_DIAGNOSTIC']=sel(np.array([logsumexp(tlp[tt==j]) for j in ss]));pred['candidate_oracle_DIAGNOSTIC']=y if y in ss else -1
   for k,v in pred.items():errs.setdefault(k,[]).append(int(v!=y))
  rows.append(dict(code=n,seed=seed,cal=cal,condition=kind,n=len(E),counts={k:sum(v) for k,v in errs.items()},rate_rmse={k:float(np.sqrt(np.mean((U.rates(v)[0]-U.rates(x)[0])**2))) for k,v in models.items()},episode_errors={k:np.array(v).reshape(-1,14).sum(1).tolist() for k,v in errs.items()}))
 print('tested',n,seed,cal,round(time.monotonic()-start,1),flush=True);return rows

def main():
 a=argparse.ArgumentParser();a.add_argument('action',choices=['train','test']);a.add_argument('--sizes',type=int,nargs='+',default=[72,144]);a.add_argument('--train',type=int,default=600);a.add_argument('--seeds',type=int,nargs='+',default=[2027,2029,2039,2053,2063]);a.add_argument('--cal',type=int,nargs='+',default=[70,350]);a.add_argument('--episodes',type=int,default=12);a.add_argument('--workers',type=int,default=4);a.add_argument('--out',default='results.json');a=a.parse_args()
 if a.action=='train':
  with ProcessPoolExecutor(max_workers=min(a.workers,len(a.sizes))) as pool:
   for f in as_completed([pool.submit(train,n,a.train) for n in a.sizes]):f.result()
 else:
  rows=[]
  with ProcessPoolExecutor(max_workers=a.workers) as pool:
   for f in as_completed([pool.submit(run,(n,s,c,a.episodes)) for n in a.sizes for c in a.cal for s in a.seeds]):rows.extend(f.result());Path(a.out).write_text(json.dumps({'config':vars(a),'results':rows},indent=2))
if __name__=='__main__':main()
