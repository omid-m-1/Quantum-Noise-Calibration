"""BB inference-time robustness pilot: actual simulated Z errors, no test labels in decisions."""
import argparse, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import nnls
from scipy.special import logsumexp
from bb_code_model import construct_code, BBNoise, packed
from bb_decoder import BP_OSD0
PI0=np.array([.03,.84,.09,.04]); TARGET=np.array([.87,.06,.04,.03])

class Expanded:
 def __init__(self,c,pairs):
  self.base=c; self.pairs=pairs; self.n=c.n+len(pairs); self.m=c.m
  self.hx=np.column_stack([c.hx]+[c.hx[:,u]^c.hx[:,v] for u,v in pairs])
  self.check_vars=[np.flatnonzero(a) for a in self.hx]
 def syndrome(self,x): return self.hx@x%2
 def physical(self,x):
  e=x[:self.base.n].copy()
  for j,(u,v) in enumerate(self.pairs): e[u]^=x[self.base.n+j];e[v]^=x[self.base.n+j]
  return e
class Expert:
 def __init__(self,c,noise,k,iters):
  self.ext=Expanded(c,noise.banks[k]);self.dec=BP_OSD0(self.ext,noise.p,iters)
  pr=np.r_[noise.singles[k],np.full(len(noise.banks[k]),noise.r)]
  self.llr=np.log((1-pr)/pr)
 def decode(self,s):
  z,_,_=self.dec.decode(s,self.llr); return self.ext.physical(z),float(z@self.llr)

def generate(c,p,r,pi,alpha,episodes,seed):
 rng=np.random.default_rng(seed);g=np.empty((episodes,14),np.int8);g[:,0]=rng.choice(4,episodes,p=pi)
 tr=alpha*np.eye(4)+(1-alpha)*pi[None,:]
 for j in range(1,14):g[:,j]=(rng.random(episodes)[:,None]>tr[g[:,j-1]].cumsum(1)).sum(1)
 e=BBNoise(c,p,r).sample(g.ravel(),rng);s=e@c.hx.T%2
 return e,s

class Model:
 def __init__(self,c,p,rs):
  self.c=c;self.p=p;self.rs=np.array(rs);self.banks=BBNoise(c,p,rs[0]).banks
  # First-order and full pair parity response statistics: include nonadjacent pairs.
  self.a,self.b=np.triu_indices(c.m,1)
  supports=np.vstack([c.hx,c.hx[self.a]^c.hx[self.b]])
  columns=[];self.adjust=[]
  for r in rs:
   noise=BBNoise(c,p,r)
   for k,bank in enumerate(self.banks):
    z=np.prod(np.where(supports,1-2*noise.singles[k],1.),axis=1)
    for u,v in bank:z*=np.where(supports[:,u]^supports[:,v],1-2*r,1.)
    columns.append(z)
   t=(p-r)/(1-2*r);j=(1-r)*t*t+r*(1-t)**2
   self.adjust.append(np.log(np.array([1-2*p+j,p-j,j])/np.array([(1-p)**2,p*(1-p),p*p])))
  self.U=np.array(columns).T;self.adjust=np.array(self.adjust)
  # Fit all allowed rate/bank combinations. Nonnegative least squares with strong normalization constraint.
  self.A=np.vstack([self.U,np.ones((1,len(columns)))*100])
 def moments(self,s):
  v=1-2*s.astype(float);return np.concatenate([v,v[:,self.a]*v[:,self.b]],axis=1)
 def fit(self,mean):
  x=nnls(self.A,np.r_[mean,100.],maxiter=500)[0];return x/x.sum()
 def estimate(self,s,bootstrap,seed):
  ep=self.moments(s).reshape(-1,14,self.U.shape[0]).mean(1);rng=np.random.default_rng(seed)
  center=self.fit(ep.mean(0));w=[center]
  for i in range(bootstrap):w.append(self.fit(ep[rng.integers(len(ep),size=len(ep))].mean(0)))
  return np.array(w)
 def logprob(self,e):
  # Exact probability for a physical error under each disjoint-pair channel.
  n=len(e);lp=e.sum(1)*np.log(self.p/(1-self.p))+self.c.n*np.log(1-self.p)
  counts=[]
  for pairs in self.banks:
   uv=np.asarray(pairs);v=e[:,uv[:,0]]+e[:,uv[:,1]]
   counts.append(np.stack([(v==i).sum(1) for i in range(3)],axis=1))
  return (lp[:,None,None]+np.einsum('nki,ri->nrk',np.stack(counts,axis=1),self.adjust)).reshape(n,-1)

def choose(s, c, base, experts, model, weights, source_idx, augment):
 b,_,_=base.decode(s);out=[b];ener=[]
 for ex in experts:
  e,z=ex.decode(s);out.append(e);ener.append(z)
 out=np.array(out,np.uint8);assert np.all(out@c.hx.T%2==s)
 # Deduplicate physical errors, keep a mapping from representatives to logical sectors.
 unique=np.unique(out,axis=0)
 def tag(e):
  rem,t=c.full.reduce(packed(e^b));assert rem==0;return t
 tags=np.array([tag(e) for e in unique]);sectors,ix=np.unique(tags,return_index=True)
 if augment:
  unique=np.unique(np.concatenate([unique,(unique[:,None,:]^c.hz[None,:,:]).reshape(-1,c.n)]),axis=0)
  tags=np.array([tag(e) for e in unique])
 lp=model.logprob(unique);p=np.exp(lp-lp.max());mass=np.array([p[tags==j].sum(0) for j in sectors]);
 post=mass@weights.T;post/=post.sum(0,keepdims=True)
 center=post[:,0];regret=(post.max(0)-post).max(1)
 # Equal candidate pool for Bayesian plug-in and minimax-regret rules.
 selected=[sectors[center.argmax()],sectors[regret.argmin()],sectors[post.mean(1).argmax()]]
 # Fixed source rate, prior and rare-bank; the original heuristic's sign is also tested.
 sourceweights=np.zeros(len(model.rs)*4);sourceweights[source_idx*4:source_idx*4+4]=PI0
 sourcepost=mass@sourceweights
 uniformpost=mass.mean(1)
 old=source_idx*4
 sourceonly=np.unique(np.concatenate([out[:1],out[1+old:5+old]]),axis=0)
 if augment:sourceonly=np.unique(np.concatenate([sourceonly,(sourceonly[:,None,:]^c.hz[None,:,:]).reshape(-1,c.n)]),axis=0)
 stags=np.array([tag(e) for e in sourceonly]);sp=model.logprob(sourceonly);sp=np.exp(sp-sp.max())@sourceweights
 srcsectors=np.unique(stags);srcmass=np.array([sp[stags==j].sum() for j in srcsectors])
 named={'BP_OSD0':tag(b),'rare_source':tag(out[1+old]),'common_source':tag(out[2+old]),
        'original_energy_argmax':tag(out[1+old+np.argmax(np.array(ener[old:old+4])+np.log(PI0))]),
        'source_prior_physical':sectors[sourcepost.argmax()],
        'source_only_pool':srcsectors[srcmass.argmax()], 'uniform_pool':sectors[uniformpost.argmax()],
        'adaptive_plugin':selected[0],'robust_regret':selected[1],'bootstrap_bayes':selected[2]}
 return named,sectors,tag

def run_seed(arg):
 n,seed,episodes,cal,boot,augment=arg;t0=time.monotonic();c=construct_code(n);p=.055;rs=sorted(set([p*x for x in [.05,.2,.4,.6,.8,.98]]+[.035]));source_idx=rs.index(.035)
 model=Model(c,p,rs);base=BP_OSD0(c,p,20);experts=[Expert(c,BBNoise(c,p,r),k,20) for r in rs for k in range(4)]
 configs=[('down_rare',.005,TARGET),('up_rare',.054,TARGET),('mid_rare',.025,TARGET),('up_common',.054,PI0),('up_balanced',.054,np.ones(4)/4)]
 results=[]
 for ci,(name,r,pi) in enumerate(configs):
  # Separate unlabeled adaptation episodes, no sharing with evaluation samples.
  _,cs=generate(c,p,r,pi,.98,cal,seed*101+700+ci);w=model.estimate(cs,boot,seed*101+900+ci)
  e,s=generate(c,p,r,pi,.98,episodes,seed*101+3+ci*10000)
  counts={};failures={};disagree=0
  for truth,sy in zip(e,s):
   pred,sectors,tag=choose(sy,c,base,experts,model,w,source_idx,augment);y=tag(truth)
   pred['candidate_oracle']=y if y in sectors else -1
   for k,v in pred.items():failures.setdefault(k,[]).append(int(v!=y))
   disagree+=pred['adaptive_plugin']!=pred['robust_regret']
  counts={k:int(sum(v)) for k,v in failures.items()}
  results.append(dict(seed=seed,code=n,condition=name,r=r,pi=pi.tolist(),n=len(e),calibration_n=len(cs),estimated_r=float(w[0].reshape(-1,4).sum(1)@model.rs),estimated_pi=w[0].reshape(-1,4).sum(0).tolist(),counts=counts,plugin_regret_disagreement=int(disagree),episode_errors={k:np.array(v).reshape(-1,14).sum(1).tolist() for k,v in failures.items()}))
 print('seed',seed,'seconds',round(time.monotonic()-t0,1),[(z['condition'],z['counts']['rare_source'],z['counts']['adaptive_plugin'],z['counts']['robust_regret'],z['counts']['candidate_oracle']) for z in results],flush=True)
 return results

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--size',type=int,default=72);ap.add_argument('--seeds',nargs='+',type=int,default=[31,47,59,83,107]);ap.add_argument('--episodes',type=int,default=60);ap.add_argument('--calibration',type=int,default=40);ap.add_argument('--bootstrap',type=int,default=24);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--augment',action='store_true');ap.add_argument('--out',default='results.json');a=ap.parse_args()
 args=[(a.size,s,a.episodes,a.calibration,a.bootstrap,a.augment) for s in a.seeds]
 with ProcessPoolExecutor(max_workers=a.workers) as ex:results=sum(ex.map(run_seed,args),[])
 Path(a.out).write_text(json.dumps(dict(config=vars(a),results=results),indent=2))
 for cond in dict.fromkeys(z['condition'] for z in results):
  rr=[z for z in results if z['condition']==cond];print(cond,{k:round(100*sum(z['counts'][k] for z in rr)/sum(z['n'] for z in rr),3) for k in rr[0]['counts']})
if __name__=='__main__':main()
