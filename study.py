"""Exploratory BB code-capacity experiment: causal within episode, unlabeled target calibration."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.special import logsumexp,softmax
from scipy.optimize import minimize
from pilot import Model,Expert,generate,PI0,TARGET
from bb_code_model import construct_code,BBNoise,packed
from bb_decoder import BP_OSD0

class Engine:
 def __init__(self,n,p=.055):
  self.c=construct_code(n);self.p=p
  self.rs=sorted(set([p*x for x in [.05,.2,.4,.6,.8,.98]]+[.035]));self.si=self.rs.index(.035)
  self.model=Model(self.c,p,self.rs);self.base=BP_OSD0(self.c,p,20)
  self.experts=[Expert(self.c,BBNoise(self.c,p,r),k,20) for r in self.rs for k in range(4)]
  self.source=np.zeros(28);self.source[4*self.si:4*self.si+4]=PI0
 def tag(self,e,b):
  rem,t=self.c.full.reduce(packed(e^b));assert rem==0;return t
 def pool(self,s):
  b=self.base.decode(s)[0];out=np.array([b]+[x.decode(s)[0] for x in self.experts]);assert np.all(out@self.c.hx.T%2==s)
  u=np.unique(out,axis=0);tags=np.array([self.tag(x,b) for x in u]);return b,out,u,tags,np.unique(tags)
 def mass(self,u,t,sec):
  lp=self.model.logprob(u);p=np.exp(lp-lp.max());return np.array([p[t==j].sum(0) for j in sec])
 def refine(self,u,t,sec,w,m,mode):
  # Same cap: two representatives from up to two competing logical classes.
  post=posterior(m,w)
  relevance=post[0] if mode=='simple' else (post-post.max(1,keepdims=True)).max(0)
  order=np.argsort(-relevance,kind='stable')[:2]
  lp=self.model.logprob(u);score=logsumexp(lp+np.log(np.maximum(w.mean(0),1e-300)),axis=1)
  ids=[]
  for j in order:
   jj=np.flatnonzero(t==sec[j]);ids.extend(jj[np.argsort(-score[jj])[:2]])
  orbit=(u[ids,None,:]^self.c.hz[None,:,:]).reshape(-1,self.c.n)
  aug=np.concatenate([u,orbit]);at=np.r_[t,np.repeat(t[ids],len(self.c.hz))]
  aug,ix=np.unique(aug,axis=0,return_index=True);return self.mass(aug,at[ix],sec)

def posterior(m,w):
 q=w@m.T;return q/np.maximum(q.sum(1,keepdims=True),1e-300)
def regret(q,wt=None,lam=1.):
 gap=q.max(1,keepdims=True)-q
 if wt is None:wt=np.ones(len(q))/len(q)
 return int(np.argmin((1-lam)*(gap*wt[:,None]).sum(0)+lam*gap.max(0)))
def cvar(q,wt,tail=.2):
 gap=q.max(1,keepdims=True)-q;vals=[]
 for g in gap.T:
  order=np.argsort(-g);v=g[order];ww=wt[order];take=np.minimum(ww,np.maximum(tail-np.r_[0,np.cumsum(ww)[:-1]],0));vals.append(v@take/tail)
 return int(np.argmin(vals))

def learn_erm(ex,seed,episodes):
 # Fit four source mixture weights on labeled source samples by conditional cross entropy.
 # Outside-pool errors have no selectable correct class and contribute a fixed penalty.
 e,s=generate(ex.c,ex.p,.035,PI0,.95,episodes,seed);xs=[];ys=[]
 for truth,sy in zip(e,s):
  b,_,u,t,sec=ex.pool(sy);m=ex.mass(u,t,sec);where=np.flatnonzero(sec==ex.tag(truth,b))
  if len(where):xs.append(m.sum(0));ys.append(m[where[0]])
 x=np.array(xs)[:,4*ex.si:4*ex.si+4];y=np.array(ys)[:,4*ex.si:4*ex.si+4]
 def obj(z):
  w=softmax(z);return np.mean(np.log(np.maximum(x@w,1e-300))-np.log(np.maximum(y@w,1e-300)))
 fit=minimize(obj,np.log(PI0),method='BFGS',options={'maxiter':100});w=np.zeros(28);w[4*ex.si:4*ex.si+4]=softmax(fit.x);return w,len(xs),len(e)

def run(arg):
 n,seed,episodes,cal,train,boot=arg;start=time.monotonic();ex=Engine(n);erm,found,total=learn_erm(ex,seed+912000,train)
 configs=[('down_rare',.005,TARGET),('mid_rare',.025,TARGET),('up_rare',.054,TARGET),('up_common',.054,PI0),('up_balanced',.054,np.ones(4)/4)]
 rows=[]
 for ci,(name,r,pi) in enumerate(configs):
  _,cs=generate(ex.c,ex.p,r,pi,.98,cal,seed*101+700+ci);w=ex.model.estimate(cs,boot,seed*101+900+ci)
  w=.98*w+.02/len(ex.source);e,s=generate(ex.c,ex.p,r,pi,.98,episodes,seed*101+3+ci*10000)
  errs={}
  for i,(truth,sy) in enumerate(zip(e,s)):
   if i%14==0:hist=w.copy();hyp=np.ones(len(w))/len(w)
   b,out,u,t,sec=ex.pool(sy);m=ex.mass(u,t,sec);p0=posterior(m,w);ph=posterior(m,hist)
   ev=m.sum(0);evh=hist@ev;hpost=hyp*evh;hpost/=hpost.sum()
   def select(q):return int(sec[np.argmax(q)])
   pred={'BP_OSD0':0,'rare_source':ex.tag(out[1+4*ex.si],b),'common_source':ex.tag(out[2+4*ex.si],b),
         'source_mechanism':select(m@ex.source),'ERM':select(m@erm),'plugin':select(p0[0]),'bootstrap':select(p0.mean(0)),
         'static_regret':int(sec[regret(p0)]),'history_MAP':select(ph[0]),'history_bootstrap':select(ph.mean(0)),
         'history_evidence_Bayes':select(hpost@ph),'history_regret':int(sec[regret(ph)]),
         'history_soft_regret':int(sec[regret(ph,hpost,.25)]),'history_CVaR':int(sec[cvar(ph,hpost)])}
   ms=ex.refine(u,t,sec,hist,m,'simple');ma=ex.refine(u,t,sec,hist,m,'ambiguity')
   ps=posterior(ms,hist);pa=posterior(ma,hist)
   hs=hyp*(hist@ms.sum(0));hs/=hs.sum();ha=hyp*(hist@ma.sum(0));ha/=ha.sum()
   pred.update(refine_simple_Bayes=select(hs@ps),refine_ambiguity_Bayes=select(ha@pa),
               refine_ambiguity_regret=int(sec[regret(pa)]),refine_ambiguity_soft=int(sec[regret(pa,ha,.25)]),
               refine_ambiguity_CVaR=int(sec[cvar(pa,ha)]))
   y=ex.tag(truth,b);pred['oracle']=y if y in sec else -1
   for k,v in pred.items():errs.setdefault(k,[]).append(int(v!=y))
   # Causal history: rate constant within episode, bank transition uses source persistence .95.
   filt=hist*ev;filt/=filt.sum(1,keepdims=True);F=filt.reshape(len(w),-1,4);W=w.reshape(len(w),-1,4)
   bank_prior=W/np.maximum(W.sum(2,keepdims=True),1e-300)
   hist=(.95*F+.05*F.sum(2,keepdims=True)*bank_prior).reshape(len(w),-1)
   hyp=softmax(.9*np.log(np.maximum(hyp,1e-300))+.5*np.log(np.maximum(evh,1e-300)))
  rows.append(dict(code=n,seed=seed,condition=name,n=len(e),calibration=cal,train=total,train_in_pool=found,erm=erm.tolist(),counts={k:int(sum(v)) for k,v in errs.items()},episode_errors={k:np.array(v).reshape(-1,14).sum(1).tolist() for k,v in errs.items()}))
 print(n,seed,round(time.monotonic()-start,2),[(z['condition'],z['counts']['bootstrap'],z['counts']['history_evidence_Bayes'],z['counts']['refine_ambiguity_Bayes']) for z in rows],flush=True);return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--sizes',type=int,nargs='+',default=[72,144]);ap.add_argument('--seeds',type=int,nargs='+',default=[211,223,239,251,269]);ap.add_argument('--episodes',type=int,default=12);ap.add_argument('--cal',type=int,default=12);ap.add_argument('--train',type=int,default=20);ap.add_argument('--boot',type=int,default=16);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--out',default='results.json');a=ap.parse_args()
 args=[(n,s,a.episodes,a.cal,a.train,a.boot) for n in a.sizes for s in a.seeds];rows=[]
 with ProcessPoolExecutor(max_workers=a.workers) as ex:
  for f in as_completed([ex.submit(run,arg) for arg in args]):
   rows.extend(f.result());Path(a.out).write_text(json.dumps({'config':vars(a),'results':rows},indent=2))
if __name__=='__main__':main()
