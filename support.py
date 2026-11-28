"""Generator-trained hurdle posterior over correlated mechanisms.
Predict support and conditional strength, then integrate physical likelihoods
under sampled feasible compositions. Includes point, naive jitter and
logical-loss ablations. No test logical labels used in calibration.
"""
from patch import *
from scipy.special import expit
class Hurdle(nn.Module):
 def __init__(self,U):
  super().__init__();self.register_buffer('B',torch.tensor(U.B,dtype=torch.float32));self.register_buffer('ends',torch.tensor(U.edges.T,dtype=torch.long));g=U.B.T@U.B;np.fill_diagonal(g,0);self.register_buffer('G',torch.tensor(g/np.maximum(g.sum(1,keepdims=True),1),dtype=torch.float32));self.f=nn.Sequential(nn.Linear(12,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU());self.h=nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,2))
 def project(self,v):
  a=(v@self.B.T)/.999;return v/torch.maximum(torch.ones_like(v),torch.maximum(a[...,self.ends[0]],a[...,self.ends[1]]))
 def forward(self,x):
  h=self.f(x);h=torch.cat([h,self.G@h],-1);p,a=torch.sigmoid(self.h(h)).unbind(-1);return p,a,self.project(p*a)

def train_support(n,N):
 start=time.monotonic();U=Union(Engine(n));P=Patches(U);rng=np.random.default_rng(45101+n);X=[];Y=[];Z=[];T=[];Mask=[]
 for i in range(N):
  x=generate(U,rng);k=int(rng.choice([42,70,140,350]));sy=U.sample(x,k,rng)@U.c.hx.T%2;f=P.feature(U.ex.model.moments(sy).mean(0),k,P.hist(sy));X.append(f);Y.append(x/U.cap);guess=U.project(np.maximum(f[:,1],0)*U.cap);avg=U.project(np.full(U.M,.25*U.cap));r,t=U.rates(x);zz=(rng.random((4,U.c.n+U.M))<np.r_[t,r]).astype(np.uint8);zs=[];ts=[];ms=[]
  for z in zz:
   s=U.ext.syndrome(z);truth=U.ext.physical(z);arr=np.unique([latent(U,s,q) for q in (guess,avg,x,U.project(guess*2),np.zeros(U.M))],axis=0);hit=np.array([not U.c.logical_failure(U.ext.physical(v)^truth) for v in arr]);pad=np.zeros((5,len(z)),np.float32);pad[:len(arr)]=arr;pos=np.zeros(5,bool);pos[:len(arr)]=hit;mask=np.zeros(5,bool);mask[:len(arr)]=1;zs.append(pad);ts.append(pos);ms.append(mask)
  Z.append(zs);T.append(ts);Mask.append(ms)
 X,Y,Z,T,M=[torch.tensor(np.array(a),dtype=d) for a,d in zip([X,Y,Z,T,Mask],[torch.float32,torch.float32,torch.float32,torch.bool,torch.bool])];tr=torch.arange(int(.85*N));va=torch.arange(int(.85*N),N);torch.manual_seed(7103);net=Hurdle(U);states={};logs={}
 for lam in [0.,.1]:
  opt=torch.optim.AdamW(net.parameters(),lr=.002 if not lam else .0005);best=float('inf');state=None
  def loss(i):
   p,a,v=net(X[i]);hit=Y[i]>1e-8;gate=nn.functional.binary_cross_entropy(p,hit.float());amp=((a-Y[i])[hit]**2).mean();mse=((v-Y[i])**2).mean();x=v*U.cap;r=-torch.expm1(-x)/2;t=-torch.expm1(-U.cap+x@net.B.T)/2;pr=torch.cat([t,r],-1).clamp(1e-5,.499);sc=(Z[i]*torch.logit(pr)[:,None,None,:]).sum(-1).masked_fill(~M[i],-1e9);ok=T[i].any(-1);ll=(torch.logsumexp(sc,-1)-torch.logsumexp(sc.masked_fill(~T[i],-1e9),-1))[ok].mean();return .2*gate+amp+mse+lam*ll,gate,amp,mse,ll
  for ep in range(50 if not lam else 25):
   net.train()
   for ix in tr[torch.randperm(len(tr))].split(64):
    opt.zero_grad();l,*_=loss(ix);l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
   net.eval()
   with torch.no_grad():vals=[float(v) for v in loss(va)]
   if vals[0]<best:best=vals[0];state={k:v.detach().clone() for k,v in net.state_dict().items()};log=vals
  net.load_state_dict(state);name='hurdle_logical' if lam else 'hurdle';states[name]=state;logs[name]=log
 torch.save({'nets':states,'logs':logs,'N':N},f'support_{n}.pt');print('support trained',n,round(time.monotonic()-start,1),logs,flush=True)

def run_support(arg):
 n,seed,cal,ep=arg;st=time.monotonic();ex=Engine(n);U=Union(ex);P=Patches(U);nets={}
 for file,typ in [(f'model_{n}.pt',Net),(f'patch_{n}.pt',PatchNet),(f'support_{n}.pt',Hurdle)]:
  for name,sd in torch.load(file,weights_only=True)['nets'].items():
   net=typ(U) if typ==Hurdle else typ(U,name!='simple_learned');net.load_state_dict(sd);net.eval();nets[name]=net
 erm,_,_=learn_erm(ex,seed+910000,15);rows=[]
 for ci,kind in enumerate(['unseen_disjoint','unseen_overlap','heterogeneous']):
  x=target(U,seed*19+930000+ci,kind);rng=np.random.default_rng(seed*29+91000+ci);cs=U.sample(x,cal,rng)@ex.c.hx.T%2;m=ex.model.moments(cs);mean=m.mean(0);h=P.hist(cs);center=U.fit(mean);nnls=nnls_fit(U,mean);raw=raw_fit(U,mean,center);wb=np.array([ex.model.fit(mean)]+[ex.model.fit(m[rng.integers(len(m),size=len(m))].mean(0)) for _ in range(3)]);f=P.feature(mean,cal,h);learned={};groups={};rng2=np.random.default_rng(seed*13+ci+831000)
  with torch.no_grad():
   for k,v in nets.items():
    if k.startswith('hurdle'):
     p,a,z=[a0[0].numpy() for a0 in v(torch.tensor(f)[None])];learned[k]=U.project(z*U.cap);g=[]
     for j in range(8):
      # Independent Bernoulli support posterior with conditional rate dispersion;
      # projection handles overlapping edges and fixed marginal feasibility.
      val=(rng2.random(U.M)<p)*np.clip(a+rng2.normal(0,.12,U.M),0,.999);g.append(U.project(val*U.cap))
     groups[k+'_predictive']=g
     if k=='hurdle':groups['naive_jitter']=[U.project((z+rng2.normal(0,np.sqrt(p*(1-p))*a,U.M))*U.cap) for j in range(8)]
    else:learned[k]=U.project(v(torch.tensor(f if k.startswith('score_') else f[:,:8])[None])[0].numpy()*U.cap)
  groups['simple_bootstrap']=[U.fit(m[rng2.integers(len(m),size=len(m))].mean(0)) for _ in range(8)]
  models={'NNLS':nnls,'raw_moment':raw,'joint':center,'composite_likelihood':P.fit(h,center),**learned};allmods=dict(models)
  for k,g in groups.items():allmods.update({k+'_'+str(i):v for i,v in enumerate(g)})
  E=U.sample(x,ep*14,rng);S=E@ex.c.hx.T%2;errs={}
  for truth,s in zip(E,S):
   b,out,u,t,sec=ex.pool(s);y=ex.tag(truth,b);V=np.unique(np.concatenate([u,np.array([U.decode(s,v) for v in allmods.values()])]),axis=0);assert np.all(V@ex.c.hx.T%2==s);tt=np.array([ex.tag(v,b) for v in V]);ss=np.unique(tt);bm=ex.mass(V,tt,ss)
   def sel(v):return int(ss[np.argmax(v)])
   pred={'BP_OSD0':0,'ERM':sel(bm@erm),'regular_mechanism':sel(bm@ex.source),'bank_bootstrap':sel(posterior(bm,wb).mean(0))};lp={k:U.logprob(V,v) for k,v in allmods.items()};lm={k:np.array([logsumexp(v[tt==j]) for j in ss]) for k,v in lp.items()}
   for k in models:pred[k]=sel(lm[k])
   for k,g in groups.items():pred[k]=sel(logsumexp(np.stack([lm[k+'_'+str(i)] for i in range(len(g))]),axis=0))
   tlp=U.logprob(V,x);pred['true_model_DIAGNOSTIC']=sel(np.array([logsumexp(tlp[tt==j]) for j in ss]));pred['candidate_oracle_DIAGNOSTIC']=y if y in ss else -1
   for k,v in pred.items():errs.setdefault(k,[]).append(int(v!=y))
  rows.append(dict(code=n,seed=seed,cal=cal,condition=kind,n=len(E),counts={k:sum(v) for k,v in errs.items()},rate_rmse={k:float(np.sqrt(np.mean((U.rates(v)[0]-U.rates(x)[0])**2))) for k,v in models.items()},episode_errors={k:np.array(v).reshape(-1,14).sum(1).tolist() for k,v in errs.items()}))
 print('support tested',n,seed,cal,round(time.monotonic()-st,1),flush=True);return rows

def main():
 a=argparse.ArgumentParser();a.add_argument('action',choices=['train','test']);a.add_argument('--sizes',type=int,nargs='+',default=[72,144]);a.add_argument('--train',type=int,default=1200);a.add_argument('--seeds',type=int,nargs='+',default=[2203,2207,2213,2221,2237]);a.add_argument('--cal',type=int,nargs='+',default=[70,350]);a.add_argument('--episodes',type=int,default=12);a.add_argument('--workers',type=int,default=4);a.add_argument('--out',default='support_results.json');a=a.parse_args()
 if a.action=='train':
  with ProcessPoolExecutor(max_workers=min(a.workers,len(a.sizes))) as pool:
   for f in as_completed([pool.submit(train_support,n,a.train) for n in a.sizes]):f.result()
 else:
  rows=[]
  with ProcessPoolExecutor(max_workers=a.workers) as pool:
   for f in as_completed([pool.submit(run_support,(n,s,c,a.episodes)) for n in a.sizes for c in a.cal for s in a.seeds]):rows.extend(f.result());Path(a.out).write_text(json.dumps({'config':vars(a),'results':rows},indent=2))
if __name__=='__main__':main()
