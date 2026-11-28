"""Exact mechanism-local parity likelihood features and composite-likelihood control.
Every five-check patch is generated from the supports of the two physical qubits.
No target labels or target mechanism parameters are used to estimate rates.
"""
from generator import *
from scipy.optimize import minimize, Bounds, LinearConstraint

class Patches:
 def __init__(self,U):
  self.U=U;self.F=Features(U);self.checks=np.array([np.flatnonzero(U.c.hx[:,a]|U.c.hx[:,b]) for a,b in U.edges]);self.bits=((np.arange(32)[:,None]>>np.arange(5))&1).astype(np.uint8);self.W=(1-2*(self.bits.astype(int)@self.bits.T%2))/32
  support=np.einsum('kc,mcn->mkn',self.bits,U.c.hx[self.checks])%2;self.A=2*(support[:,:,U.edges[:,0]]&support[:,:,U.edges[:,1]]).astype(float);self.log0=support.sum(-1)*np.log(1-2*U.p);self.flat=self.A.reshape(-1,U.M);self.own=np.stack([self.A[j,:,j] for j in range(U.M)])
 def hist(self,s):
  c=(s[:,self.checks]*(1<<np.arange(5))).sum(-1);return np.stack([np.bincount(c[:,j],minlength=32)/len(s) for j in range(self.U.M)])
 def dist(self,x):
  m=np.exp(self.log0+(self.flat@x).reshape(self.log0.shape));q=m@self.W;return m,np.maximum(q,1e-12)
 def feature(self,mean,N,hist):
  U=self.U;f=self.F.make(mean,N);x=U.project(np.maximum(f[:,1],0)*U.cap);extras=[]
  for v in [np.zeros(U.M),x]:
   m,q=self.dist(v);der=(m*self.own)@self.W;g=(hist*der/q).sum(-1);I=(der*der/q).sum(-1);extras.extend([g/np.maximum(I,1e-10)/U.cap, g/np.sqrt(np.maximum(I,1e-10))*np.sqrt(N)/10])
  return np.column_stack([f,np.stack(extras,-1)]).astype('float32')
 def fit(self,hist,init):
  U=self.U
  def obj(x):
   m,q=self.dist(x);cost=-(hist*np.log(q)).sum()/U.M;grad=-self.flat.T@((hist/q@self.W)*m).ravel()/U.M
   return cost,grad
  fit=minimize(obj,init,jac=True,method='SLSQP',bounds=Bounds(0,U.cap*.999),constraints=[LinearConstraint(U.B,0,U.cap*.999)],options={'maxiter':75,'ftol':1e-8})
  return U.project(fit.x)
class PatchNet(Net):
 def __init__(self,U,use_moments=True):
  super().__init__(U,use_moments);self.f=nn.Sequential(nn.Linear(12,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())

def patch_train(n,N):
 start=time.monotonic();U=Union(Engine(n));P=Patches(U);rng=np.random.default_rng(17001+n);X=[];Y=[];Z=[];T=[];Mask=[]
 for i in range(N):
  x=generate(U,rng);k=int(rng.choice([42,70,140,350]));sy=U.sample(x,k,rng)@U.c.hx.T%2;f=P.feature(U.ex.model.moments(sy).mean(0),k,P.hist(sy));X.append(f);Y.append(x/U.cap);guess=U.project(np.maximum(f[:,1],0)*U.cap);avg=U.project(np.full(U.M,.25*U.cap));r,t=U.rates(x);zz=(rng.random((5,U.c.n+U.M))<np.r_[t,r]).astype(np.uint8);zs=[];ts=[];ms=[]
  for z in zz:
   s=U.ext.syndrome(z);truth=U.ext.physical(z);arr=np.unique([latent(U,s,q) for q in (guess,avg,x,U.project(guess*2),np.zeros(U.M))],axis=0);hit=np.array([not U.c.logical_failure(U.ext.physical(v)^truth) for v in arr]);pad=np.zeros((5,len(z)),np.float32);pad[:len(arr)]=arr;pos=np.zeros(5,bool);pos[:len(arr)]=hit;mask=np.zeros(5,bool);mask[:len(arr)]=1;zs.append(pad);ts.append(pos);ms.append(mask)
  Z.append(zs);T.append(ts);Mask.append(ms)
 data=[torch.tensor(np.array(a),dtype=d) for a,d in zip([X,Y,Z,T,Mask],[torch.float32,torch.float32,torch.float32,torch.bool,torch.bool])]
 # Reuse exact source split and optimizer of generator.py with expanded analytical features.
 import generator as G
 old=G.Net;G.Net=PatchNet
 try:
  st,log=G.fit(U,data,True,0,7103,45);st2,log2=G.fit(U,data,True,.1,7103,25,st)
 finally:G.Net=old
 torch.save({'nets':{'score_rate':st,'score_logical':st2},'logs':{'score_rate':log,'score_logical':log2},'N':N},f'patch_{n}.pt');print('patch trained',n,round(time.monotonic()-start,1),log,log2,flush=True)

def test(arg):
 n,seed,cal,ep=arg;st=time.monotonic();ex=Engine(n);U=Union(ex);P=Patches(U);nets={}
 for file,typ in [(f'model_{n}.pt',Net),(f'patch_{n}.pt',PatchNet)]:
  for name,sd in torch.load(file,weights_only=True)['nets'].items():
   net=typ(U,name!='simple_learned');net.load_state_dict(sd);net.eval();nets[name]=net
 erm,_,_=learn_erm(ex,seed+910000,15);rows=[]
 for ci,kind in enumerate(['unseen_disjoint','unseen_overlap','heterogeneous']):
  x=target(U,seed*19+830000+ci,kind);rng=np.random.default_rng(seed*29+81000+ci);cs=U.sample(x,cal,rng)@ex.c.hx.T%2;m=ex.model.moments(cs);mean=m.mean(0);h=P.hist(cs);center=U.fit(mean);nnls=nnls_fit(U,mean);raw=raw_fit(U,mean,center);xs=[U.fit(m[rng.integers(len(m),size=len(m))].mean(0)) for _ in range(3)];wb=np.array([ex.model.fit(mean)]+[ex.model.fit(m[rng.integers(len(m),size=len(m))].mean(0)) for _ in range(3)])
  f=P.feature(mean,cal,h)
  with torch.no_grad():learned={k:U.project(v(torch.tensor(f if k.startswith('score_') else f[:,:8])[None])[0].numpy()*U.cap) for k,v in nets.items()}
  models={'NNLS':nnls,'raw_moment':raw,'joint':center,'composite_likelihood':P.fit(h,center),**{f'boot{i}':q for i,q in enumerate(xs)},**learned};E=U.sample(x,ep*14,rng);S=E@ex.c.hx.T%2;errs={}
  for truth,s in zip(E,S):
   b,out,u,t,sec=ex.pool(s);y=ex.tag(truth,b);V=np.unique(np.concatenate([u,np.array([U.decode(s,v) for v in models.values()])]),axis=0);assert np.all(V@ex.c.hx.T%2==s);tt=np.array([ex.tag(v,b) for v in V]);ss=np.unique(tt);bm=ex.mass(V,tt,ss)
   def sel(v):return int(ss[np.argmax(v)])
   pred={'BP_OSD0':0,'ERM':sel(bm@erm),'regular_mechanism':sel(bm@ex.source),'bank_bootstrap':sel(posterior(bm,wb).mean(0))};lp={k:U.logprob(V,v) for k,v in models.items()};lm={k:np.array([logsumexp(v[tt==j]) for j in ss]) for k,v in lp.items()}
   for k,v in lm.items():
    if not k.startswith('boot'):pred[k]=sel(v)
   pred['joint_bootstrap']=sel(logsumexp(np.stack([lm['joint']]+[lm[f'boot{i}'] for i in range(3)]),axis=0));tlp=U.logprob(V,x);pred['true_model_DIAGNOSTIC']=sel(np.array([logsumexp(tlp[tt==j]) for j in ss]));pred['candidate_oracle_DIAGNOSTIC']=y if y in ss else -1
   for k,v in pred.items():errs.setdefault(k,[]).append(int(v!=y))
  rows.append(dict(code=n,seed=seed,cal=cal,condition=kind,n=len(E),counts={k:sum(v) for k,v in errs.items()},rate_rmse={k:float(np.sqrt(np.mean((U.rates(v)[0]-U.rates(x)[0])**2))) for k,v in models.items()},episode_errors={k:np.array(v).reshape(-1,14).sum(1).tolist() for k,v in errs.items()}))
 print('patch tested',n,seed,cal,round(time.monotonic()-st,1),flush=True);return rows

def main():
 a=argparse.ArgumentParser();a.add_argument('action',choices=['train','test']);a.add_argument('--sizes',type=int,nargs='+',default=[72,144]);a.add_argument('--train',type=int,default=600);a.add_argument('--seeds',type=int,nargs='+',default=[2081,2083,2087,2089,2099]);a.add_argument('--cal',type=int,nargs='+',default=[70,350]);a.add_argument('--episodes',type=int,default=12);a.add_argument('--workers',type=int,default=4);a.add_argument('--out',default='patch_results.json');a=a.parse_args()
 if a.action=='train':
  with ProcessPoolExecutor(max_workers=min(a.workers,len(a.sizes))) as pool:
   for f in as_completed([pool.submit(patch_train,n,a.train) for n in a.sizes]):f.result()
 else:
  rows=[]
  with ProcessPoolExecutor(max_workers=a.workers) as pool:
   for f in as_completed([pool.submit(test,(n,s,c,a.episodes)) for n in a.sizes for c in a.cal for s in a.seeds]):rows.extend(f.result());Path(a.out).write_text(json.dumps({'config':vars(a),'results':rows},indent=2))
if __name__=='__main__':main()
