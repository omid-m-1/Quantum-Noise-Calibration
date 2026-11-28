"""Matched-feature, matched-parameter non-message-passing control and size transfer.
Uses the same patch feature computation and source generator as patch.py.
"""
from patch import *
from raw_patch import RawNet
class FlatPatch(PatchNet):
 def forward(self,x):
  h=self.f(x);v=torch.sigmoid(self.h(torch.cat([h,h],-1)).squeeze(-1));a=(v@self.B.T)/.999;return v/torch.maximum(torch.ones_like(v),torch.maximum(a[...,self.ends[0]],a[...,self.ends[1]]))
def flat_train(n,N):
 import patch as P
 # Reuse source train/validation generator and optimizer exactly.
 old=P.PatchNet;P.PatchNet=FlatPatch
 try:
  # patch_train writes patch_n.pt; isolate output by directory, with no mutation of prior checkpoints.
  dest=Path('flat_training');dest.mkdir(exist_ok=True);cwd=Path.cwd();os.chdir(dest)
  try:P.patch_train(n,N)
  finally:os.chdir(cwd)
 finally:P.PatchNet=old

def run(arg):
 n,seed,cal,ep=arg;start=time.monotonic();ex=Engine(n);U=Union(ex);P=Patches(U);nets={}
 for source in (72,144):
  for file,typ in [(f'model_{source}.pt',Net),(f'patch_{source}.pt',PatchNet),(f'flat_training/patch_{source}.pt',FlatPatch),(f'raw_training/patch_{source}.pt',RawNet)]:
   for name,sd in torch.load(file,weights_only=True)['nets'].items():
    if name not in ('simple_learned','moment_rate','score_rate','score_logical'):continue
    net=typ(U,name!='simple_learned');net.load_state_dict({k:v for k,v in sd.items() if k.startswith(('f.','h.'))},strict=False);net.eval();prefix='raw_' if typ==RawNet else ('flat_' if typ==FlatPatch else '');nets[f'{source}_{prefix}{name}']=net
 erm,_,_=learn_erm(ex,seed+910000,15);rows=[]
 for ci,kind in enumerate(['unseen_disjoint','unseen_overlap','heterogeneous']):
  x=target(U,seed*19+1230000+ci,kind);rng=np.random.default_rng(seed*29+191000+ci);cs=U.sample(x,cal,rng)@ex.c.hx.T%2;m=ex.model.moments(cs);mean=m.mean(0);h=P.hist(cs);center=U.fit(mean);nnls=nnls_fit(U,mean);raw=raw_fit(U,mean,center);wb=np.array([ex.model.fit(mean)]+[ex.model.fit(m[rng.integers(len(m),size=len(m))].mean(0)) for _ in range(3)]);f=P.feature(mean,cal,h)
  with torch.no_grad():learned={k:U.project(v(torch.tensor(np.column_stack([f[:,:8],h]).astype('float32') if 'raw_score_' in k else (f if 'score_' in k else f[:,:8]))[None])[0].numpy()*U.cap) for k,v in nets.items()}
  models={'NNLS':nnls,'raw_moment':raw,'joint':center,'composite_likelihood':P.fit(h,center),**learned};E=U.sample(x,ep*14,rng);S=E@ex.c.hx.T%2;errs={}
  for truth,s in zip(E,S):
   b,out,u,t,sec=ex.pool(s);y=ex.tag(truth,b);V=np.unique(np.concatenate([u,np.array([U.decode(s,v) for v in models.values()])]),axis=0);assert np.all(V@ex.c.hx.T%2==s);tt=np.array([ex.tag(v,b) for v in V]);ss=np.unique(tt);bm=ex.mass(V,tt,ss)
   def sel(v):return int(ss[np.argmax(v)])
   pred={'BP_OSD0':0,'ERM':sel(bm@erm),'regular_mechanism':sel(bm@ex.source),'bank_bootstrap':sel(posterior(bm,wb).mean(0))};lp={k:U.logprob(V,v) for k,v in models.items()};lm={k:np.array([logsumexp(v[tt==j]) for j in ss]) for k,v in lp.items()}
   for k,v in lm.items():pred[k]=sel(v)
   tlp=U.logprob(V,x);pred['true_model_DIAGNOSTIC']=sel(np.array([logsumexp(tlp[tt==j]) for j in ss]));pred['candidate_oracle_DIAGNOSTIC']=y if y in ss else -1
   for k,v in pred.items():errs.setdefault(k,[]).append(int(v!=y))
  rows.append(dict(code=n,seed=seed,cal=cal,condition=kind,n=len(E),counts={k:sum(v) for k,v in errs.items()},rate_rmse={k:float(np.sqrt(np.mean((U.rates(v)[0]-U.rates(x)[0])**2))) for k,v in models.items()},episode_errors={k:np.array(v).reshape(-1,14).sum(1).tolist() for k,v in errs.items()}))
 print('transfer288 tested',n,seed,cal,round(time.monotonic()-start,1),flush=True);return rows

def main():
 a=argparse.ArgumentParser();a.add_argument('action',choices=['train','test']);a.add_argument('--sizes',type=int,nargs='+',default=[288]);a.add_argument('--train',type=int,default=600);a.add_argument('--seeds',type=int,nargs='+',default=[2503,2521,2531,2539,2543]);a.add_argument('--cal',type=int,nargs='+',default=[70]);a.add_argument('--episodes',type=int,default=8);a.add_argument('--workers',type=int,default=4);a.add_argument('--out',default='transfer288_results.json');a=a.parse_args()
 if a.action=='train':
  with ProcessPoolExecutor(max_workers=min(a.workers,len(a.sizes))) as pool:
   for f in as_completed([pool.submit(flat_train,n,a.train) for n in a.sizes]):f.result()
 else:
  rows=[]
  with ProcessPoolExecutor(max_workers=a.workers) as pool:
   for f in as_completed([pool.submit(run,(n,s,c,a.episodes)) for n in a.sizes for c in a.cal for s in a.seeds]):rows.extend(f.result());Path(a.out).write_text(json.dumps({'config':vars(a),'results':rows},indent=2))
if __name__=='__main__':main()
