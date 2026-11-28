"""Differentiable physical-pattern likelihood and generator-trained logical-contrast loss.
Reverse-mode differentiation through exact tree marginalization, enumerating
cycle edges. Unlike latent-event scoring, duplicate event assignments for the
same physical pattern are summed. The logical loss is still truncated to the
finite candidate list; it is not exact degenerate ML decoding.
"""
from patch import *
from numba import njit
@njit(cache=True)
def pattern_grad(e,r,t,B,children,child_edges,order,roots,extra,edges):
 n=len(t);M=len(r);D=children.shape[1];total=0.;gr=np.zeros(M);gt=np.zeros(n)
 for mask in range(1<<len(extra)):
  ee=e.copy();pr=1.
  for j in range(len(extra)):
   k=extra[j];b=(mask>>j)&1;pr*=r[k] if b else 1-r[k]
   if b:ee[edges[k,0]]^=1;ee[edges[k,1]]^=1
  msg=np.empty((n,2));xs=np.ones((n,D+1));ys=np.zeros((n,D+1));cnt=np.zeros(n,np.int64)
  for v in order:
   xx=1.;yy=0.
   for k in range(D):
    c=children[v,k]
    if c<0:break
    j=child_edges[v,k];A=(1-r[j])*msg[c,0];C=r[j]*msg[c,1];xx,yy=xx*A+yy*C,xx*C+yy*A;xs[v,k+1]=xx;ys[v,k+1]=yy;cnt[v]+=1
   a=t[v] if ee[v] else 1-t[v];b=1-a;msg[v,0]=xx*a+yy*b;msg[v,1]=xx*b+yy*a
  for v in roots:pr*=msg[v,0]
  total+=pr
  adj=np.zeros((n,2));dr=np.zeros(M);dt=np.zeros(n)
  for v in roots:adj[v,0]=1/max(msg[v,0],1e-300)
  for j in range(len(extra)):
   k=extra[j];b=(mask>>j)&1;dr[k]=(1/max(r[k],1e-12)) if b else -1/max(1-r[k],1e-12)
  for ii in range(len(order)-1,-1,-1):
   v=order[ii];a=t[v] if ee[v] else 1-t[v];b=1-a;k=cnt[v];xx=xs[v,k];yy=ys[v,k];g0,g1=adj[v];dt[v]=(g0-g1)*(xx-yy)*(1 if ee[v] else -1);gx=g0*a+g1*b;gy=g0*b+g1*a
   for k in range(cnt[v]-1,-1,-1):
    c=children[v,k];j=child_edges[v,k];xx=xs[v,k];yy=ys[v,k];A=(1-r[j])*msg[c,0];C=r[j]*msg[c,1];da=gx*xx+gy*yy;dc=gx*yy+gy*xx;dr[j]=-da*msg[c,0]+dc*msg[c,1];adj[c,0]=da*(1-r[j]);adj[c,1]=dc*r[j];gx,gy=gx*A+gy*C,gx*C+gy*A
  gr+=pr*dr;gt+=pr*dt
 total=max(total,1e-300);g=gr/total*(1-2*r)/2
 for j in range(M):
  u,v=edges[j];g[j]-=(gt[u]/total*(1-2*t[u])+gt[v]/total*(1-2*t[v]))/2
 return np.log(total),g
@njit(cache=True)
def batch_grad(V,X,B,cap,children,child_edges,order,roots,extra,edges):
 b,q,c,n=V.shape;out=np.zeros((b,q,c));g=np.zeros((b,q,c,X.shape[1]),np.float32)
 for i in range(b):
  r=np.maximum(-np.expm1(-X[i])/2,1e-10);t=np.maximum(-np.expm1(-cap+B@X[i])/2,1e-10)
  for j in range(q):
   for k in range(c):
    out[i,j,k],g[i,j,k]=pattern_grad(V[i,j,k],r,t,B,children,child_edges,order,roots,extra,edges)
 return out,g
class ExactPhysical(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,V,U):
  out,g=batch_grad(V.detach().numpy(),x.detach().double().numpy(),U.B,U.cap,*U.args[1:]);ctx.save_for_backward(torch.from_numpy(g));return torch.from_numpy(out.astype('float32'))
 @staticmethod
 def backward(ctx,go):
  (g,)=ctx.saved_tensors;return (go[...,None]*g).sum((1,2)),None,None

def exact_train(n,N,control=False):
 st=time.monotonic();U=Union(Engine(n));P=Patches(U);rng=np.random.default_rng(17001+n);X=[];Y=[];V=[];T=[];Mask=[]
 for i in range(N):
  x=generate(U,rng);k=int(rng.choice([42,70,140,350]));sy=U.sample(x,k,rng)@U.c.hx.T%2;f=P.feature(U.ex.model.moments(sy).mean(0),k,P.hist(sy));X.append(f);Y.append(x/U.cap);guess=U.project(np.maximum(f[:,1],0)*U.cap);avg=U.project(np.full(U.M,.25*U.cap));r,t=U.rates(x);zz=(rng.random((4,U.c.n+U.M))<np.r_[t,r]).astype(np.uint8);vs=[];ts=[];ms=[]
  for z in zz:
   s=U.ext.syndrome(z);truth=U.ext.physical(z);arr=np.unique([U.ext.physical(latent(U,s,q)) for q in (guess,avg,x,U.project(guess*2),np.zeros(U.M))],axis=0);hit=np.array([not U.c.logical_failure(v^truth) for v in arr]);pad=np.zeros((5,U.c.n),np.uint8);pad[:len(arr)]=arr;pos=np.zeros(5,bool);pos[:len(arr)]=hit;mask=np.zeros(5,bool);mask[:len(arr)]=1;vs.append(pad);ts.append(pos);ms.append(mask)
  V.append(vs);T.append(ts);Mask.append(ms)
 X,Y,V,T,M=[torch.tensor(np.array(a),dtype=d) for a,d in zip([X,Y,V,T,Mask],[torch.float32,torch.float32,torch.uint8,torch.bool,torch.bool])];tr=torch.arange(int(.85*N));va=torch.arange(int(.85*N),N);net=PatchNet(U);base=torch.load(f'patch_{n}.pt',weights_only=True)['nets']['score_rate'];states={};logs={}
 for lam in ([0.] if control else [.1,.5]):
  net.load_state_dict(base);opt=torch.optim.AdamW(net.parameters(),lr=.0008);best=float('inf');state=None;torch.manual_seed(7103)
  def loss(i):
   v=net(X[i]);mse=((v-Y[i])**2).mean();
   if not lam:return mse,mse,mse*0
   sc=ExactPhysical.apply(v*U.cap,V[i],U).masked_fill(~M[i],-1e9);ok=T[i].any(-1);ll=(torch.logsumexp(sc,-1)-torch.logsumexp(sc.masked_fill(~T[i],-1e9),-1))[ok].mean();return mse+lam*ll,mse,ll
  for ep in range(12):
   net.train()
   for ix in tr[torch.randperm(len(tr))].split(64):
    opt.zero_grad();l,*_=loss(ix);l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
   net.eval()
   with torch.no_grad():vals=[float(v) for v in loss(va)]
   if vals[0]<best:best=vals[0];state={k:v.detach().clone() for k,v in net.state_dict().items()};log=vals
  states[f'exact_logical_{lam}']=state;logs[f'exact_logical_{lam}']=log
 torch.save({'nets':states,'logs':logs,'N':N},f'{"continued_rate" if control else "exact"}_{n}.pt');print('exact trained',n,round(time.monotonic()-st,1),logs,flush=True)
def main():
 a=argparse.ArgumentParser();a.add_argument('--sizes',type=int,nargs='+',default=[72,144]);a.add_argument('--train',type=int,default=360);a.add_argument('--control',action='store_true');a=a.parse_args()
 with ProcessPoolExecutor(max_workers=min(2,len(a.sizes))) as pool:
  for f in as_completed([pool.submit(exact_train,n,a.train,a.control) for n in a.sizes]):f.result()
if __name__=='__main__':main()
