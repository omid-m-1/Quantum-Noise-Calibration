"""Matched calibration benchmark with explicit likelihood-score ablations.
All deployment calibration is unlabeled. The same finite candidate set is used
for all class-scoring methods; classical BP+OSD0 uses its own correction.
"""
from patch import *
from raw_patch import RawNet


def likelihood_fit(P, hist, init, ridge=0.0):
    """Constrained penalized composite negative log likelihood per patch."""
    U = P.U
    def obj(x):
        m, q = P.dist(x)
        cost = -(hist*np.log(q)).sum()/U.M + ridge*np.mean((x/U.cap)**2)/2
        grad = -P.flat.T@((hist/q@P.W)*m).ravel()/U.M + ridge*x/(U.M*U.cap**2)
        return cost, grad
    result = minimize(obj, init, jac=True, method='SLSQP',
                      bounds=Bounds(0, U.cap*.999),
                      constraints=[LinearConstraint(U.B,0,U.cap*.999)],
                      options={'maxiter':75,'ftol':1e-8})
    return U.project(result.x)


def fisher_scoring(P, hist, init, iterations=8, ridge=.01):
    """Damped diagonal Fisher scoring with feasible projection and line search.
    Uses the same local composite likelihood as the learned score features.
    This is a diagonal approximation, not full Fisher scoring.
    """
    U=P.U; x=init.copy()
    def value(v):
        _,q=P.dist(v)
        return -(hist*np.log(q)).sum()/U.M + ridge*np.mean((v/U.cap)**2)/2
    old=value(x)
    for _ in range(iterations):
        m,q=P.dist(x)
        # All patch contributions to every rate, not just its own patch.
        derivative=np.einsum('pki,kz->pzi',P.A*m[:,:,None],P.W,optimize=True)
        g=np.einsum('pz,pzi->i',hist/q,derivative)/U.M-ridge*x/(U.M*U.cap**2)
        info=np.einsum('pz,pzi,pzi->i',1/q,derivative,derivative)/U.M+ridge/(U.M*U.cap**2)
        direction=g/np.maximum(info,1e-8)
        for step in (1.,.5,.25,.125,.0625):
            trial=U.project(x+step*direction); new=value(trial)
            if new<old-1e-10:
                x,old=trial,new; break
        else: break
    return x


def evaluate(arg):
    n,seed,cal,ep=arg; start=time.monotonic(); ex=Engine(n); U=Union(ex); P=Patches(U)
    nets={}
    for file,typ,names in [(f'model_{n}.pt',Net,('simple_learned','moment_rate')),
                           (f'patch_{n}.pt',PatchNet,('score_rate',)),
                           (f'raw_training/patch_{n}.pt',RawNet,('score_rate',))]:
        for name in names:
            state=torch.load(file,weights_only=True)['nets'][name]
            net=typ(U,name!='simple_learned'); net.load_state_dict(state); net.eval()
            nets['raw_histogram_rate' if typ==RawNet else name]=net
    erm,_,_=learn_erm(ex,seed+910000,15); rows=[]
    for ci,kind in enumerate(['unseen_disjoint','unseen_overlap','heterogeneous']):
        x=target(U,seed*19+830000+ci,kind); rng=np.random.default_rng(seed*29+81000+ci)
        cs=U.sample(x,cal,rng)@ex.c.hx.T%2
        tick=time.perf_counter(); m=ex.model.moments(cs); mean=m.mean(0); h=P.hist(cs); preprocessing=time.perf_counter()-tick
        timing={}; models={}
        def estimate(name,fun):
            tick=time.perf_counter(); models[name]=fun(); timing[name]=preprocessing+time.perf_counter()-tick
        estimate('joint',lambda:U.fit(mean)); center=models['joint']
        estimate('NNLS',lambda:nnls_fit(U,mean))
        estimate('raw_moment',lambda:raw_fit(U,mean,U.fit(mean)))
        estimate('composite_likelihood',lambda:P.fit(h,U.fit(mean)))
        estimate('regularized_composite_likelihood',lambda:likelihood_fit(P,h,U.fit(mean),ridge=.01))
        estimate('diagonal_fisher_scoring',lambda:fisher_scoring(P,h,U.fit(mean)))
        # Keep baseline bootstrap RNG consumption identical to patch.py.
        xs=[U.fit(m[rng.integers(len(m),size=len(m))].mean(0)) for _ in range(3)]
        wb=np.array([ex.model.fit(mean)]+[ex.model.fit(m[rng.integers(len(m),size=len(m))].mean(0)) for _ in range(3)])
        for name,net in nets.items():
            def inference(name=name,net=net):
                if name=='score_rate': features=P.feature(mean,cal,h)
                elif name=='raw_histogram_rate': features=np.column_stack([P.F.make(mean,cal),h]).astype('float32')
                else: features=P.F.make(mean,cal)
                with torch.no_grad(): return U.project(net(torch.tensor(features)[None])[0].numpy()*U.cap)
            estimate(name,inference)
        E=U.sample(x,ep*14,rng); S=E@ex.c.hx.T%2; errs={}; pool_sizes=[]
        for truth,s in zip(E,S):
            b,out,u,t,sec=ex.pool(s)
            V=np.unique(np.concatenate([u,np.array([U.decode(s,v) for v in models.values()])]),axis=0)
            assert np.all(V@ex.c.hx.T%2==s)
            tt=np.array([ex.tag(v,b) for v in V]); ss=np.unique(tt); bm=ex.mass(V,tt,ss); pool_sizes.append(len(V))
            def sel(v): return int(ss[np.argmax(v)])
            pred={'BP_OSD0':0,'ERM':sel(bm@erm),'regular_mechanism':sel(bm@ex.source),'bank_bootstrap':sel(posterior(bm,wb).mean(0))}
            for name,v in models.items():
                lp=U.logprob(V,v); pred[name]=sel(np.array([logsumexp(lp[tt==j]) for j in ss]))
            # Privileged diagnostics are not used in any prediction above.
            lp=U.logprob(V,x); pred['true_model_DIAGNOSTIC']=sel(np.array([logsumexp(lp[tt==j]) for j in ss]))
            y=ex.tag(truth,b); pred['candidate_oracle_DIAGNOSTIC']=y if y in ss else -1
            for name,v in pred.items(): errs.setdefault(name,[]).append(int(v!=y))
        rows.append(dict(code=n,seed=seed,cal=cal,condition=kind,n=len(E),counts={k:sum(v) for k,v in errs.items()},rate_rmse={k:float(np.sqrt(np.mean((U.rates(v)[0]-U.rates(x)[0])**2))) for k,v in models.items()},calibration_seconds=timing,mean_candidate_count=float(np.mean(pool_sizes)),episode_errors={k:np.array(v).reshape(-1,14).sum(1).tolist() for k,v in errs.items()}))
    print('matched benchmark',n,seed,cal,round(time.monotonic()-start,1),flush=True); return rows


def main():
    a=argparse.ArgumentParser(); a.add_argument('--sizes',type=int,nargs='+',default=[72,144]); a.add_argument('--seeds',type=int,nargs='+',default=[2081,2083,2087,2089,2099]); a.add_argument('--cal',type=int,nargs='+',default=[70]); a.add_argument('--episodes',type=int,default=12); a.add_argument('--workers',type=int,default=4); a.add_argument('--out',default='matched_results.json'); a=a.parse_args(); rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for f in as_completed([pool.submit(evaluate,(n,s,c,a.episodes)) for n in a.sizes for c in a.cal for s in a.seeds]):
            rows.extend(f.result()); Path(a.out).write_text(json.dumps({'config':vars(a),'results':rows},indent=2))
if __name__=='__main__': main()
