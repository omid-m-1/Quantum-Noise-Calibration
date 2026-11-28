import numpy as np
import torch
from patch import Patches, PatchNet, Features
from generator import Engine,Union,generate
from exact_logical import pattern_grad,ExactPhysical
import pytest
@pytest.mark.parametrize('n',[72,144])
def test_physical_patches_and_gradient(n):
 U=Union(Engine(n));P=Patches(U);rng=np.random.default_rng(928+n);x=U.project(rng.uniform(.02,.1,U.M)*U.cap);mu,q=P.dist(x);assert np.allclose(q.sum(1),1,atol=1e-10);assert (q>0).all();r,t=U.rates(x);assert np.allclose((1-2*t)*np.exp(-U.B@x),1-2*U.p)
 e=U.sample(x,1,rng)[0];v,g=pattern_grad(e,r,t,U.B,*U.args[1:]);assert abs(v-U.logprob(e[None],x)[0])<1e-8
 for j in rng.choice(U.M,8,replace=False):
  dx=np.zeros(U.M);dx[j]=1e-6;gd=(U.logprob(e[None],x+dx)[0]-U.logprob(e[None],x-dx)[0])/2e-6;assert abs(g[j]-gd)<1e-4
 z=torch.tensor(x[None],dtype=torch.float32,requires_grad=True);vv=torch.tensor(e[None,None,None]);ExactPhysical.apply(z,vv,U).sum().backward();assert np.max(np.abs(z.grad.numpy()[0]-g))<1e-4
@pytest.mark.parametrize('n',[72,144])
def test_generator_feasibility(n):
 U=Union(Engine(n));P=Patches(U);rng=np.random.default_rng(82+n)
 for i in range(10):
  x=generate(U,rng);assert np.max(U.B@x)<=U.cap;assert (x>=0).all();s=U.sample(x,70,rng)@U.c.hx.T%2;f=P.feature(U.ex.model.moments(s).mean(0),70,P.hist(s));net=PatchNet(U);v=net(torch.tensor(f)[None])[0].detach().numpy()*U.cap;assert np.max(U.B@v)<=U.cap+1e-7;assert np.array_equal(U.c.syndrome(U.decode(s[0],v)),s[0]);assert not U.c.logical_failure(U.c.hz[0])
