"""Additional strong composition-aware controls and covariance-aware joint inversion."""
import numpy as np
from scipy.optimize import minimize,Bounds,LinearConstraint,nnls
from scipy.linalg import cho_factor,cho_solve
from mechanism_union import Union

def constrained(U,H,g,x):
 def fun(v):return .5*v@H@v-g@v,H@v-g
 res=minimize(fun,x,jac=True,method='SLSQP',bounds=Bounds(0,U.cap*.999),constraints=[LinearConstraint(U.B,0,U.cap*.999)],options={'maxiter':100,'ftol':1e-9})
 return U.project(res.x)

def nnls_fit(U,mean):
 b=np.log(np.clip(mean[U.keep],.025,.9999))-U.log0
 x=nnls(np.sqrt(U.w)[:,None]*U.A,np.sqrt(U.w)*b,maxiter=1000)[0]
 return U.project(x)

def raw_fit(U,mean,init):
 y=mean[U.keep];wt=1/np.maximum(1-y*y,.02)
 def fun(x):
  m=np.exp(U.log0+U.A@x);d=m-y;return .5*np.sum(wt*d*d)+.5*U.lam*(x@x), U.A.T@(wt*d*m)+U.lam*x
 res=minimize(fun,init,jac=True,method='SLSQP',bounds=Bounds(0,U.cap*.999),constraints=[LinearConstraint(U.B,0,U.cap*.999)],options={'maxiter':100,'ftol':1e-9})
 return U.project(res.x)

def gls_fit(U,mom,init,shrink=.75):
 # Use independent calibration episodes (means), covariance of logged moments
 # via delta method and diagonal shrinkage. No target error labels.
 y=mom.mean(0)[U.keep];b=np.log(np.clip(y,.025,.9999))-U.log0
 # Shrink empirical covariance toward model-derived diagonal (averaged over 14 rounds).
 Z=(mom[:,U.keep]-y)/np.maximum(y,.05);Z*=np.sqrt((1-shrink)/max(len(mom)-1,1));D=shrink/(14*U.w)
 # Woodbury inverse applied to [design, response]; inversion dimension = #episodes.
 V=np.c_[U.A,b];base=V/D[:,None];M=np.eye(len(Z))+(Z/D)@Z.T
 F=cho_factor(M,lower=True);IV=base-(Z.T/D[:,None])@cho_solve(F,Z@base)
 H=U.A.T@IV[:,:-1]+U.lam*np.eye(U.M);g=U.A.T@IV[:,-1]
 return constrained(U,H,g,init)
