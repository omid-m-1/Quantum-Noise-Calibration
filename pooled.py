"""Exploratory pooled low-calibration results for fixed method identities.
Candidate pool differs by study, so this is not a single preregistered benchmark.
Stratified paired bootstrap resamples target seeds within each study; trained
checkpoints are fixed. No inference over training-seed variation.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent
fs=['patch_results.json','support_results.json','transfer_results.json','exact_results.json'];rows=[]
for f in fs:
 for z in json.loads((P/f).read_text())['results']:
  if z['cal']==70:rows.append(dict(study=f,code=z['code'],seed=z['seed'],n=z['n'],**z['counts']))
d=pd.DataFrame(rows);cols=['BP_OSD0','ERM','regular_mechanism','bank_bootstrap','NNLS','raw_moment','joint','composite_likelihood','simple_learned','moment_rate','score_rate','score_logical','true_model_DIAGNOSTIC','candidate_oracle_DIAGNOSTIC'];out=[]
for code,a in d.groupby('code'):
 b=a.groupby(['study','seed'])[['n']+cols].sum();N=b.n.sum();rng=np.random.default_rng(5567+code);boot=np.zeros((20000,len(cols)))
 for _,z in b.groupby('study'):
  dif=z[cols].to_numpy()-z.score_rate.to_numpy()[:,None];ix=rng.integers(len(z),size=(len(boot),len(z)));boot+=dif[ix].sum(1)
 for j,k in enumerate(cols):
  r=b[k].sum()/N*100;delta=(b[k].sum()-b.score_rate.sum())/N*100;lo,hi=np.quantile(100*boot[:,j]/N,[.025,.975]);out.append(dict(code=code,method=k,n=N,distinct_target_seeds=len(b),ler=r,improvement_pp=delta,relative_reduction_pct=100*(1-b.score_rate.sum()/b[k].sum()) if b[k].sum() else np.nan,ci_low=lo,ci_high=hi))
pd.DataFrame(out).to_csv(P/'pooled_low_calibration.csv',index=False);print(pd.DataFrame(out).round(3).to_string(index=False))
