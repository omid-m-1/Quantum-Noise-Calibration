"""Aggregate measured held-out counts without changing any method decisions."""
import json,csv
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
files={'matched':'matched_results.json','generator72':'results.json','generator144':'results144.json','patch':'patch_results.json','support':'support_results.json','transfer':'transfer_results.json','exact':'exact_results.json','transfer288':'transfer288_results.json'}
rows=[]
for study,f in files.items():
 if not (ROOT/f).exists():continue
 data=json.loads((ROOT/f).read_text())
 for z in data['results']:
  for method,errors in z['counts'].items():
   rows.append(dict(study=study,code=z['code'],cal=z['cal'],seed=z['seed'],condition=z['condition'],method=method,n=z['n'],errors=errors,ler=100*errors/z['n'],rate_rmse=z.get('rate_rmse',{}).get(method,np.nan)))
df=pd.DataFrame(rows);df.to_csv(ROOT/'per_seed.csv',index=False)
keys=['study','code','cal','condition','method'];allrows=df.copy();allrows['condition']='ALL';d=pd.concat([df,allrows]);g=d.groupby(keys).agg(n=('n','sum'),errors=('errors','sum'),seeds=('seed','nunique'),mean_rate_rmse=('rate_rmse','mean')).reset_index();g['ler']=100*g.errors/g.n;g.to_csv(ROOT/'summary.csv',index=False)
paired=[]
for (study,code,cal,cond),a in d.groupby(keys[:-1]):
 b=a.groupby(['seed','method'])[['n','errors']].sum().reset_index();b['ler']=100*b.errors/b.n;p=b.pivot(index='seed',columns='method',values='ler')
 for candidate in p.columns:
  for base in p.columns:
   if base==candidate:continue
   q=(p[base]-p[candidate]).dropna();m=q.mean();h=q.sem()*t.ppf(.975,len(q)-1) if len(q)>1 else np.nan
   paired.append(dict(study=study,code=code,cal=cal,condition=cond,method=candidate,baseline=base,seeds=len(q),delta_pp=m,ci_low=m-h,ci_high=m+h,relative_reduction_pct=100*m/p.loc[q.index,base].mean() if p.loc[q.index,base].mean()>0 else np.nan))
pd.DataFrame(paired).to_csv(ROOT/'paired.csv',index=False)
print(g[g.condition=='ALL'].pivot(index='method',columns=['study','code','cal'],values='ler').round(3).to_string())
print('Distinct decisions per completed/partial study:',df.drop_duplicates(['study','code','cal','seed','condition']).groupby('study').n.sum().to_dict())
