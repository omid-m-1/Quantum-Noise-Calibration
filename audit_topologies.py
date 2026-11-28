"""Reconstruct source and held-out topology supports from deterministic generators.
No decoding or fitted outputs are needed to verify support separation.
"""
from generator import Engine,Union,generate,target,np
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
kinds=['unseen_disjoint','unseen_overlap','heterogeneous']
files={'generator72':('results.json',830000),'generator144':('results144.json',830000),'patch':('patch_results.json',830000),'support':('support_results.json',930000),'transfer':('transfer_results.json',1230000),'exact':('exact_results.json',1430000),'transfer288':('transfer288_results.json',1230000)}
def signature(x):return hashlib.sha256(np.packbits(x>0).tobytes()).hexdigest()
def source(U,N,seed,q):
 rng=np.random.default_rng(seed);out=set()
 for _ in range(N):
  x=generate(U,rng);out.add(signature(x));n=int(rng.choice([42,70,140,350]));U.sample(x,n,rng);rng.random((q,U.c.n+U.M))
 return out
res=[]
for n in [72,144]:
 U=Union(Engine(n));sets=[source(U,600,17001+n,5),source(U,800,45101+n,4),source(U,360,17001+n,4)];all_source=set.union(*sets)
 for st,(f,offset) in files.items():
  if not (root/f).exists():continue
  data=json.loads((root/f).read_text());seen=set();matches=0;nt=0
  for z in data['results']:
   if z['code']!=n:continue
   key=(z['seed'],z['condition']);
   if key in seen:continue
   seen.add(key);x=target(U,z['seed']*19+offset+kinds.index(z['condition']),z['condition']);nt+=1;matches+=signature(x) in all_source
  if nt:res.append(dict(code=n,study=st,unique_source_supports=len(all_source),target_topology_draws=nt,source_support_matches=matches))
(root/'topology_audit.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
