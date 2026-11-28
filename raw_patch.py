"""Raw-histogram control: same generator, graph, feasibility and loss as PatchNet,
but the four analytic likelihood-score features are replaced by the entire 32-bin
local syndrome histogram. More input parameters than proposed estimator.
"""
from patch import *
class RawPatches(Patches):
 def feature(self,mean,N,hist):return np.column_stack([self.F.make(mean,N),hist]).astype('float32')
class RawNet(PatchNet):
 def __init__(self,U,use_moments=True):
  super().__init__(U,use_moments);self.f=nn.Sequential(nn.Linear(40,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
def raw_train(n,N):
 import patch as P
 old,oldp=P.PatchNet,P.Patches;P.PatchNet=RawNet;P.Patches=RawPatches
 dest=Path('raw_training');dest.mkdir(exist_ok=True);cwd=Path.cwd();os.chdir(dest)
 try:P.patch_train(n,N)
 finally:os.chdir(cwd);P.PatchNet=old;P.Patches=oldp
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--sizes',nargs='+',type=int,default=[72,144]);a.add_argument('--train',type=int,default=600);a=a.parse_args()
 with ProcessPoolExecutor(max_workers=2) as pool:
  for f in as_completed([pool.submit(raw_train,n,a.train) for n in a.sizes]):f.result()
