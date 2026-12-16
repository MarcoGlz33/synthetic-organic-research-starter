"""Development-only proposal check after the original smoke run."""
import os
for v in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[v] = "1"

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import e0b_v16_validation as X

def probe(key):
 c,k,correct=key
 cell=(X.DEV,0,"target",0)
 z,t,rr,*_=X.case(cell,c,correct)
 fits,d=X.B.estimate(rr[:k],{'W':X.F.WeakPrior()},X.R.seed(*cell,k,"fit"),4096)
 ess=fits['W'].ess
 print(key,ess,flush=True)
 return dict(condition=c,k=k,corrected=correct,ess=ess,diagnostics=d)
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 with ProcessPoolExecutor(max_workers=10) as pool:
  results=list(pool.map(probe,[(c,k,ok) for c,ok in [('correlated',False),('gradual',False),('half',True),('random_mix',True),('prefix',True)] for k in (1,2)]))
 X.R.write(X.ROOT/'results/e0b_v16_boundary.json',results)