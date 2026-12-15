"""Small known-truth inverse/forward wiring check, not an SBI research result."""
from pathlib import Path
import json,sys,time
import numpy as np
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.dynamics import simulate_lif,LIFParameters
if __name__=='__main__':
    start=time.perf_counter();dt=0.0001;n=3000
    current=np.zeros(n);current[500:1800]=40e-12
    truth=LIFParameters(tau_m_s=0.024,resistance_ohm=120e6,threshold_v=1.)
    observed,_=simulate_lif(current,dt,truth)
    def residual(x):
        p=LIFParameters(tau_m_s=x[0]/1000,resistance_ohm=x[1]*1e6,threshold_v=1.)
        v,_=simulate_lif(current,dt,p);return (v-observed)*1000
    fit=least_squares(residual,[15.,80.],bounds=([1.,1.],[100.,500.]))
    fitted=LIFParameters(tau_m_s=fit.x[0]/1000,resistance_ohm=fit.x[1]*1e6,threshold_v=1.)
    test=np.zeros(n);test[100:700]=20e-12;test[1200:2400]=-30e-12
    target,_=simulate_lif(test,dt,truth);prediction,_=simulate_lif(test,dt,fitted)
    out={'status':'synthetic deterministic known-family smoke test only','truth':{'tau_m_ms':24.,'resistance_mohm':120.},'fit':{'tau_m_ms':float(fit.x[0]),'resistance_mohm':float(fit.x[1])},'new_input_rmse_v':float(np.sqrt(np.mean((prediction-target)**2))),'elapsed_seconds':time.perf_counter()-start,'limitations':['No biological validation','No posterior calibration','No model-mismatch test','No cross-cell transfer']}
    (ROOT/'results/synthetic_smoke.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
