"""Calibration-only residual analysis. Recreate synthetic observations, never refit."""
from pathlib import Path
import json
import numpy as np
from numba import njit
if __package__:
    from . import e0b_v14_validation as X
else:
    import e0b_v14_validation as X


def fitted_coordinates(arm, method):
    z = np.array(arm["mean_z"])
    if method == "free" and len(z) == 8:
        z = np.r_[z, np.log10(arm["effective_time_ms"])]
    if len(z) != {"fixed": 8, "free": 9}[method]:
        raise ValueError("Unexpected fitted coordinate count")
    return z


@njit(cache=True)
def innovations(y, h, q, scale, sd):
    """Normalized one-step errors before the first event."""
    a,b,c = h[0,0],h[0,1],h[1,1]
    d,e = h[2,0],h[2,1]
    noise = q*scale**2
    p00,p01,p11 = 0.,0.,scale**2
    x,u = 0.,0.
    residual = np.empty(len(y))
    for i in range(len(y)):
        t0,t1 = d*p00+e*p01, d*p01+e*p11
        var = d*t0+e*t1+noise[2,2]+sd**2
        c0,c1 = a*t0+b*t1+noise[0,2],c*t1+noise[1,2]
        err = y[i]-d*x-e*u
        residual[i] = err/np.sqrt(var)
        x,u = a*x+b*u+c0*err/var, c*u+c1*err/var
        p00,p01,p11 = (a*a*p00+2*a*b*p01+b*b*p11+noise[0,0]-c0*c0/var,
                       c*(a*p01+b*p11)+noise[0,1]-c0*c1/var,
                       c*c*p11+noise[1,1]-c1*c1/var)
    return residual


def diagnose(rec, z, template):
    first = np.flatnonzero(~rec.usable)
    stop = min(10020, int(first[0]) if len(first) else 10020)
    if stop<1000:
        return None
    sw = X.F.FitSweep(0,rec.current_pa*1e-12,10000.,template[1],200,template[2],template[3])
    y = rec.voltage_mv[:stop] - X.F.passive_voltage(z[:7],sw)[:stop]*1000
    h,q = X.M.transition(np.exp(-.1/10**z[0]),np.exp(-.1/(10**z[8] if len(z)>8 else 5.)))
    residual = innovations(y,h,q,10**z[1]*.001*z[6],rec.recording_sd)
    segment = residual[:stop//500*500].reshape(-1,500).var(1)
    return dict(n=stop, lag1=np.corrcoef(residual[1:],residual[:-1])[0,1],
                lag5=np.corrcoef(residual[5:],residual[:-5])[0,1],
                block_variance_cv=segment.std()/segment.mean(),sd=residual.std())


if __name__=="__main__":
    path = Path(__file__).resolve().parents[1]/"results"
    data = json.loads((path/"e0b_v14_full.json").read_text(encoding="utf8"))
    assert data["completed"]
    out = []
    for t in data["targets"]:
        if not t["corrected"]:
            continue
        arm = t["budgets"]["2"]["arms"]["W"]
        if not arm["valid"]:
            continue
        key = (data["namespace"],t["panel"],"target",t["cell"])
        template = X.stimuli(*key[:2])[0]
        for rep in range(2):
            rec,_,meta = X.generate_sweep(key,t["condition"],template,rep,True,True)
            assert meta==t["measurement"][rep]
            result = diagnose(rec,fitted_coordinates(arm,t["method"]),template)
            out.append(dict(panel=t["panel"],cell=t["cell"],method=t["method"],
                            condition=t["condition"],repeat=rep,result=result))
    for c in X.CONDITIONS:
        for m in X.METHODS:
            rows = [r["result"] for r in out if r["result"] and r["method"]==m and r["condition"]==c]
            print(c,m,len(rows),{k:round(np.median([r[k] for r in rows]),4)
                                  for k in ("lag1","lag5","block_variance_cv","sd")} if rows else {})
    (path/"e0b_v14_residuals.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",
                                                 encoding="utf8",newline="\n")
