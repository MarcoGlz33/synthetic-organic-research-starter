"""Inspect development sweeps without fitting or testing a scientific model."""
from pathlib import Path
import argparse,json,sys,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.nwb1 import read_sweep
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--file',type=Path,default=ROOT/'data/dev_469803127.nwb');args=ap.parse_args()
    rows=[]
    for number in [55,56,57,58,59,60,61]:
        s=read_sweep(args.file,number,469803127);sl=slice(s.experiment_start_index,s.experiment_stop_index_exclusive)
        v=s.voltage_v[sl];i=s.current_a[sl]
        crossings=np.flatnonzero((v[:-1]<0)&(v[1:]>=0))
        rows.append({'sweep':number,'stimulus':s.stimulus_name,'sampling_rate_hz':s.sampling_rate_hz,'samples_full':len(s.current_a),'experiment_start_index':sl.start,'experiment_stop_index_exclusive':sl.stop,'duration_s':len(i)/s.sampling_rate_hz,'current_a_minmax':[float(i.min()),float(i.max())],'voltage_v_minmax':[float(v.min()),float(v.max())],'zero_volt_upcrossings':len(crossings),'current_experiment_sha256':hashlib.sha256(i.tobytes()).hexdigest()})
    out={'status':'development sample inspected; not a scientific evaluation','nwb_version':'NWB-1.0.5','specimen_id':469803127,'sweeps':rows,'spike_detection_note':'0 V upcrossings are a QC summary, not a validated final spike detector'}
    (ROOT/'results/sample_inspection.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
