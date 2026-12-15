"""Read-only adapter for the inspected Allen NWB-1.0.5 layout; SI units."""
from dataclasses import dataclass
import h5py
import numpy as np
@dataclass
class Sweep:
    current_a: np.ndarray
    voltage_v: np.ndarray
    sampling_rate_hz: float
    sweep_number: int
    specimen_id: int
    experiment_start_index: int
    experiment_stop_index_exclusive: int
    stimulus_name: str

def text(value):
    return value.decode() if isinstance(value,bytes) else str(value)

def read_sweep(path,sweep_number,expected_specimen=None):
    with h5py.File(path,'r') as f:
        version=text(f['nwb_version'][()])
        if version!='NWB-1.0.5':
            raise ValueError(f'Unaudited NWB version {version}; inspect before adapting')
        sid=int(text(f['general/aibs_specimen_id'][()]))
        if expected_specimen is not None and sid!=expected_specimen:raise ValueError('Specimen mismatch')
        a=f[f'stimulus/presentation/Sweep_{sweep_number}']
        b=f[f'acquisition/timeseries/Sweep_{sweep_number}']
        for g,unit in [(a,'Amps'),(b,'Volts')]:
            if text(g['data'].attrs['unit'])!=unit:raise ValueError('Unexpected units')
        rate=float(a['starting_time'].attrs['rate'])
        if rate<=0 or rate!=float(b['starting_time'].attrs['rate']):raise ValueError('Timebase mismatch')
        if float(a['starting_time'][()])!=float(b['starting_time'][()]):raise ValueError('Start-time mismatch')
        if a['data'].shape!=b['data'].shape:raise ValueError('Shape mismatch')
        epoch=f[f'epochs/Experiment_{sweep_number}']
        lo=int(epoch['stimulus/idx_start'][()]);n=int(epoch['stimulus/count'][()])
        if lo!=int(epoch['response/idx_start'][()]) or n!=int(epoch['response/count'][()]):raise ValueError('Epoch mismatch')
        if not 0<=lo<lo+n<=a['data'].shape[0]:raise ValueError('Invalid epoch')
        def convert(g):
            d=g['data'];return np.asarray(d[:],dtype=np.float64)*float(d.attrs.get('conversion',1.0))+float(d.attrs.get('offset',0.0))
        current,voltage=convert(a),convert(b)
        if not np.isfinite(current).all() or not np.isfinite(voltage).all():raise ValueError('Nonfinite trace; define missing-data policy')
        return Sweep(current,voltage,rate,int(sweep_number),sid,lo,lo+n,text(a['aibs_stimulus_name'][()]))
