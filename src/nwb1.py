"""Read-only adapter for the inspected Allen NWB-1.0.5 layout; SI units."""
from dataclasses import dataclass
from typing import Optional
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
    bias_current_a: float = 0.0
    """Constant amplifier bias (holding) current in A. It is NOT in current_a;
    the current the cell received is current_a + bias_current_a."""

    @property
    def total_current_a(self) -> np.ndarray:
        return self.current_a + self.bias_current_a

def text(value):
    return value.decode() if isinstance(value,bytes) else str(value)

# Specimens whose NWB scaling attributes were audited and found wrong. The
# stored values are already SI, so the attributes are ignored, but only when
# they are exactly the audited ones. Evidence: results/scaling_check_395785266.json
# and DECISIONS.md (2026-12-15).
AUDITED_SCALING_OVERRIDES={395785266:{'Amps':(1e-12,0.0),'Volts':(0.001,0.0)}}

def _scaling(dataset,sweep_number,specimen_id):
    """(conversion, offset) to apply. Audited files store SI values with conversion 1
    and offset 0; anything else is refused unless it is an audited override."""
    conv=float(dataset.attrs.get('conversion',1.0));off=float(dataset.attrs.get('offset',0.0))
    if conv==1.0 and off==0.0:return 1.0,0.0
    unit=text(dataset.attrs.get('unit',b''))
    if AUDITED_SCALING_OVERRIDES.get(specimen_id,{}).get(unit)==(conv,off):return 1.0,0.0
    raise ValueError(f'Sweep {sweep_number}: unaudited scaling (conversion={conv}, offset={off}); inspect before use')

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
            d=g['data'];conv,off=_scaling(d,sweep_number,sid);return np.asarray(d[:],dtype=np.float64)*conv+off
        current,voltage=convert(a),convert(b)
        if not np.isfinite(current).all() or not np.isfinite(voltage).all():raise ValueError('Nonfinite trace; define missing-data policy')
        if 'bias_current' not in b:raise ValueError(f'Sweep {sweep_number} has no bias_current; total current is undefined')
        bias=b['bias_current']
        if text(bias.attrs['unit'])!='Amps':raise ValueError('Unexpected bias-current unit')
        bias_a=float(bias[()])
        if not np.isfinite(bias_a):raise ValueError('Nonfinite bias current')
        return Sweep(current,voltage,rate,int(sweep_number),sid,lo,lo+n,text(a['aibs_stimulus_name'][()]),bias_a)

@dataclass
class SweepSettings:
    """Acquisition settings of one sweep, read without touching any trace data."""
    sweep_number: int
    specimen_id: int
    bias_current_a: Optional[float]
    """None when the file has no bias_current for this sweep."""
    initial_access_resistance_mohm: float
    seal_gohm: float
    bridge_balance_ohm: float
    starting_time_s: float

def read_sweep_settings(path,sweep_number,expected_specimen=None):
    """Read bias, access, seal and timing for a sweep. Never reads 'data'.

    Units: Allen NWB-1.0.5 stores initial_access_resistance in MOhm and seal in
    GOhm as unitless custom fields (development file: 19.2 and 2.01)."""
    with h5py.File(path,'r') as f:
        version=text(f['nwb_version'][()])
        if version!='NWB-1.0.5':
            raise ValueError(f'Unaudited NWB version {version}; inspect before adapting')
        sid=int(text(f['general/aibs_specimen_id'][()]))
        if expected_specimen is not None and sid!=expected_specimen:raise ValueError('Specimen mismatch')
        b=f[f'acquisition/timeseries/Sweep_{sweep_number}']
        bias_a=None
        if 'bias_current' in b:
            bias=b['bias_current']
            if text(bias.attrs['unit'])!='Amps':raise ValueError('Unexpected bias-current unit')
            bias_a=float(bias[()])
        bridge=b['bridge_balance']
        if text(bridge.attrs['unit'])!='Ohms':raise ValueError('Unexpected bridge-balance unit')
        return SweepSettings(int(sweep_number),sid,bias_a,float(b['initial_access_resistance'][()]),
                             float(b['seal'][()]),float(bridge[()]),float(b['starting_time'][()]))

def read_stimulus(path,sweep_number,expected_specimen=None):
    """Stimulus current (A), bias current (A) and sampling rate for a sweep.

    Opens only the stimulus series and the acquisition settings; the recorded
    voltage dataset is never read. Returns (stimulus_a, bias_a, rate_hz, name)."""
    with h5py.File(path,'r') as f:
        version=text(f['nwb_version'][()])
        if version!='NWB-1.0.5':
            raise ValueError(f'Unaudited NWB version {version}; inspect before adapting')
        sid=int(text(f['general/aibs_specimen_id'][()]))
        if expected_specimen is not None and sid!=expected_specimen:raise ValueError('Specimen mismatch')
        a=f[f'stimulus/presentation/Sweep_{sweep_number}']
        b=f[f'acquisition/timeseries/Sweep_{sweep_number}']
        if text(a['data'].attrs['unit'])!='Amps':raise ValueError('Unexpected units')
        if 'bias_current' not in b:raise ValueError(f'Sweep {sweep_number} has no bias_current; total current is undefined')
        bias=b['bias_current']
        if text(bias.attrs['unit'])!='Amps':raise ValueError('Unexpected bias-current unit')
        d=a['data']
        conv,off=_scaling(d,sweep_number,sid)
        stim=np.asarray(d[:],dtype=np.float64)*conv+off
        if not np.isfinite(stim).all():raise ValueError('Nonfinite stimulus')
        return stim,float(bias[()]),float(a['starting_time'].attrs['rate']),text(a['aibs_stimulus_name'][()])
