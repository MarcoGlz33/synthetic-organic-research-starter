import unittest,sys,tempfile,shutil,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from src.dynamics import LIFParameters,simulate_lif,empirical_crps
from validate_registry import validate
class ScientificIntegrity(unittest.TestCase):
    def test_passive_analytic_solution(self):
        p=LIFParameters(threshold_v=1.);dt=0.0001;i=np.full(1000,20e-12)
        v,spikes=simulate_lif(i,dt,p)
        t=np.arange(1001)*dt
        expected=p.rest_v+p.resistance_ohm*i[0]*(1-np.exp(-t/p.tau_m_s))
        np.testing.assert_allclose(v,expected,atol=1e-12);self.assertEqual(spikes.size,0)
    def test_spike_times_and_refractory(self):
        p=LIFParameters();dt=0.0001
        _,sp=simulate_lif(np.full(10000,400e-12),dt,p)
        self.assertGreater(len(sp),1);self.assertTrue(np.all(np.diff(sp)>=p.refractory_s))
        _,fine=simulate_lif(np.full(20000,400e-12),dt/2,p)
        self.assertAlmostEqual(sp[0],fine[0],delta=dt)
    def test_crps_known_distribution(self):
        self.assertAlmostEqual(float(empirical_crps([0.,2.],1.)),0.5)
        np.testing.assert_allclose(empirical_crps([[2.,4.]],[1.,7.]),[1.,3.])
    def test_registry_and_splits(self):self.assertEqual(validate()['resources'],18)
    def test_reject_donor_leakage(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for name in ['registry','experiments','evidence']:shutil.copytree(ROOT/name,p/name)
            f=p/'experiments/E0_cell_prior_transfer/split_manifest.json';s=json.loads(f.read_text())
            s['groups']['pilot_test'][0]['donor_id']=s['groups']['source'][0]['donor_id'];f.write_text(json.dumps(s))
            with self.assertRaisesRegex(ValueError,'Donor leakage'):validate(p)
    def test_reject_unsupported_direct_edge(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for name in ['registry','experiments','evidence']:shutil.copytree(ROOT/name,p/name)
            f=p/'registry/connections.json';s=json.loads(f.read_text());s[0]['evidence_claim_ids']=[];f.write_text(json.dumps(s))
            with self.assertRaisesRegex(ValueError,'no evidence'):validate(p)
    def test_observed_nwb_contract(self):
        f=ROOT/'data/dev_469803127.nwb'
        if not f.exists():self.skipTest('Raw recording excluded from distributable; run fetch_sample.py first')
        from src.nwb1 import read_sweep
        s=read_sweep(f,55,469803127)
        self.assertEqual(s.sampling_rate_hz,200000.);self.assertEqual(s.stimulus_name,'Noise 1')
        self.assertGreater(s.experiment_start_index,0)
        with self.assertRaisesRegex(ValueError,'Specimen mismatch'):read_sweep(f,55,0)
if __name__=='__main__':unittest.main()
