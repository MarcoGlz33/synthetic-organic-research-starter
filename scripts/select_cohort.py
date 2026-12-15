"""Provisional metadata-only cohort; never selects on predictive performance."""
import json,concurrent.futures
from collections import Counter
from collect_metadata import ROOT,allen,fetch
if __name__=='__main__':
 rows=json.loads((ROOT/'evidence/allen_lif_cohort.json').read_text())['msg']
 eligible=[r for r in rows if r['specimen']['donor']['organism']['name']=='Mus musculus' and 'Scnn1a-Tg3' in r['specimen']['donor'].get('full_genotype','') and r['specimen'].get('structure',{}).get('acronym')=='VISp4' and r['specimen']['donor_id']!=418778114]
 candidates=[];seen=set()
 for r in sorted(eligible,key=lambda r:(r['specimen']['donor_id'],r['specimen_id'])):
  donor=r['specimen']['donor_id']
  if donor not in seen:candidates.append(r);seen.add(donor)
 candidates=candidates[:16]
 urls=[('cohort_sweeps_'+str(r['specimen_id']),allen('model::EphysSweep,rma::criteria,[specimen_id$eq%d],rma::options[num_rows$eqall]'%r['specimen_id'])) for r in candidates]
 logs=list(concurrent.futures.ThreadPoolExecutor(max_workers=4).map(fetch,urls))
 manifest=[]
 for r,log in zip(candidates,logs):
  obj={'specimen_id':r['specimen_id'],'donor_id':r['specimen']['donor_id'],'historical_lif_model_id':r['id'],'region':'VISp4','genotype':r['specimen']['donor']['full_genotype'],'raw_qc':'not_inspected','metadata_evidence':log.get('path')}
  if log['status']=='downloaded':
   d=json.loads((ROOT/log['path']).read_text());sw=d.get('msg',[])
   if d.get('success'):
    obj['noise1_sweeps']=sorted(x['sweep_number'] for x in sw if x.get('stimulus_name')=='Noise 1')
    obj['noise2_sweeps']=sorted(x['sweep_number'] for x in sw if x.get('stimulus_name')=='Noise 2')
  obj['protocol_available']=bool(obj.get('noise1_sweeps') and obj.get('noise2_sweeps'));manifest.append(obj)
 (ROOT/'evidence/cohort_downloads.json').write_text(json.dumps(logs,indent=2)+'\n')
 (ROOT/'experiments/E0_cell_prior_transfer/cohort_candidates.json').write_text(json.dumps({'status':'provisional; raw QC and file sizes required before locking splits','selection':'one cell per distinct donor, Scnn1a-Tg3, VISp4, donor-sorted; development donor excluded','candidates':manifest},indent=2)+'\n')
 print(json.dumps(manifest,indent=2))
