"""Bounded public metadata collection; no checkpoints or biological traces."""
import concurrent.futures, hashlib, json, sys, time, urllib.parse, urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def allen(criteria):
 return 'https://api.brain-map.org/api/v2/data/query.json?'+urllib.parse.urlencode({'criteria':criteria})
URLS={
 'allen_specimen_472423251':allen('model::Specimen,rma::criteria,[id$eq472423251],rma::include,donor,rma::options[num_rows$eqall]'),
 'allen_specimen_464212183':allen('model::Specimen,rma::criteria,[id$eq464212183],rma::include,donor,rma::options[num_rows$eqall]'),
 'allen_sweeps_472423251':allen('model::EphysSweep,rma::criteria,[specimen_id$eq472423251],rma::include,ephys_stimulus(ephys_stimulus_type),rma::options[num_rows$eqall]'),
 'allen_sweeps_464212183':allen('model::EphysSweep,rma::criteria,[specimen_id$eq464212183],rma::include,ephys_stimulus(ephys_stimulus_type),rma::options[num_rows$eqall]'),
 'allen_model_566302806':allen('model::NeuronalModel,rma::criteria,[id$eq566302806],rma::include,well_known_files,neuronal_model_template,specimen(ephys_result(well_known_files)),rma::options[num_rows$eqall]'),
 'allen_cell_api_source':'https://raw.githubusercontent.com/AllenInstitute/AllenSDK/master/allensdk/api/queries/cell_types_api.py',
 'allen_glif_api_source':'https://raw.githubusercontent.com/AllenInstitute/AllenSDK/master/allensdk/api/queries/glif_api.py',
 'fnn_tree':'https://api.github.com/repos/cajal/fnn/git/trees/main?recursive=1',
 'fnn_commit':'https://api.github.com/repos/cajal/fnn/commits/main',
 'labram_readme':'https://raw.githubusercontent.com/935963004/LaBraM/main/README.md',
 'cbramod_readme':'https://raw.githubusercontent.com/wjq-learning/CBraMod/main/README.md',
 'reve_page':'https://brain-bzh.github.io/reve/'
}
def fetch(item):
 name,url=item; record={'id':name,'url':url,'checked_at':'2026-10-08','status':'error'}
 try:
  req=urllib.request.Request(url,headers={'User-Agent':'ResearchEvidenceAudit/0.1'})
  with urllib.request.urlopen(req,timeout=30) as r:
   b=r.read(5_000_001)
   if len(b)>5_000_000: raise ValueError('Metadata response exceeds 5 MB cap')
   record.update(status='downloaded',bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),content_type=r.headers.get('Content-Type'),final_url=r.url)
  ext='.json' if 'json' in (record['content_type'] or '') else '.txt'
  path=ROOT/'evidence'/(name+ext);path.write_bytes(b);record['path']=str(path.relative_to(ROOT))
 except Exception as e: record['error']=f'{type(e).__name__}: {e}'
 return record
if __name__=='__main__':
 records=list(concurrent.futures.ThreadPoolExecutor(max_workers=4).map(fetch,URLS.items()))
 (ROOT/'evidence/metadata_downloads.json').write_text(json.dumps(records,indent=2)+'\n')
 for r in records: print(r['id'],r['status'],r.get('bytes',r.get('error')))
 print('TOTAL_BYTES',sum(r.get('bytes',0) for r in records))
