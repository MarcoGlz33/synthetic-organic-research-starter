"""Second-pass metadata queries derived from inspected primary records."""
import concurrent.futures,json,urllib.parse
from collect_metadata import ROOT,allen,fetch
p=ROOT/'evidence'
sha=json.loads((p/'fnn_commit.json').read_text())['sha']
urls={
 'allen_sweeps_469803127_v2':allen('model::EphysSweep,rma::criteria,[specimen_id$eq469803127],rma::options[num_rows$eqall]'),
 'allen_sweeps_464212183_v2':allen('model::EphysSweep,rma::criteria,[specimen_id$eq464212183],rma::options[num_rows$eqall]'),
 'allen_specimen_469803127':allen('model::Specimen,rma::criteria,[id$eq469803127],rma::include,donor(organism),structure,rma::options[num_rows$eqall]'),
 'allen_glif_config_566302806':'https://api.brain-map.org/api/v2/well_known_file_download/566321690',
 'allen_models_464212183':allen('model::NeuronalModel,rma::criteria,[specimen_id$eq464212183],rma::include,well_known_files,neuronal_model_template,specimen(ephys_result(well_known_files)),rma::options[num_rows$eqall]'),
 'fnn_microns_init':f'https://raw.githubusercontent.com/cajal/fnn/{sha}/fnn/microns/__init__.py',
 'fnn_microns_load':f'https://raw.githubusercontent.com/cajal/fnn/{sha}/fnn/microns/load.py',
 'fnn_download_demo':f'https://raw.githubusercontent.com/cajal/fnn/{sha}/'+urllib.parse.quote('demos/1 - download_microns_digital_twin.ipynb'),
 'fnn_use_demo':f'https://raw.githubusercontent.com/cajal/fnn/{sha}/'+urllib.parse.quote('demos/2 - use_microns_digital_twin.ipynb'),
 'cbramod_hf':'https://huggingface.co/api/models/weighting666/CBraMod?blobs=true',
 'reve_hf':'https://huggingface.co/api/models/brain-bzh/reve-base?blobs=true',
 'reve_readme':'https://huggingface.co/brain-bzh/reve-base/raw/main/README.md',
 'cbramod_license':'https://raw.githubusercontent.com/wjq-learning/CBraMod/main/LICENSE',
 'labram_tree':'https://api.github.com/repos/935963004/LaBraM/git/trees/main?recursive=1',
 'gbi_tree':'https://api.github.com/repos/mackelab/neuralgbi/git/trees/main?recursive=1',
 'gbi_paper':'https://proceedings.neurips.cc/paper_files/paper/2023/file/fdd565f63f49776bef620e0ce368a492-Paper-Conference.pdf',
 'fnn_correction':'https://www.nature.com/articles/s41586-026-10457-z',
 'nomad_dryad':'https://datadryad.org/api/v2/datasets/doi:10.5061/dryad.cvdncjt7n',
}
if __name__=='__main__':
 records=list(concurrent.futures.ThreadPoolExecutor(max_workers=5).map(fetch,urls.items()))
 (p/'asset_downloads.json').write_text(json.dumps(records,indent=2)+'\n')
 for r in records: print(r['id'],r['status'],r.get('bytes',r.get('error')))
